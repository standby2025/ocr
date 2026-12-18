"""Generic CoreML MIL + weight.bin to PyTorch nn.Module converter (ONNX-ready)."""

from __future__ import annotations

import math
import os
import re
import struct
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


BLOB_PAT = re.compile(
    r'tensor<([a-zA-Z0-9_]+),\s*\[([^\]]*)\]>\(\s*BLOBFILE\(\s*path\s*=\s*(?:tensor<string,\s*\[\]>|string)\("[^"]*"\)\s*,\s*offset\s*=\s*(?:tensor<uint64,\s*\[\]>|uint64)\((\d+)\)\s*\)\s*\)'
)


def read_mil_blob(weight_bytes: bytes, offset: int, dtype_str: str, shape: list[int]) -> torch.Tensor:
    magic, _btype, byte_size, data_off = struct.unpack_from("<IIQQ", weight_bytes, offset)
    if magic != 0xDEADBEEF:
        raise ValueError(f"Invalid MIL blob magic {hex(magic)} at offset {offset}")
    raw = weight_bytes[data_off : data_off + byte_size]
    np_dt = {
        "fp16": np.float16,
        "fp32": np.float32,
        "uint8": np.uint8,
        "int8": np.int8,
        "int16": np.int16,
        "uint16": np.uint16,
        "int32": np.int32,
    }[dtype_str]
    arr = np.frombuffer(raw, dtype=np_dt).copy()
    if shape:
        arr = arr.reshape(shape)
    return torch.from_numpy(arr)


def _parse_tensor_literal_or_blob(expr: str, wbytes: bytes) -> tuple[str, list[int], Any]:
    bm = BLOB_PAT.search(expr)
    if bm:
        dt, shp_s, off = bm.group(1), bm.group(2).strip(), int(bm.group(3))
        shp = [int(x) for x in shp_s.split(",") if x.strip()] if shp_s else []
        return dt, shp, read_mil_blob(wbytes, off, dt, shp)
    tm = re.search(r"tensor<([a-zA-Z0-9_]+),\s*\[([^\]]*)\]>", expr)
    if tm is None:
        raise ValueError(f"Cannot parse tensor expression: {expr[:200]}")
    dt, shp_s = tm.group(1), tm.group(2).strip()
    p0 = expr.index("(", tm.end() - 1)
    depth = 0
    val_s = ""
    for idx_c in range(p0, len(expr)):
        if expr[idx_c] == "(":
            depth += 1
        elif expr[idx_c] == ")":
            depth -= 1
            if depth == 0:
                val_s = expr[p0 + 1 : idx_c]
                break
    py_val = eval(val_s.replace("true", "True").replace("false", "False"))
    shp = [int(x) for x in shp_s.split(",") if x.strip()] if shp_s else []
    return dt, shp, py_val
@dataclass
class MILOp:
    lhs: str
    op: str
    args: dict[str, Any]
    mod_name: str | None = None


def _split_top_level_args(args_str: str) -> dict[str, str]:
    parts: list[str] = []
    depth = 0
    cur: list[str] = []
    for ch in args_str:
        if ch in "([<":
            depth += 1
        elif ch in ")]>":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())
    out: dict[str, str] = {}
    for p in parts:
        if not p:
            continue
        k, v = p.split("=", 1)
        out[k.strip()] = v.strip()
    return out


class MILGraphModule(nn.Module):
    """Self-contained PyTorch nn.Module reconstructed from an Apple CoreML MIL bundle.

    Supports both:
    - Detector mode (`rgb_input=True`): accepts `img_input` float32 `[B, 3, H, W]` in RGB `[0, 255]`,
      bypassing the fixed-480 BGRA pixel_buffer wrapper so dynamic `(B, H, W)` works cleanly in ONNX.
    - Sequence recognizer / orientation mode (`dynamic_batch_from=4`): accepts `img_input` float32
      `[B, 1, 32, W]` for ANY batch size `B >= 1` and dynamic width `W`, with positional encodings
      baked into the module as a registered buffer.
    """

    def __init__(
        self,
        bundle_dir: str,
        rgb_input: bool = False,
        dynamic_batch_from: int | None = None,
        return_tuple: bool = False,
        max_pe_len: int = 1024,
    ):
        super().__init__()
        self.bundle_dir = bundle_dir
        self.rgb_input = rgb_input
        self.dynamic_batch_from = dynamic_batch_from
        self.return_tuple = return_tuple

        mil_path = os.path.join(bundle_dir, "model.mil")
        mil_text = open(mil_path, "r", encoding="utf-8").read()
        wpath = os.path.join(bundle_dir, "weights", "weight.bin")
        wbytes = open(wpath, "rb").read() if os.path.exists(wpath) else b""

        pe_path = os.path.join(bundle_dir, "constant_input_pe_pe_to_fp16.bin")
        if os.path.exists(pe_path):
            pe_arr = np.frombuffer(open(pe_path, "rb").read(), dtype=np.float16).copy().reshape(5000, 1, 128)
            if max_pe_len and max_pe_len < pe_arr.shape[0]:
                pe_arr = pe_arr[:max_pe_len]
            self.register_buffer("pe_pe_to_fp16", torch.from_numpy(pe_arr.astype(np.float32)), persistent=True)
            self.has_baked_pe = True
        else:
            self.has_baked_pe = False

        self.consts: dict[str, Any] = {}
        self.scalar_floats: dict[str, float] = {}
        self.buf_names: dict[str, str] = {}
        self.ops: list[MILOp] = []
        self.ret_names: list[str] = []
        self._parse_mil(mil_text, wbytes)

    def _register_const_tensor(self, name: str, t: torch.Tensor):
        safe = f"c_{re.sub(r'[^a-zA-Z0-9_]', '_', name)}"
        self.register_buffer(safe, t, persistent=True)
        self.buf_names[name] = safe

    def _get_val(self, token: str, env: dict[str, Any]) -> Any:
        if token in env:
            return env[token]
        if token in self.buf_names:
            return getattr(self, self.buf_names[token])
        if token in self.consts:
            return self.consts[token]
        if token.startswith("(") and token.endswith(")"):
            return [self._get_val(x.strip(), env) for x in token[1:-1].split(",") if x.strip()]
        if token.startswith("int32("):
            return int(token[6:-1])
        if token.startswith("bool("):
            return token[5:-1] == "true"
        if token.startswith('string("') and token.endswith('")'):
            return token[8:-2]
        raise KeyError(f"Unknown MIL value reference: {token}")

    def _parse_mil(self, mil_text: str, wbytes: bytes):
        fn_idx = mil_text.index("func main")
        body_open = re.search(r"\{\s*\n", mil_text[fn_idx:])
        assert body_open is not None
        body_start = fn_idx + body_open.end()
        ret_match = re.search(r"\}\s*->\s*\(([^)]+)\)\s*;", mil_text)
        assert ret_match is not None
        self.ret_names = [x.strip() for x in ret_match.group(1).split(",")]
        body = mil_text[body_start : ret_match.start()]

        raw_weights: dict[str, torch.Tensor] = {}
        stmts = [s.strip() for s in body.split(";") if s.strip()]
        mod_idx = 0

        self.pe_slice_seq_var: dict[str, str] = {}
        self.dead_pe_shape_vars: set[str] = set()
        if self.has_baked_pe:
            pe_slice_lhs: str | None = None
            shape_chain: set[str] = set()
            for stmt in stmts:
                s_clean = " ".join(
                    ln.strip() for ln in stmt.splitlines() if ln.strip() and not ln.strip().startswith("//")
                )
                m_pre = re.match(
                    r"^(?:tensor<[^>]+>|string|bool|int32)\s+([a-zA-Z0-9_]+)\s*=\s*([a-zA-Z0-9_]+)\((.*)\)(?:\s*\[.*\])?$",
                    s_clean,
                )
                if not m_pre:
                    continue
                p_lhs, p_op, p_args = m_pre.groups()
                if p_op == "shape":
                    shape_chain.add(p_lhs)
                elif any(re.search(rf"\b{re.escape(v)}\b", p_args) for v in shape_chain):
                    if p_op == "slice_by_index" and "pe_pe_to_fp16" in p_args:
                        pe_slice_lhs = p_lhs
                    else:
                        shape_chain.add(p_lhs)
                elif pe_slice_lhs and p_op == "add" and pe_slice_lhs in p_args:
                    amap = _split_top_level_args(p_args)
                    partner = amap["x"] if amap["y"] == pe_slice_lhs else amap["y"]
                    self.pe_slice_seq_var[pe_slice_lhs] = partner
            self.dead_pe_shape_vars = shape_chain

        for stmt in stmts:
            lines = [ln.strip() for ln in stmt.splitlines() if ln.strip() and not ln.strip().startswith("//")]
            if not lines:
                continue
            s = " ".join(lines)
            m = re.match(
                r"^(?:tensor<([^>]+)>|string|bool|int32)\s+([a-zA-Z0-9_]+)\s*=\s*([a-zA-Z0-9_]+)\((.*)\)(?:\s*\[.*\])?$",
                s,
            )
            if not m:
                raise ValueError(f"Cannot parse MIL statement: {s[:200]}")
            _lhs_type, lhs, op, args_str = m.groups()

            if op == "const":
                sm = re.search(r'val\s*=\s*(?:tensor<string,\s*\[\]>|string)\("([^"]*)"\)', s)
                if sm:
                    self.consts[lhs] = sm.group(1)
                    continue
                sub = s[s.index("val =") :]
                dt, shp, val_or_t = _parse_tensor_literal_or_blob(sub, wbytes)
                if isinstance(val_or_t, torch.Tensor):
                    raw_weights[lhs] = val_or_t.float() if dt in ("fp16", "fp32") else val_or_t
                elif dt == "bool":
                    self.consts[lhs] = (
                        [bool(x) for x in np.array(val_or_t).reshape(shp).tolist()] if shp else bool(val_or_t)
                    )
                elif dt in ("int32", "uint32", "int16", "uint16"):
                    self.consts[lhs] = (
                        [int(x) for x in np.array(val_or_t).reshape(shp).tolist()] if shp else int(val_or_t)
                    )
                else:
                    if not shp:
                        self.scalar_floats[lhs] = float(val_or_t)
                    t = torch.tensor(val_or_t, dtype=torch.float32).reshape(shp)
                    self._register_const_tensor(lhs, t)
                continue

            if op == "constexpr_blockwise_shift_scale":
                arg_map = _split_top_level_args(args_str)
                tensors_parsed: dict[str, torch.Tensor] = {}
                for k_part in ("data", "offset", "scale"):
                    _dt, shp_p, val_p = _parse_tensor_literal_or_blob(arg_map[k_part], wbytes)
                    if isinstance(val_p, torch.Tensor):
                        tensors_parsed[k_part] = val_p.float()
                    else:
                        tensors_parsed[k_part] = torch.tensor(val_p, dtype=torch.float32).reshape(shp_p)
                raw_weights[lhs] = (tensors_parsed["data"] - tensors_parsed["offset"]) * tensors_parsed["scale"]
                continue

            arg_tokens = _split_top_level_args(args_str)

            # Materialize nn.Module layers for Conv / Linear / LayerNorm!
            if op == "conv":
                w = raw_weights[arg_tokens["weight"]]
                b = raw_weights[arg_tokens["bias"]] if "bias" in arg_tokens else None
                strides = self.consts.get(arg_tokens.get("strides", ""), [1] * (w.ndim - 2))
                dilations = self.consts.get(arg_tokens.get("dilations", ""), [1] * (w.ndim - 2))
                groups = int(self.consts.get(arg_tokens.get("groups", ""), 1))
                pad_type = self.consts.get(arg_tokens.get("pad_type", ""), "valid")
                pad_val = self.consts.get(arg_tokens.get("pad", ""), [0] * (2 * (w.ndim - 2)))
                is_1d = w.ndim == 3

                # Compute static asymmetric/symmetric padding if possible
                sym_pad: tuple[int, ...] | int = 0
                pre_pad: tuple[int, ...] | None = None
                if pad_type == "same":
                    # Check if kernel effective size is odd and stride == 1 -> exact symmetric padding!
                    k_eff = [(w.shape[i + 2] - 1) * dilations[i] + 1 for i in range(w.ndim - 2)]
                    if all(s_i == 1 and k_i % 2 == 1 for s_i, k_i in zip(strides, k_eff)):
                        sym_pad = k_eff[0] // 2 if is_1d else (k_eff[0] // 2, k_eff[1] // 2)
                    elif not is_1d and all(s_i in (1, 2) for s_i in strides):
                        # For even spatial dims (multiples of 32), total_pad = max(0, k_eff - s_i)
                        pads_lr_tb: list[int] = []
                        for i in range(1, -1, -1):
                            total_p = max(0, k_eff[i] - strides[i]) if strides[i] == 2 else (k_eff[i] - 1)
                            pb = total_p // 2
                            pa = total_p - pb
                            pads_lr_tb.extend([pb, pa])
                        if pads_lr_tb[0] == pads_lr_tb[1] and pads_lr_tb[2] == pads_lr_tb[3]:
                            sym_pad = (pads_lr_tb[2], pads_lr_tb[0])
                        else:
                            pre_pad = tuple(pads_lr_tb)
                elif pad_type == "custom":
                    if is_1d:
                        if pad_val[0] == pad_val[1]:
                            sym_pad = pad_val[0]
                        elif any(pad_val):
                            pre_pad = (pad_val[0], pad_val[1])
                    else:
                        if pad_val[0] == pad_val[1] and pad_val[2] == pad_val[3]:
                            sym_pad = (pad_val[0], pad_val[2])
                        elif any(pad_val):
                            pre_pad = (pad_val[2], pad_val[3], pad_val[0], pad_val[1])

                mname = f"conv_{mod_idx}"
                mod_idx += 1
                if is_1d:
                    conv_mod: nn.Module = nn.Conv1d(
                        w.shape[1] * groups,
                        w.shape[0],
                        kernel_size=w.shape[2],
                        stride=strides[0],
                        padding=sym_pad,  # type: ignore[arg-type]
                        dilation=dilations[0],
                        groups=groups,
                        bias=b is not None,
                    )
                else:
                    conv_mod = nn.Conv2d(
                        w.shape[1] * groups,
                        w.shape[0],
                        kernel_size=(w.shape[2], w.shape[3]),
                        stride=tuple(strides),
                        padding=sym_pad,  # type: ignore[arg-type]
                        dilation=tuple(dilations),
                        groups=groups,
                        bias=b is not None,
                    )
                with torch.no_grad():
                    conv_mod.weight.copy_(w)
                    if b is not None and conv_mod.bias is not None:
                        conv_mod.bias.copy_(b)
                self.add_module(mname, conv_mod)
                self.ops.append(MILOp(lhs=lhs, op="conv_mod", args={"x": arg_tokens["x"], "pre_pad": pre_pad}, mod_name=mname))
                continue

            if op == "linear":
                w = raw_weights[arg_tokens["weight"]]
                b = raw_weights[arg_tokens["bias"]] if "bias" in arg_tokens else None
                mname = f"linear_{mod_idx}"
                mod_idx += 1
                lin_mod = nn.Linear(w.shape[1], w.shape[0], bias=b is not None)
                with torch.no_grad():
                    lin_mod.weight.copy_(w)
                    if b is not None:
                        lin_mod.bias.copy_(b)
                self.add_module(mname, lin_mod)
                self.ops.append(MILOp(lhs=lhs, op="linear_mod", args={"x": arg_tokens["x"]}, mod_name=mname))
                continue

            if op == "layer_norm":
                gamma = raw_weights[arg_tokens["gamma"]]
                beta = raw_weights[arg_tokens["beta"]]
                eps_tok = arg_tokens.get("epsilon", "")
                eps = float(getattr(self, self.buf_names[eps_tok]).item()) if eps_tok in self.buf_names else 1e-5
                mname = f"ln_{mod_idx}"
                mod_idx += 1
                ln_mod = nn.LayerNorm(list(gamma.shape), eps=eps)
                with torch.no_grad():
                    ln_mod.weight.copy_(gamma)
                    ln_mod.bias.copy_(beta)
                self.add_module(mname, ln_mod)
                self.ops.append(MILOp(lhs=lhs, op="ln_mod", args={"x": arg_tokens["x"]}, mod_name=mname))
                continue

            # Register any remaining raw_weights referenced directly
            for v in arg_tokens.values():
                if v in raw_weights and v not in self.buf_names:
                    self._register_const_tensor(v, raw_weights[v])

            self.ops.append(MILOp(lhs=lhs, op=op, args=arg_tokens))

    def forward(self, img_input: torch.Tensor, pe_pe_to_fp16: torch.Tensor | None = None):
        env: dict[str, Any] = {"img_input": img_input}
        if pe_pe_to_fp16 is not None:
            env["pe_pe_to_fp16"] = pe_pe_to_fp16
        elif self.has_baked_pe:
            env["pe_pe_to_fp16"] = self.pe_pe_to_fp16

        dyn_b = img_input.shape[0] if self.dynamic_batch_from is not None else None
        # If rgb_input=True on detector, img_input is ALREADY float32 RGB [B, 3, H, W] in [0, 255]!
        skip_until_rgb = self.rgb_input

        for step in self.ops:
            lhs, op, args = step.lhs, step.op, step.args
            if skip_until_rgb:
                if lhs == "img_input_tensor":
                    env["img_input_tensor"] = img_input
                    skip_until_rgb = False
                continue

            if lhs in self.pe_slice_seq_var:
                seq_var = self.pe_slice_seq_var[lhs]
                seq_len = env[seq_var].shape[0]
                env[lhs] = env["pe_pe_to_fp16"][:seq_len]
                continue
            if lhs in self.dead_pe_shape_vars:
                continue

            if op == "conv_mod":
                x = self._get_val(args["x"], env)
                if args["pre_pad"] is not None:
                    x = F.pad(x, args["pre_pad"])
                env[lhs] = getattr(self, step.mod_name)(x)  # type: ignore[arg-type]
            elif op in ("linear_mod", "ln_mod"):
                x = self._get_val(args["x"], env)
                env[lhs] = getattr(self, step.mod_name)(x)  # type: ignore[arg-type]
            elif op == "pixel_buffer_to_tensor":
                env[lhs] = self._get_val(args["input"], env)
            elif op == "expand_dims":
                t = self._get_val(args["x"], env)
                axes = self._get_val(args["axes"], env)
                for ax in sorted(axes if isinstance(axes, list) else [int(axes)]):
                    t = t.unsqueeze(ax)
                env[lhs] = t
            elif op == "cast":
                dt = self._get_val(args["dtype"], env)
                t = self._get_val(args["x"], env)
                if isinstance(t, torch.Tensor):
                    env[lhs] = t.float() if dt in ("fp16", "fp32") else t.long()
                else:
                    env[lhs] = int(t)
            elif op == "slice_by_index":
                t = self._get_val(args["x"], env)
                beg = self._get_val(args["begin"], env)
                end = self._get_val(args["end"], env)
                bmask = self._get_val(args["begin_mask"], env) if "begin_mask" in args else [False] * len(beg)
                emask = self._get_val(args["end_mask"], env) if "end_mask" in args else [False] * len(end)
                slices = [slice(None if bmask[i] else beg[i], None if emask[i] else end[i]) for i in range(len(beg))]
                env[lhs] = t[tuple(slices)]
            elif op == "concat":
                vals = self._get_val(args["values"], env)
                ax = int(self._get_val(args["axis"], env))
                env[lhs] = torch.cat(vals, dim=ax)
            elif op in ("add", "sub", "mul", "real_div", "equal"):
                a = self._get_val(args["x"], env)
                b = self._get_val(args["y"], env)
                if op == "add":
                    env[lhs] = a + b
                elif op == "sub":
                    env[lhs] = a - b
                elif op == "mul":
                    env[lhs] = a * b
                elif op == "real_div":
                    env[lhs] = a / b
                elif op == "equal":
                    env[lhs] = a == b
            elif op == "select":
                c = self._get_val(args["cond"], env)
                a = self._get_val(args["a"], env)
                b = self._get_val(args["b"], env)
                env[lhs] = torch.where(c, a, b)
            elif op == "relu":
                env[lhs] = F.relu(self._get_val(args["x"], env))
            elif op == "sigmoid":
                env[lhs] = torch.sigmoid(self._get_val(args["x"], env))
            elif op == "exp":
                env[lhs] = torch.exp(self._get_val(args["x"], env))
            elif op == "log":
                env[lhs] = torch.log(self._get_val(args["x"], env))
            elif op == "clip":
                lo = self.scalar_floats[args["alpha"]] if args["alpha"] in self.scalar_floats else float(self._get_val(args["alpha"], env))
                hi = self.scalar_floats[args["beta"]] if args["beta"] in self.scalar_floats else float(self._get_val(args["beta"], env))
                env[lhs] = torch.clamp(self._get_val(args["x"], env), min=lo, max=hi)
            elif op == "gelu":
                mode = self._get_val(args["mode"], env) if "mode" in args else "EXACT"
                env[lhs] = F.gelu(self._get_val(args["x"], env), approximate="tanh" if "TANH" in str(mode) else "none")
            elif op == "softmax":
                env[lhs] = F.softmax(self._get_val(args["x"], env), dim=int(self._get_val(args["axis"], env)))
            elif op in ("max_pool", "avg_pool"):
                x = self._get_val(args["x"], env)
                ks = tuple(self._get_val(args["kernel_sizes"], env))
                st = tuple(self._get_val(args["strides"], env))
                ceil_mode = bool(self._get_val(args["ceil_mode"], env)) if "ceil_mode" in args else False
                pad_type = self._get_val(args["pad_type"], env) if "pad_type" in args else "valid"
                p = self._get_val(args["pad"], env) if "pad" in args else [0, 0, 0, 0]
                if pad_type == "same":
                    pads: list[int] = []
                    for i in range(len(ks) - 1, -1, -1):
                        total_p = max(0, ks[i] - st[i]) if st[i] == 2 else (ks[i] - 1)
                        pads.extend([total_p // 2, total_p - total_p // 2])
                    if any(pads):
                        x = F.pad(x, pads, value=-65504.0 if op == "max_pool" else 0.0)
                    env[lhs] = F.max_pool2d(x, ks, st) if op == "max_pool" else F.avg_pool2d(x, ks, st)
                else:
                    if op == "max_pool":
                        if any(p):
                            x = F.pad(x, (p[2], p[3], p[0], p[1]), value=-65504.0)
                        # Note: for widths divisible by 16 (or standard stride=2), ceil_mode=False avoids ONNX CeilMode quirks on mobile NPUs!
                        # Still support exact ceil_mode when width is arbitrary in PyTorch:
                        if not torch.onnx.is_in_onnx_export():
                            env[lhs] = F.max_pool2d(x, ks, st, ceil_mode=ceil_mode)
                        else:
                            env[lhs] = F.max_pool2d(x, ks, st, ceil_mode=False)
                    else:
                        excl = bool(self._get_val(args["exclude_padding_from_average"], env)) if "exclude_padding_from_average" in args else False
                        env[lhs] = F.avg_pool2d(x, ks, st, padding=(p[0], p[2]), ceil_mode=ceil_mode, count_include_pad=not excl)
            elif op == "upsample_bilinear":
                x = self._get_val(args["x"], env)
                sf_h = self.scalar_floats[args["scale_factor_height"]] if args["scale_factor_height"] in self.scalar_floats else float(self._get_val(args["scale_factor_height"], env))
                sf_w = self.scalar_floats[args["scale_factor_width"]] if args["scale_factor_width"] in self.scalar_floats else float(self._get_val(args["scale_factor_width"], env))
                ac = bool(self._get_val(args["align_corners"], env)) if "align_corners" in args else False
                env[lhs] = F.interpolate(x, scale_factor=(sf_h, sf_w), mode="bilinear", align_corners=ac)
            elif op == "reduce_mean":
                x = self._get_val(args["x"], env)
                axes = self._get_val(args["axes"], env)
                kd = bool(self._get_val(args["keep_dims"], env)) if "keep_dims" in args else False
                env[lhs] = x.mean(dim=axes, keepdim=kd)
            elif op == "reduce_sum":
                x = self._get_val(args["x"], env)
                axes = self._get_val(args["axes"], env)
                kd = bool(self._get_val(args["keep_dims"], env)) if "keep_dims" in args else False
                env[lhs] = x.sum(dim=axes, keepdim=kd)
            elif op == "reshape":
                x = self._get_val(args["x"], env)
                shp = list(self._get_val(args["shape"], env))
                if dyn_b is not None and self.dynamic_batch_from is not None:
                    b0 = self.dynamic_batch_from
                    if shp[0] == b0:
                        shp[0] = dyn_b
                    elif shp[0] == 2 * b0:
                        shp[0] = 2 * dyn_b
                env[lhs] = x.reshape(shp)
            elif op == "transpose":
                x = self._get_val(args["x"], env)
                perm = self._get_val(args["perm"], env)
                env[lhs] = x.permute(*perm).contiguous()
            else:
                raise ValueError(f"Unsupported MIL op at runtime: {op}")

        if len(self.ret_names) == 1:
            return env[self.ret_names[0]]
        if self.return_tuple:
            return tuple(env[k] for k in self.ret_names)
        return {k: env[k] for k in self.ret_names}
