"""Generic CoreML Espresso (.espresso.net + .espresso.weights) to PyTorch nn.Module converter."""

from __future__ import annotations

import json
import os
import struct
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# Verified empirically against Apple CoreML runtime (max diff 9e-5):
# Espresso LSTM gate order is (i, f, o, g) -> PyTorch (i, f, g, o) = [0, 1, 3, 2].
ESPRESSO_TO_TORCH_LSTM_GATES = [0, 1, 3, 2]


def read_espresso_blobs(weights_path: str) -> dict[int, bytes]:
    with open(weights_path, "rb") as f:
        n_blobs = struct.unpack("<Q", f.read(8))[0]
        entries = [struct.unpack("<QQ", f.read(16)) for _ in range(n_blobs)]
        return {bid: f.read(sz) for bid, sz in entries}


class EspressoCRNNModule(nn.Module):
    """Self-contained PyTorch CRNN reconstructed from Apple's Espresso text recognizer bundles
    (`cr_tr_model_cj_v3`, `cr_tr_model_korean_v3`, `cr_tr_model_thai_v3`).

    Input:
      `img_input`: float32 `[B, 1, 32, W]` (supports ANY batch size `B >= 1` and dynamic width `W >= 16`).
    Output:
      `output_label_prob_map`: float32 `[B, T, num_classes]` where `T = W // 4` (or `ceil(W/4)`).
    """

    def __init__(self, bundle_dir: str, output_log_probs: bool = False):
        super().__init__()
        self.bundle_dir = bundle_dir
        self.output_log_probs = output_log_probs

        net = json.load(open(os.path.join(bundle_dir, "model.espresso.net"), "r", encoding="utf-8"))
        blobs = read_espresso_blobs(os.path.join(bundle_dir, "model.espresso.weights"))

        self.cnn_steps: list[tuple[str, Any]] = []
        conv_idx = 0
        rnn_layers: list[dict[str, Any]] = []
        final_ip_layer: dict[str, Any] | None = None
        final_hip_layer: dict[str, Any] | None = None

        for layer in net["layers"]:
            ltype = layer["type"]
            if ltype == "convolution":
                C, K, Nx, Ny = layer["C"], layer["K"], layer["Nx"], layer["Ny"]
                if "blob_weights" in layer:
                    w = np.frombuffer(blobs[layer["blob_weights"]], dtype=np.float32).copy().reshape(C, K, Ny, Nx)
                else:
                    q = (
                        np.frombuffer(blobs[layer["quantization_lut_weights_blob"]], dtype=np.uint8)
                        .astype(np.float32)
                        .reshape(C, K, Ny, Nx)
                    )
                    rng = np.frombuffer(blobs[layer["quantization_ranges_blob"]], dtype=np.float32)
                    wmin = rng[:C].reshape(C, 1, 1, 1)
                    wmax = rng[C:].reshape(C, 1, 1, 1)
                    w = wmin + q * (wmax - wmin) / 255.0
                b = np.frombuffer(blobs[layer["blob_biases"]], dtype=np.float32).copy()

                pl, pr, pt, pb = layer["pad_l"], layer["pad_r"], layer["pad_t"], layer["pad_b"]
                sy, sx = layer.get("stride_y", 1), layer.get("stride_x", 1)
                if pl == pr and pt == pb:
                    sym_pad = (pt, pl)
                    pre_pad = None
                else:
                    sym_pad = (0, 0)
                    pre_pad = (pl, pr, pt, pb)

                conv_mod = nn.Conv2d(K, C, kernel_size=(Ny, Nx), stride=(sy, sx), padding=sym_pad, bias=True)
                with torch.no_grad():
                    conv_mod.weight.copy_(torch.from_numpy(w))
                    conv_mod.bias.copy_(torch.from_numpy(b))
                mname = f"conv_{conv_idx}"
                conv_idx += 1
                self.add_module(mname, conv_mod)
                self.cnn_steps.append(("conv", (mname, pre_pad, bool(layer.get("fused_relu", 0)))))

            elif ltype == "pool":
                pl, pr, pt, pb = layer["pad_l"], layer["pad_r"], layer["pad_t"], layer["pad_b"]
                pad_tuple = (pl, pr, pt, pb) if layer.get("pad_mode", 0) == 0 and (pl, pr, pt, pb) != (0, 0, 0, 0) else None
                ceil_mode = layer.get("top_shape_style", 0) == 2
                ks = (layer["size_y"], layer["size_x"])
                st = (layer["stride_y"], layer["stride_x"])
                self.cnn_steps.append(("pool", (ks, st, pad_tuple, ceil_mode)))

            elif ltype == "rnn_arch":
                rnn_layers.append(layer)

            elif ltype == "inner_product":
                final_ip_layer = layer

            elif ltype == "hierarchical_inner_product":
                final_hip_layer = layer

        assert len(rnn_layers) == 2, f"Expected 2 BiLSTM layers, got {len(rnn_layers)}"
        self.hid1 = rnn_layers[0]["hidden_size"]
        self.hid2 = rnn_layers[1]["hidden_size"]
        self.bilstm1 = self._build_bilstm(rnn_layers[0], blobs)
        self.bilstm2 = self._build_bilstm(rnn_layers[1], blobs)

        # Build exact full dense classifier head
        hid_dim = rnn_layers[-1]["hidden_size"]
        if final_hip_layer is not None:
            nC = final_hip_layer["nC"]
            W_full = np.zeros((nC, hid_dim), dtype=np.float32)
            b_full = np.zeros((nC,), dtype=np.float32)
            clusters: dict[int, dict[str, Any]] = {}
            for k, bid in final_hip_layer["weights"].items():
                cid_s, m_s, kind = k.split("/")
                clusters.setdefault(int(cid_s), {"m": int(m_s)})[kind] = bid
            for info in clusters.values():
                m = info["m"]
                idx = np.frombuffer(blobs[info["scatter_index"]], dtype=np.int32)
                wc = np.frombuffer(blobs[info["W"]], dtype=np.float32).reshape(m, hid_dim)
                bc = np.frombuffer(blobs[info["b"]], dtype=np.float32).reshape(m)
                W_full[idx] = wc
                b_full[idx] = bc
            self.classifier = nn.Linear(hid_dim, nC, bias=True)
            with torch.no_grad():
                self.classifier.weight.copy_(torch.from_numpy(W_full))
                self.classifier.bias.copy_(torch.from_numpy(b_full))
        elif final_ip_layer is not None:
            nC = final_ip_layer["nC"]
            nB = final_ip_layer["nB"]
            b_ip = np.frombuffer(blobs[final_ip_layer["blob_biases"]], dtype=np.float32).copy()
            if final_ip_layer.get("quantization_mode", 0) == 1:
                wm = final_ip_layer["weights"]
                q_u8 = np.frombuffer(blobs[wm["W_U8"]], dtype=np.uint8).astype(np.float32).reshape(nC, nB)
                qscale = np.frombuffer(blobs[wm["per_ch_qscale"]], dtype=np.float32).reshape(nC, 1)
                qbias = np.frombuffer(blobs[wm["per_ch_qbias"]], dtype=np.float32).reshape(nC, 1)
                w_ip = (q_u8 - qbias) * qscale
            elif "quantization_lut_weights_blob" in final_ip_layer:
                q_u8 = (
                    np.frombuffer(blobs[final_ip_layer["quantization_lut_weights_blob"]], dtype=np.uint8)
                    .astype(np.float32)
                    .reshape(nC, nB)
                )
                rng = np.frombuffer(blobs[final_ip_layer["quantization_ranges_blob"]], dtype=np.float32)
                wmin, wmax = rng[:nC].reshape(nC, 1), rng[nC:].reshape(nC, 1)
                w_ip = wmin + q_u8 * (wmax - wmin) / 255.0
            else:
                w_ip = np.frombuffer(blobs[final_ip_layer["blob_weights"]], dtype=np.float32).copy().reshape(nC, nB)
            self.classifier = nn.Linear(nB, nC, bias=True)
            with torch.no_grad():
                self.classifier.weight.copy_(torch.from_numpy(w_ip))
                self.classifier.bias.copy_(torch.from_numpy(b_ip))
        else:
            raise ValueError("No classifier layer found in Espresso net")

    @staticmethod
    def _build_bilstm(layer: dict[str, Any], blobs: dict[int, bytes]) -> nn.LSTM:
        in_dim = layer["input_size"]
        hid_dim = layer["hidden_size"]
        wm = layer["weights"]
        perm = ESPRESSO_TO_TORCH_LSTM_GATES

        def load_w(k_direct: str, k_trans: str, rows: int, cols: int) -> np.ndarray:
            if k_direct in wm:
                mat = np.frombuffer(blobs[wm[k_direct]], dtype=np.float32).copy().reshape(4, hid_dim, cols)
            else:
                mat = np.frombuffer(blobs[wm[k_trans]], dtype=np.float32).copy().reshape(cols, 4 * hid_dim).T.reshape(4, hid_dim, cols)
            return mat[perm].reshape(rows, cols)

        wxf = load_w("W_x", "W_t_x", 4 * hid_dim, in_dim)
        whf = load_w("W_h", "W_t_h", 4 * hid_dim, hid_dim)
        bf = np.frombuffer(blobs[wm["b"]], dtype=np.float32).copy().reshape(4, hid_dim)[perm].reshape(4 * hid_dim)
        wxr = load_w("W_x_reverse", "W_t_x_reverse", 4 * hid_dim, in_dim)
        whr = load_w("W_h_reverse", "W_t_h_reverse", 4 * hid_dim, hid_dim)
        br = np.frombuffer(blobs[wm["b_reverse"]], dtype=np.float32).copy().reshape(4, hid_dim)[perm].reshape(4 * hid_dim)

        lstm = nn.LSTM(in_dim, hid_dim, bidirectional=True, batch_first=False)
        with torch.no_grad():
            lstm.weight_ih_l0.copy_(torch.from_numpy(wxf))
            lstm.weight_hh_l0.copy_(torch.from_numpy(whf))
            lstm.bias_ih_l0.copy_(torch.from_numpy(bf))
            lstm.bias_hh_l0.zero_()
            lstm.weight_ih_l0_reverse.copy_(torch.from_numpy(wxr))
            lstm.weight_hh_l0_reverse.copy_(torch.from_numpy(whr))
            lstm.bias_ih_l0_reverse.copy_(torch.from_numpy(br))
            lstm.bias_hh_l0_reverse.zero_()
        return lstm

    def forward(self, img_input: torch.Tensor) -> torch.Tensor:
        h = img_input
        for kind, params in self.cnn_steps:
            if kind == "conv":
                mname, pre_pad, fused_relu = params
                if pre_pad is not None:
                    h = F.pad(h, pre_pad)
                h = getattr(self, mname)(h)
                if fused_relu:
                    h = F.relu(h)
            elif kind == "pool":
                ks, st, pad_tuple, ceil_mode = params
                if pad_tuple is not None:
                    h = F.pad(h, pad_tuple, value=-65504.0)
                use_ceil = ceil_mode and not torch.onnx.is_in_onnx_export()
                h = F.max_pool2d(h, kernel_size=ks, stride=st, ceil_mode=use_ceil)

        # h: [B, 192, 1, T] -> seq: [T, B, 192]
        seq = h.squeeze(2).permute(2, 0, 1).contiguous()
        s1, _ = self.bilstm1(seq)
        s1 = s1[:, :, : self.hid1] + s1[:, :, self.hid1 :]
        s2, _ = self.bilstm2(s1)
        feat = s2.permute(1, 0, 2).contiguous()
        feat = feat[:, :, : self.hid2] + feat[:, :, self.hid2 :]
        logits = self.classifier(feat)
        if self.output_log_probs:
            return F.log_softmax(logits, dim=-1)
        return F.softmax(logits, dim=-1)
