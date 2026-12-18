#!/usr/bin/env python3
"""Local HTTP interface for the OCR engine."""
import argparse
import io
import json
import logging
import threading
from email.parser import BytesParser
from email.policy import default
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError
from apple_ocr_mobile import AppleMobileOCREngine

ROOT = Path(__file__).resolve().parent
MAX_UPLOAD = 20 * 1024 * 1024
MAX_PIXELS = 40_000_000


class Handler(BaseHTTPRequestHandler):
    engine = None
    engine_lock = threading.Lock()

    def respond(self, status, body, content_type):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        self.wfile.write(body)

    def json_response(self, status, payload):
        self.respond(status, json.dumps(payload, ensure_ascii=False).encode(), 'application/json; charset=utf-8')

    def do_GET(self):
        if self.path == '/':
            self.respond(200, (ROOT / 'web' / 'index.html').read_bytes(), 'text/html; charset=utf-8')
        else:
            self.json_response(404, {'error': '页面不存在'})

    def do_POST(self):
        if self.path != '/api/ocr':
            return self.json_response(404, {'error': '接口不存在'})
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if length <= 0 or length > MAX_UPLOAD:
                return self.json_response(413, {'error': '请选择不超过 20 MB 的图片'})
            content_type = self.headers.get('Content-Type', '')
            if not content_type.lower().startswith('multipart/form-data;'):
                return self.json_response(400, {'error': '请通过表单上传图片'})
            body = self.rfile.read(length)
            message = BytesParser(policy=default).parsebytes(
                b'Content-Type: ' + content_type.encode('ascii') + b'\r\nMIME-Version: 1.0\r\n\r\n' + body
            )
            if not message.is_multipart():
                return self.json_response(400, {'error': '上传表单格式错误'})
            part = next((p for p in message.iter_parts() if p.get_param('name', header='content-disposition') == 'image'), None)
            if part is None:
                return self.json_response(400, {'error': '请选择图片'})
            with Image.open(io.BytesIO(part.get_payload(decode=True))) as image:
                if image.width * image.height > MAX_PIXELS:
                    return self.json_response(400, {'error': '图片尺寸过大，请使用不超过 4000 万像素的图片'})
                image = ImageOps.exif_transpose(image).convert('RGB')
                with self.engine_lock:
                    result = self.engine.recognize(image).to_dict()
            self.json_response(200, result)
        except (UnidentifiedImageError, OSError, ValueError, UnicodeError, TypeError):
            self.json_response(400, {'error': '无法读取图片，请上传有效的图片文件'})
        except Exception:
            logging.exception('OCR failed')
            self.json_response(500, {'error': '识别失败，请查看服务端日志'})


def main():
    parser = argparse.ArgumentParser(description='本地图片 OCR Web 服务')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--tier', choices=['int8', 'fp16', 'fp32'], default='int8')
    args = parser.parse_args()
    print(f'正在加载 {args.tier} 模型...', flush=True)
    Handler.engine = AppleMobileOCREngine(tier=args.tier)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f'服务已启动：http://{args.host}:{args.port}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\n正在关闭服务', flush=True)
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
