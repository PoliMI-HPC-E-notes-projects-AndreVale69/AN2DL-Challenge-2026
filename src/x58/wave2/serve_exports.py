"""Temporary authenticated tailnet-only endpoint for approved prediction bundles."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import hmac,shutil
base=Path('/home/andre/AN2DL-X58/outputs/runs/x58/wave2/transfer')
token=(base/'.token').read_text().strip()
allowed={f'{n}.{s}' for n in ('fold4','shared','matched','baseline') for s in ('tar.gz','sha256')}
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.client_address[0]!='100.81.226.65' or not hmac.compare_digest(self.headers.get('Authorization',''),'Bearer '+token):
            self.send_error(403); return
        name=self.path.lstrip('/')
        if name not in allowed or not (base/name).is_file():
            self.send_error(404); return
        p=base/name; self.send_response(200); self.send_header('Content-Length',str(p.stat().st_size)); self.end_headers()
        with p.open('rb') as f: shutil.copyfileobj(f,self.wfile)
ThreadingHTTPServer(('100.84.65.113',18747),Handler).serve_forever()
