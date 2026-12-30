"""Receive browser SHAPE actions and mirror them to the Cyberwave twin."""
from __future__ import annotations
import argparse, json, os
import time
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from cyberwave import Cyberwave

ROOT = Path(__file__).resolve().parents[1]

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=8765)
    args = p.parse_args()
    if not os.getenv('CYBERWAVE_API_KEY'):
        raise SystemExit('CYBERWAVE_API_KEY is required in this terminal')
    resources = json.loads((ROOT / '.local/resources.json').read_text())
    client = Cyberwave(mode='playground', workspace_id=resources['workspace_id'], environment_id=resources['environment_id'])
    transport = client.mqtt; transport.connect()
    if not transport.connected: raise RuntimeError('MQTT did not connect')
    topic = f"{transport.topic_prefix}cyberwave/joint/{resources['twin_id']}/update"
    stats = {'received': 0, 'published': 0, 'errors': 0}
    session_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8]
    class Handler(BaseHTTPRequestHandler):
        def do_OPTIONS(self):
            self.send_response(204); self.send_header('Access-Control-Allow-Origin', '*'); self.send_header('Access-Control-Allow-Headers', 'Content-Type'); self.end_headers()
        def do_POST(self):
            if self.path != '/action': self.send_error(404); return
            try:
                payload = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))))
                positions = payload['positions']
                names = [f'_{i}' for i in range(1, 7)]
                msg = {
                    'positions': dict(zip(names, positions)),
                    # Real values when the sender provides them (stream_to_cyberwave.py does);
                    # the browser Policy Lab sends positions only, so those stay zero-filled.
                    'velocities': dict(zip(names, payload.get('velocities') or [0.0] * 6)),
                    'efforts': dict(zip(names, payload.get('efforts') or [0.0] * 6)),
                    'timestamp': payload.get('timestamp', time.time()),
                    'source_type': 'sim', 'source_subtype': payload.get('source', 'shape_policy_lab'),
                    'session_id': session_id, 'shape': payload.get('shape', {}),
                }
                stats['received'] += 1
                if transport.publish(topic, msg): stats['published'] += 1
                else: stats['errors'] += 1
                self.send_response(204)
            except Exception:
                stats['errors'] += 1; self.send_response(400)
            self.send_header('Access-Control-Allow-Origin', '*'); self.end_headers()
        def log_message(self, *_): pass
    print(f'Cyberwave bridge connected; listening on http://{args.host}:{args.port}')
    try: ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()
    except KeyboardInterrupt: print(stats)

if __name__ == '__main__': main()
