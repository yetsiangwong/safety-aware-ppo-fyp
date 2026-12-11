"""Local web server for the 3D showcase.

    python -m safety_aware_driving.world3d.server  (then open http://localhost:8600)

The simulation runs in Python; the browser draws it with Three.js. One run is
active at a time. Standard library only.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import threading
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .sim import EVENTS, SCENES, WEATHER, Session

STATIC = Path(__file__).resolve().parent/'static'
SEEDS = [22, 11, 33]
DEFAULT_SCENE_SEEDS = {'highway': 7000, 'city': 7001}
# Highway scenes where each scripted event finds its vehicle (the trigger needs a car in range).
EVENT_SCENE_SEEDS = {'normal': 7000, 'sudden_brake': 7010, 'cut_in': 7003, 'stopped_vehicle': 7000, 'traffic_slowdown': 7000,
                     'accident': 7000}

_lock = threading.Lock()
_active: dict = {}
_requests = {'issued': 0, 'active': 0}


def _options():
    return {'scenes': {k: v.title for k, v in SCENES.items()},
            'durations': {k: v.duration_s for k, v in SCENES.items()},
            'weather': {k: v.title for k, v in WEATHER.items()},
            'events': EVENTS, 'seeds': SEEDS, 'scene_seeds': DEFAULT_SCENE_SEEDS,
            'event_scene_seeds': EVENT_SCENE_SEEDS}


def _start(body):
    scene = body.get('scene', 'highway')
    options = dict(scene=scene, weather=body.get('weather', 'clear'), event=body.get('event', 'normal'),
                   seed=int(body.get('seed', 22)), guard=bool(body.get('guard', False)),
                   scene_seed=int(body.get('scene_seed') or DEFAULT_SCENE_SEEDS.get(scene, 7000)))
    if options['seed'] not in SEEDS:
        raise ValueError('Unknown model seed')
    with _lock:
        _requests['issued'] += 1
        number = _requests['issued']
    session = Session(**options)  # Slow (model load); requests may overlap here.
    key = uuid.uuid4().hex[:12]
    with _lock:
        if number < _requests['active']:  # A newer run already started: never replace it.
            session.stop()
            raise ValueError('Superseded by a newer run')
        _requests['active'] = number
        for old in _active.values():
            old.stop()
        _active.clear()
        _active[key] = session
    return {'session': key, 'world': session.world, 'options': options}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def _send(self, status, payload, content_type='application/json'):
        data = payload if isinstance(payload, bytes) else json.dumps(payload, allow_nan=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == '/api/options':
            return self._send(200, _options())
        if url.path == '/api/frames':
            query = parse_qs(url.query)
            session = _active.get(query.get('session', [''])[0])
            if session is None:
                return self._send(404, {'error': 'No such run; start a new one.'})
            frames, done = session.frames(int(query.get('since', ['0'])[0]))
            return self._send(200, {'frames': frames, 'done': done, 'error': session.error})
        name = 'index.html' if url.path in ('/', '/index.html') else url.path.lstrip('/')
        path = (STATIC/name).resolve()
        if STATIC not in path.parents or not path.is_file():
            return self._send(404, {'error': 'Not found'})
        content_type = mimetypes.guess_type(path.name)[0] or 'application/octet-stream'
        if path.suffix == '.js':
            content_type = 'text/javascript'
        return self._send(200, path.read_bytes(), content_type)

    def do_POST(self):
        if urlparse(self.path).path != '/api/start':
            return self._send(404, {'error': 'Not found'})
        try:
            body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))) or b'{}')
            return self._send(200, _start(body))
        except (ValueError, KeyError) as exc:
            return self._send(400, {'error': str(exc)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8600)
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()
    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    url = f'http://localhost:{args.port}'
    print(f'SafeDrive 3D showcase: {url}  (Ctrl+C to stop)', flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for session in _active.values():
            session.stop()


if __name__ == '__main__':
    main()
