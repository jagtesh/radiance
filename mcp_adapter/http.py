"""Original Basic credential/LAN policy and media routes on the existing client ports."""
import asyncio
import base64
import ipaddress
import json
import re
import secrets
from pathlib import Path
from urllib.parse import urlsplit

import bcrypt
from mcp.server.transport_security import TransportSecuritySettings
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route

from .server import create_server
from .uploads import Uploads

UUID = r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}'
PUBLIC_MEDIA = re.compile(rf'^/(?:images|media)/({UUID}/(?:image-[0-9]{{3,}}\.(?:png|jpg|webp)|video-[0-9]{{3,}}\.(?:mp4|webm|mkv)))$')
PRIVATE_RECORD = re.compile(rf'^{UUID}/[A-Za-z0-9_.-]+\.json$')


def legacy_policy(config, name):
    server = config['apps']['http']['servers'][name]
    accounts, networks = [], []
    def walk(value):
        if isinstance(value, dict):
            basic = value.get('http_basic')
            if basic:
                if basic.get('hash', {}).get('algorithm') != 'bcrypt':
                    raise ValueError('Legacy MCP credentials must use bcrypt')
                accounts.extend(basic['accounts'])
            for item in value.values(): walk(item)
        elif isinstance(value, list):
            for item in value: walk(item)
    walk(server)
    for route in server['routes']:
        if route.get('terminal') and any(h.get('handler') == 'static_response' and h.get('status_code') == 403 for h in route.get('handle', [])):
            for match in route.get('match', []):
                for denied in match.get('not', []):
                    networks.extend(denied.get('remote_ip', {}).get('ranges', []))
    if not accounts or not networks:
        raise ValueError('Legacy MCP authentication/LAN restriction not found; refusing public startup')
    return accounts, [ipaddress.ip_network(n) for n in networks]


class AuthGuard:
    def __init__(self, app, accounts, networks):
        self.app, self.accounts, self.networks = app, accounts, networks

    def authorized(self, header):
        try:
            scheme, value = header.split(' ', 1)
            if scheme.lower() != 'basic' or len(value) > 2048: return False
            user, password = base64.b64decode(value, validate=True).split(b':', 1)
            if len(password) > 72: return False
            for account in self.accounts:
                if secrets.compare_digest(user, account['username'].encode()):
                    return bcrypt.checkpw(password, account['password'].encode())
        except (ValueError, UnicodeError): pass
        return False

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return await self.app(scope, receive, send)
        try:
            ip = ipaddress.ip_address(scope['client'][0])
            allowed = any(ip in n for n in self.networks)
        except (ValueError, TypeError): allowed = False
        if not allowed:
            return await Response('LAN access only', 403)(scope, receive, send)
        path = scope['path']
        public = ((scope['method'] in ('GET', 'HEAD') and PUBLIC_MEDIA.fullmatch(path))
                  or (scope['method'] == 'PUT' and re.fullmatch('/uploads/[0-9a-f]{64}', path))
                  or path == '/health')
        if not public:
            header = dict(scope.get('headers', [])).get(b'authorization', b'').decode('latin1')
            if not await asyncio.to_thread(self.authorized, header):
                return await Response('Authentication required', 401,
                    headers={'WWW-Authenticate': 'Basic realm="restricted"'})(scope, receive, send)
        return await self.app(scope, receive, send)


def create_app(settings, listener, registry, runner, proxy_config):
    accounts, networks = legacy_policy(proxy_config, listener['legacy_server'])
    public_url = listener['public_url'].rstrip('/')
    uploads = Uploads(runner, public_url)
    server = create_server(registry, runner, public_url, settings['wait_seconds'], uploads)
    host = urlsplit(public_url).netloc
    allowed_hosts = [host, f'127.0.0.1:{listener["port"]}', f'localhost:{listener["port"]}']
    # Uvicorn sees the client address directly, not a forwarded/proxy header.
    app = server.streamable_http_app(stateless_http=True, json_response=True,
        max_request_body_size=48 * 1024 * 1024,
        transport_security=TransportSecuritySettings(allowed_hosts=allowed_hosts,
            allowed_origins=[public_url, f'http://127.0.0.1:{listener["port"]}', f'http://localhost:{listener["port"]}']))
    async def health(request):
        return JSONResponse({'status': 'ok', 'backend': 'radiance-manager'})
    async def media(request):
        match = PUBLIC_MEDIA.fullmatch(request.url.path)
        if not match: return Response(status_code=404)
        path = (runner.runs_dir / match[1]).resolve()
        if not path.is_relative_to(runner.runs_dir.resolve()) or not path.is_file():
            return Response(status_code=404)
        return FileResponse(path, headers={'X-Content-Type-Options': 'nosniff', 'Referrer-Policy': 'no-referrer'})
    async def record(request):
        relative = request.path_params['path']
        if not PRIVATE_RECORD.fullmatch(relative): return Response(status_code=404)
        path = (runner.runs_dir / relative).resolve()
        if not path.is_relative_to(runner.runs_dir.resolve()) or not path.is_file(): return Response(status_code=404)
        return FileResponse(path, media_type='application/json', headers={'Cache-Control': 'no-store'})
    app.router.routes.extend([Route('/health', health),
        Route('/images/{path:path}', media, methods=['GET', 'HEAD']),
        Route('/media/{path:path}', media, methods=['GET', 'HEAD']),
        Route('/artifacts/{path:path}', record, methods=['GET', 'HEAD']), *uploads.routes()])
    return AuthGuard(app, accounts, networks)
