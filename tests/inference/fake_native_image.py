"""CPU HTTP stand-in for native image router lifecycle tests; no inference."""
import argparse
from aiohttp import web

parser = argparse.ArgumentParser()
parser.add_argument('--port', required=True, type=int)
args = parser.parse_args()
app = web.Application()
async def health(request):
    return web.json_response({'status': 'ready'})
async def image(request):
    return web.json_response({'data': [{'b64_json': 'iVBORw0KGgo='}]})
app.router.add_get('/health', health)
app.router.add_get('/v1/models', lambda request: web.json_response({'data': []}))
app.router.add_post('/v1/images/generations', image)
web.run_app(app, host='127.0.0.1', port=args.port)
