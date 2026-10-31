#!/usr/bin/python3
"""CPU HTTP stand-in used only to validate launcher lifecycle/error guards."""
import argparse,json,os,signal,sys
from http.server import BaseHTTPRequestHandler,HTTPServer
parser=argparse.ArgumentParser();parser.add_argument('--port',type=int);parser.add_argument('--host');args,_=parser.parse_known_args()
def stop(*_):
 if os.environ.get('LAUNCHER_MOCK_LATE_FAILURE')=='1':print('[MC_LAUNCH_ERROR] CPU regression late shutdown error rc=801',file=sys.stderr,flush=True)
 raise SystemExit(0)
signal.signal(signal.SIGTERM,stop)
class Handler(BaseHTTPRequestHandler):
 def log_message(self,*args):pass
 def answer(self,value):
  payload=json.dumps(value).encode();self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(payload)));self.end_headers();self.wfile.write(payload)
 def do_GET(self):self.answer({'data':[{'id':'cpu-regression'}]} if self.path=='/v1/models' else {'cpu_mock':True})
 def do_POST(self):
  request=json.loads(self.rfile.read(int(self.headers['Content-Length'])));prompt=request['messages'][0]['content'];self.answer({'choices':[{'message':{'content':'HELLO' if 'HELLO' in prompt else '{"answer":42}'},'finish_reason':'stop'}]})
HTTPServer((args.host,args.port),Handler).serve_forever()
