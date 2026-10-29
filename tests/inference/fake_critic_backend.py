"""CPU-only backend for proving router identity and nested private dispatch."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import threading
import time


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--port',type=int,required=True)
    args=parser.parse_args()
    release=threading.Event()
    lock=threading.Lock()
    critic_gate=threading.Semaphore(1)
    state=dict(normal_active=0,critic_active=0,critic_peak=0,pid=os.getpid())

    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args): pass
        def reply(self,status,value):
            payload=json.dumps(value).encode()
            self.send_response(status);self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(payload)));self.end_headers();self.wfile.write(payload)
        def do_GET(self):
            if self.path=='/v1/models':
                self.reply(200,dict(data=[dict(id='radiance-swift',owned_by='test')]))
            elif self.path=='/release':
                release.set();self.reply(200,dict(released=True))
            else:
                with lock: value=dict(state)
                self.reply(200,value)
        def do_POST(self):
            body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            critic=self.path=='/internal/critic/chat/completions'
            if critic:
                with critic_gate:
                    with lock:
                        state['critic_active']+=1
                        state['critic_peak']=max(state['critic_peak'],state['critic_active'])
                        value=dict(state)
                    time.sleep(.05)
                    with lock: state['critic_active']-=1
            else:
                with lock: state['normal_active']+=1
                if body.get('hold'): release.wait(10)
                with lock:
                    value=dict(state)
                    state['normal_active']-=1
            value['request']=body
            self.reply(200,value)

    ThreadingHTTPServer(('127.0.0.1',args.port),Handler).serve_forever()


if __name__=='__main__': main()
