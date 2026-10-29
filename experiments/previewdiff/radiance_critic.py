"""Use the reserved critic lane of the already resident Radiance process."""
import base64
import json
import os
from pathlib import Path
import time
import urllib.request

from .critic import CriticError, SYSTEM, parse_review


class RadianceCritic:
    def __init__(self,config):
        self.config=config
        self.ready=None
        self.timeout=config.get('timeout',180)
        self.opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        variable=config.get('api_key_env')
        if variable:
            self.key=os.environ[variable]
        else:
            # Reuse the deployment's configured credential without logging it or
            # putting a second copy in the critic profile.
            import yaml
            settings=yaml.safe_load(Path(config['router_config']).read_text())
            self.key=settings['apiKeys'][0]

    def request(self,path,body=None):
        request=urllib.request.Request(self.config['base_url'].rstrip('/')+path,
            data=None if body is None else json.dumps(body).encode(),
            headers={'Authorization':'Bearer '+self.key,'Content-Type':'application/json'})
        with self.opener.open(request,timeout=self.timeout) as response:
            payload=response.read(2*1024*1024+1)
        if len(payload)>2*1024*1024:
            raise CriticError('Radiance critic response exceeds 2 MiB')
        return json.loads(payload)

    def __enter__(self):
        running=self.request('/running')['running']
        if not any(row['model']==self.config['backend_model'] and row['state']=='ready' for row in running):
            raise CriticError('Radiance must already be resident; the critic will not load or swap models')
        info=self.request('/upstream/'+self.config['backend_model']+'/server_info')
        server=info['server']
        if server.get('critic',{}).get('concurrency',0)<1:
            raise CriticError('The resident Radiance process has no reserved critic lane; no review submitted')
        self.ready=dict(ready=True,model=self.config['model'],backend_model=self.config['backend_model'],
            normal_concurrency=server['normal_concurrency'],critic=server['critic'],
            version=server.get('version'),engine=info.get('engine'))
        return self

    def review(self,png,prompt,*,stage):
        if stage not in ('preview','final'):
            raise ValueError('Invalid review stage')
        if not png.startswith(b'\x89PNG\r\n\x1a\n') or len(png)>8*1024*1024:
            raise ValueError('Critic input must be a PNG of at most 8 MiB')
        body=dict(model=self.config['backend_model'],stream=False,max_tokens=128,
            temperature=0,enable_thinking=False,cache_prompt=False,
            messages=[dict(role='system',content=SYSTEM),dict(role='user',content=[
                dict(type='image_url',image_url=dict(url='data:image/png;base64,'+base64.b64encode(png).decode())),
                dict(type='text',text=json.dumps(dict(stage=stage,requested_scene=prompt)))])])
        start=time.monotonic()
        # This passthrough bypasses the router's public global inference gate.
        # Radiance's private handler enforces critic classification and limits.
        raw=self.request('/upstream/'+self.config['model']+'/internal/critic/chat/completions',body)
        try:
            choice=raw['choices'][0]
            if choice['finish_reason']!='stop':
                raise ValueError('Critic answer was truncated or failed')
            assessment=parse_review(choice['message']['content'])
        except (KeyError,IndexError,TypeError,ValueError) as error:
            raise CriticError('Invalid critic assessment: '+str(error),raw=raw) from error
        return dict(assessment=assessment,raw=raw,elapsed_s=time.monotonic()-start)

    def __exit__(self,*args):
        # The model belongs to the serving process, not this temporary client.
        return None
