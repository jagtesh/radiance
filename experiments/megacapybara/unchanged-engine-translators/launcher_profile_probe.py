#!/usr/bin/env python3
"""CPU-only proof that restored forest launcher settings match the live trial."""
import argparse,importlib.util,json
from pathlib import Path
BASE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('launcher',BASE/'run_native.py');launcher=importlib.util.module_from_spec(spec);spec.loader.exec_module(launcher)
def options(command):
 values={};i=1
 while i<len(command):
  flag=command[i];assert flag.startswith('--') and flag not in values
  value=command[i+1] if i+1<len(command) and not command[i+1].startswith('--') else True;values[flag]=value;i+=1 if value is True else 2
 return values
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--trial',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False);config=json.loads((BASE/'native-forest-config.json').read_text());prepared=json.loads((Path(config['state_directory'])/'prepared.json').read_text());trial=json.loads((a.trial/'receipt.json').read_text());assert prepared['profile']==config['profile']
 cmd=launcher.build_command(config,prepared,Path('/tmp/not-executed'));assert options(cmd)==options(trial['command'])
 env=launcher.build_environment(config,prepared,Path('/tmp/not-executed'));original=trial['environment_overrides'];pathkeys={'MC_REAL_CUDA_LIB','MC_PTX_OVERRIDE_DIR','MC_TENSOR_SENTINEL','MC_TENSOR_OUTPUT_DIR'};keys={k for k in env if k.startswith(('MC_','MEGACAPYBARA_'))}|{k for k in original if k.startswith(('MC_','MEGACAPYBARA_'))}
 for key in keys-pathkeys:assert env.get(key)==original.get(key),(key,env.get(key),original.get(key))
 hashes={}
 for key in ('LD_AUDIT','MC_REAL_CUDA_LIB','ZLUDA_CUDA_LIB'):
  x=launcher.sha(env[key]);y=launcher.sha(original[key]);assert x==y;(hashes.setdefault('libraries',{})[key])=x
 x=launcher.sha(Path(prepared['runtime'])/'trace/libcuda.so.1');y=launcher.sha(Path(original['MC_REAL_CUDA_LIB']).parent/'trace/libcuda.so.1');assert x==y;hashes['trace']=x
 for item in prepared['ptx_payloads']:
  name=item['original_fatbin_sha256']+'.ptx';x=launcher.sha(Path(prepared['overrides'])/name);y=launcher.sha(Path(original['MC_PTX_OVERRIDE_DIR'])/name);assert x==y==item['replacement_sha256'];hashes.setdefault('ptx',{})[name]=x
 assert hashes['libraries']['LD_AUDIT']==trial['audit_sha256'];assert prepared['engine_sha256']==trial['engine_sha256'];assert config['gpu_lock']=='/tmp/radiance-gpu-experiments.lock'
 report={'passed':True,'gpu_used':False,'scope':'CPU command/environment/artifact identity check against livev21. Does not replace shared launcher live smoke or claim graph execution/correctness solely from config. Relocated output/cache/runtime directories are explicit.','trial':str(a.trial),'native_options':options(cmd),'semantic_environment':{k:env[k] for k in sorted(keys-pathkeys)},'relocated_path_keys':sorted(pathkeys),'hashes':hashes,'launcher_sha256':launcher.sha(BASE/'run_native.py'),'config_sha256':launcher.sha(BASE/'native-forest-config.json')};(a.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({'passed':True,'named_native_options':len(options(cmd)),'identical_ptx_payloads':len(hashes['ptx'])}))
if __name__=='__main__':main()
