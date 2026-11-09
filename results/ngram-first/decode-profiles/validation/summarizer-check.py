import importlib.util,json,tempfile
from pathlib import Path
spec=importlib.util.spec_from_file_location('s','tools/dflash/decode_profile_summary.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
with tempfile.TemporaryDirectory() as temp:
 p=Path(temp); manifest={'prompts':[{'id':'code'}],'sampling':[{'name':'greedy'}],'repeats':1,'require_cache_hit':True}
 (p/'manifest.json').write_text(json.dumps(manifest))
 sample={'id':'code-greedy-0','profile':'default','sampling':'greedy','repeat':0,'ok':True,'tokens':[1,2], 'prompt_sha256':'abc','generation_tps':100.,'client_ttft_ms':20.,'metrics_delta':{},'request':{'n_predict':2},'final':{'stop_type':'limit','timings':{'prompt_n':10,'cache_n':4096,'prompt_ms':5.,'predicted_n':2}}}
 f=p/'code-greedy-0.json';f.write_text(json.dumps(sample));r=m.summarize([('df8',p)]);assert r['table'][0]['prompt_tokens']==[4106]
 sample['final']['timings']['cache_n']=0;f.write_text(json.dumps(sample))
 try:m.summarize([('df8',p)])
 except ValueError:pass
 else:raise AssertionError('missed invalid cache hit')
 sample['final']['timings']['cache_n']=4096;sample['request']['n_predict']=-1;sample['final']['stop_type']='eos';f.write_text(json.dumps(sample));assert m.summarize([('df8',p)])['table'][0]['stops']==['eos']
print('summarizer: cached prompt accounting, cache-miss rejection and natural-stop output passed')
