#!/usr/bin/env python3
"""Final regression and operand-contract checks; no benchmark repeats."""
import json,subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[2];out=root/'experiments/deepinfer/results/ordered-final-validation';out.mkdir(exist_ok=True)
commands=[['ctest','--test-dir',str(root/'build-deepinfer'),'-R','^(recipe_test|plugin_test|build_test|ops_doc|device_test)$','--output-on-failure','-j','1'],[str(root/'build-deepinfer/bin/rad-native-norm-gather'),str(root/'build-deepinfer/radiance_home/kernels/libr4d.so'),'--check-only']]
results=[]
for i,cmd in enumerate(commands):
 r=subprocess.run(cmd,capture_output=True,text=True,timeout=240);log=out/('ctest.log' if i==0 else 'norm-contract.log');log.write_text(r.stdout+r.stderr);results.append({'command':cmd,'returncode':r.returncode,'log':str(log)})
 if r.returncode:break
assert len(results)==2 and all(r['returncode']==0 for r in results),results
rows=[json.loads(l)for l in (out/'norm-contract.log').read_text().splitlines()if l.startswith('{')];assert rows[-1]['cases']==80 and rows[-1]['operand_shape_contract']
result={'ok':True,'commands':results,'native_norm_correctness_cases':80,'operand_shape_contract':True,'new_candidates_default_enabled':False};(out/'checks.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
