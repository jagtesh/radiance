#!/usr/bin/env python3
"""Build an isolated ABI-matched BF16 linear selector diagnostic home."""
import fcntl,json,pathlib,shutil,subprocess
root=pathlib.Path(__file__).resolve().parents[3];out=root/'build/sustained-150/acceptance-study/bf16-rank'
with open('/tmp/radiance-gpu-experiments.lock','a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 include=out/'include/arch';include.mkdir(parents=True,exist_ok=False)
 header=(root/'arch/common/rad_block_dflash2.h').read_text()
 assert header.count('"gemm_nt_bf16_f32"')==1 and header.count('RAD_STR("hp_dtype", "f32")')==2
 header=header.replace('"gemm_nt_bf16_f32"','"gemm_nt"').replace('RAD_STR("hp_dtype", "f32")','RAD_STR("hp_dtype", g.dtype)')
 (include/'rad_block_dflash2.h').write_text(header)
 source=(root/'arch/qwen35_fp8/qwen35_fp8.cpp').read_text()
 old='dw.hp      = decl_b(b, nm.f("df_hp"),   RAD_F32, {sr, dc.sel_rank});'
 assert source.count(old)==1
 source=source.replace(old,old.replace('RAD_F32','dg.act_dtype'))
 (out/'qwen35_fp8.cpp').write_text(source)
 base=root/'build/sustained-150/forest-integration'
 home=out/'radiance_home';shutil.copytree(base/'radiance_home',home)
 cmd=['c++','-O3','-DNDEBUG','-std=gnu++20','-fPIC','-shared','-I'+str(out/'include'),'-I'+str(root/'abi'),'-I'+str(base/'rad_include'),'-I'+str(base/'rad_include/arch'),str(out/'qwen35_fp8.cpp'),'-o',str(home/'architectures/qwen35_fp8.so')]
 (out/'build-command.json').write_text(json.dumps(cmd,indent=2)+'\n');subprocess.run(cmd,check=True)
 p=json.load(open(root/'build/sustained-150/selector-bf16-ablation/profile.json'))
 p['id']='native-bf16-linear-rank-diagnostic';p['command'][0]=str(base/'bin/radiance')
 p['environment']['RADIANCE_HOME']=str(home)
 p['environment']['RADIANCE_DEBUG_DFLASH_FIRST_REJECTION']='1'
 (out/'profile.json').write_text(json.dumps(p,indent=2)+'\n')
