#!/usr/bin/env python3
"""Build an isolated BF16-selector diagnostic; never change the native bundle."""
import fcntl
import json
from pathlib import Path
import shutil
import subprocess

root = Path(__file__).resolve().parents[3]
with open('/tmp/radiance-gpu-experiments.lock', 'a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    out = root/'build/sustained-150/selector-bf16-ablation'
    out.mkdir(parents=True, exist_ok=False)
    include = out/'include/arch'
    include.mkdir(parents=True)
    header = (root/'arch/common/rad_block_dflash2.h').read_text()
    assert header.count('"gemm_nt_bf16_f32"') == 1
    assert header.count('RAD_STR("hp_dtype", "f32")') == 2
    header = header.replace('"gemm_nt_bf16_f32"', '"gemm_nt"')
    header = header.replace('RAD_STR("hp_dtype", "f32")', 'RAD_STR("hp_dtype", g.dtype)')
    (include/'rad_block_dflash2.h').write_text(header)
    source = (root/'arch/qwen35_fp8/qwen35_fp8.cpp').read_text()
    old = 'dw.hp      = decl_b(b, nm.f("df_hp"),   RAD_F32, {sr, dc.sel_rank});'
    assert source.count(old) == 1
    source = source.replace(old, old.replace('RAD_F32', 'dg.act_dtype'))
    source = source.replace('"0.1.0"', '"0.1.1-selector-bf16-diagnostic"')
    (out/'qwen35_fp8.cpp').write_text(source)
    home = out/'radiance_home'
    home.mkdir()
    base = root/'build/sustained-150/native/radiance_home'
    for entry in base.iterdir():
        if entry.name != 'architectures':
            if entry.is_dir():
                shutil.copytree(entry, home/entry.name)
            else:
                shutil.copy2(entry, home/entry.name)
    (home/'architectures').mkdir()
    cmd = ['c++', '-O3', '-DNDEBUG', '-std=gnu++20', '-fPIC', '-shared',
           '-I'+str(out/'include'), '-I'+str(root/'abi'),
           '-I'+str(root/'build/sustained-150/native/rad_include'),
           '-I'+str(root/'build/sustained-150/native/rad_include/arch'),
           str(out/'qwen35_fp8.cpp'), '-o', str(home/'architectures/qwen35_fp8.so')]
    (out/'build-command.json').write_text(json.dumps(cmd, indent=2)+'\n')
    subprocess.run(cmd, check=True)
    profile = json.loads((root/'experiments/megacapybara/sustained/experimental-linear.json').read_text())
    profile['id'] = 'selector-bf16-ablation'
    profile['environment']['RADIANCE_HOME'] = str(home)
    (out/'profile.json').write_text(json.dumps(profile, indent=2)+'\n')
    block = json.loads((root/'experiments/megacapybara/sustained/experimental-block.json').read_text())
    block['id'] = 'selector-bf16-mc-block-ablation'
    block['environment']['RADIANCE_HOME'] = str(home)
    block['environment']['RADIANCE_MCPROTO_BASE_HOME'] = str(home)
    (out/'block-profile.json').write_text(json.dumps(block, indent=2)+'\n')
    print(out)
