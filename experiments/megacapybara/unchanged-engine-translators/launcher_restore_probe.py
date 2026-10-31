#!/usr/bin/env python3
"""CPU-only exact native ELF/settings restore and mismatch-preservation gates."""
import argparse,importlib.util,json,tempfile
from pathlib import Path
BASE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('launcher',BASE/'run_native.py');launcher=importlib.util.module_from_spec(spec);spec.loader.exec_module(launcher)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False);checks=[];config=json.loads((BASE/'native-linear-config.json').read_text())
 with tempfile.TemporaryDirectory() as tmp:
  state=Path(tmp);config['engine']=str(state/'missing-original/megacapybara');engine,settings=launcher.restore_engine(config,state);assert engine==state/'native-engine/megacapybara';assert launcher.sha(engine)==config['engine_sha256'];assert launcher.sha(settings)==config['settings_sha256'];assert engine.stat().st_mode&0o100;checks.append('missing_original_restores_exact_elf_and_settings_into_state')
  settings.write_bytes(b'changed settings')
  try:launcher.restore_engine(config,state)
  except AssertionError:assert settings.read_bytes()==b'changed settings';checks.append('changed_restored_settings_rejected_and_preserved')
  else:raise AssertionError('Changed settings accepted')
  settings.write_bytes((launcher.ROOT/config['engine_snapshot']/'settings.json').read_bytes());engine.write_bytes(b'changed restored engine')
  try:launcher.restore_engine(config,state)
  except AssertionError:assert engine.read_bytes()==b'changed restored engine';checks.append('changed_restored_elf_rejected_and_preserved')
  else:raise AssertionError('Changed restored engine accepted')
  original=state/'existing-original';original.mkdir();(original/'megacapybara').write_bytes(b'original mismatch');config['engine']=str(original/'megacapybara')
  try:launcher.restore_engine(config,state)
  except AssertionError:assert (original/'megacapybara').read_bytes()==b'original mismatch';assert not(original/'settings.json').exists();checks.append('existing_wrong_original_elf_never_replaced')
  else:raise AssertionError('Wrong original engine accepted')
 report={'passed':True,'gpu_used':False,'checks':checks,'engine_sha256':config['engine_sha256'],'settings_sha256':config['settings_sha256'],'launcher_sha256':launcher.sha(BASE/'run_native.py')};(a.out/'receipt.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
if __name__=='__main__':main()
