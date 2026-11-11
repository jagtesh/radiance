import re,json,pathlib,hashlib
src=pathlib.Path('/opt/radiance/libr4d/r4d_rows.cpp').read_text()
arrays={m[1]:m[2] for m in re.finditer(r'static const RadConstraint (\w+)\[\] = \{(.*?)\};',src,re.S)}
rows=[]
section=src[src.index('static const RadKernelInfo kKernels[]'):src.index('const void** r4d_dispatch_log')]
for match in re.finditer(r'\{\s*"([^"]+)",\s*"([^"]+)",.*?(?=\n\{\s*"|\n\};)',section,re.S):
 name,op=match.groups(); text=match[0]
 if 'RAD_DOMAIN_DEVICE' not in text:continue
 refs=re.findall(r'ROW\((c\w+)\)',text)
 rows.append((name,op,arrays.get(refs[0],'') if refs else ''))
def admits(body,g):
 uncertain=[]
 for m in re.finditer(r'C_(EQ|LE|GE|DIV|IN)\("([^"]+)",\s*("[^"]*"|[^)]+)\)',body):
  typ,key,value=m.groups()
  if key not in g:
   uncertain.append('absent '+key); continue
  if typ=='IN':ok=g[key] in value.strip('"').split()
  else:
   try:x=int(g[key]);v=128 if value.strip()=='R4D_FP8_BLOCK' else int(value)
   except ValueError: uncertain.append('symbolic '+key+' '+value);continue
   ok={'EQ':x==v,'LE':x<=v,'GE':x>=v,'DIV':x%v==0}[typ]
  if not ok:return False,[]
 return True,uncertain
checks=[
 ('MXFP4 full denoiser', 'cGemmMxfp4A8Tiled', {'M':'257','K':'6144','N':'32768','dtype':'mxfp4a8'},True),
 ('MXFP4 K alignment', 'cGemmMxfp4A8Tiled', {'M':'257','K':'6145','N':'32768','dtype':'mxfp4a8'},False),
 ('MXFP4 N alignment', 'cGemmMxfp4A8Tiled', {'M':'257','K':'6144','N':'32769','dtype':'mxfp4a8'},False),
 ('MXFP4 wrong dtype', 'cGemmMxfp4A8Tiled', {'M':'257','K':'6144','N':'32768','dtype':'bf16'},False),
 ('Krea mod norm', 'cRmsModQ', {'dtype':'bf16','n':'6144','group':'128'},True),
 ('Oversized mod norm', 'cRmsModQ', {'dtype':'bf16','n':'8320','group':'128'},False),
 ('LoRA coded FP8', 'cLoraShrinkWmmaQ', {'R':'64','S':'1','dtype':'fp8_e4m3','group':'128'},True),
 ('LoRA scale alignment', 'cLoraShrinkWmmaQ', {'R':'64','S':'1','dtype':'fp8_e4m3','group':'31'},False),
]
for label,ref,g,want in checks:
 ok,unknown=admits(arrays[ref],g)
 assert ok==want and not unknown,(label,ok,unknown)
reports=[]
paths=[pathlib.Path('/tmp/rad-qwen21-quark-host-iw4zz9kc/plan.log'),*pathlib.Path('/tmp/rad-krea-quark-stage-R1zPr1').glob('*.plan.log')]
for path in paths:
 geometries={}
 for line in path.read_text().splitlines():
  m=re.search(r'resolution: (\w+)\s+(.*?)\s+\[device\]',line)
  if not m:continue
  op,s=m.groups();g={a:b.strip() for a,b in re.findall(r'(\w+)=([^=]*?)(?=\s+\w+=|$)',s)}
  key=op+' '+s
  if key in geometries:continue
  candidates=[];uncertain=[]
  for name,rop,c in rows:
   if op!=rop:continue
   ok,u=admits(c,g)
   if ok:
    if u:uncertain.append({'row':name,'unresolved':u})
    else:candidates.append(name)
  geometries[key]={'candidates':candidates,'uncertain_candidates':uncertain}
 reports.append({'log':str(path),'log_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'unique_geometries':len(geometries),'no_proven_candidate':{k:v for k,v in geometries.items() if not v['candidates']},'geometries':geometries})
result={'scope':'Static necessary-constraint screening only; not production resolver, layout validation, code-object coverage, arithmetic test or GPU execution. Source macro aliases and derived facts are left unresolved.','source_sha256':hashlib.sha256(src.encode()).hexdigest(),'focused_screen_checks_passed':len(checks),'reports':reports}
out=pathlib.Path('/opt/radiance/results/native-image-migration-20261110/gfx1201-static-candidates.json');out.write_text(json.dumps(result,indent=2)+'\n')
for r in reports:
 print(r['log'],r['unique_geometries'],'geometries;',len(r['no_proven_candidate']),'without proven candidate')
 for k,v in r['no_proven_candidate'].items():print(' ',k, v)
