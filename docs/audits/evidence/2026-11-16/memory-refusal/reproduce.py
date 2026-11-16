# Live development validation: stops Swift and performs GPU inference; run intentionally.
import sys,time,json,base64,pathlib,subprocess,concurrent.futures,datetime,tempfile
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from live import router,ident,REF,status
out=pathlib.Path(tempfile.mkdtemp(prefix='radiance-memory-overlap-'))
print('receipts:',out,flush=True)
source='data:image/png;base64,'+base64.b64encode(pathlib.Path(__file__).with_name('person.png').read_bytes()).decode()
for i in range(3):
    router('/manager/stop?model=radiance-swift',method='POST')
    t=time.time()
    r=router('/v1/images/generations',{'model':'krea2','prompt':'A lighthouse beside a calm sea, daylight.','size':'512x512','seed':72})
    assert r.get('data'),r
    print('cycle',i,'Krea warmed default stack',round(time.time()-t,2),'s',flush=True)
    since=datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')
    with concurrent.futures.ThreadPoolExecutor() as pool:
        text=pool.submit(ident)
        t0=time.time();seen=False
        while time.time()-t0<45:
            log=subprocess.check_output(['journalctl','-u','radiance-manager','--since',since,'--no-pager','-o','cat'],text=True)
            if any('[radiance-swift]' in l and 'granted in' in l and '(the startup of radiance-swift)' in l for l in log.splitlines()):
                seen=True;break
            if text.done():break
            time.sleep(.1)
        assert seen,'did not observe a cold Swift startup grant; no race reproduced'
        print('cycle',i,'Swift startup granted; submitting competing LoRA delta load',flush=True)
        start=time.time()
        image=router('/v1/images/edits',{'model':'krea2','lora_profile':'edit','prompt':'Keep this woman and her portrait framing. Use warm sunset light.','image':source,'size':'512x512','seed':371,'reference_position':'aligned'})
        assert image.get('data'),image
        dt=time.time()-start
        decoded=base64.b64decode(image['data'][0]['b64_json']);assert decoded.startswith(b'\x89PNG');(out/f'overlap-{i}.png').write_bytes(decoded)
        h,textdt=text.result();assert h==REF,(h,REF)
    record={'cycle':i,'overlap_edit_seconds':round(dt,3),'swift_seconds':round(textdt,3),'swift_identity':h,'startup_grant_observed':seen}
    (out/f'overlap-{i}.json').write_text(json.dumps(record,indent=2));print(json.dumps(record),flush=True)
    logs=subprocess.check_output(['journalctl','-u','radiance-manager','--since',since,'--no-pager','-o','short-precise'],text=True)
    (out/f'overlap-{i}-journal.log').write_text(logs)
    assert 'claim answered: REFUSE' not in logs
    assert not any('claim ' in l and ' refused:' in l for l in logs.splitlines()),'a real claim was refused'
    assert 'unsafe reclamation plan rejected' not in logs, 'production gate rejected a live plan'
print('3 cold-start/LoRA overlaps passed with identity preserved',flush=True)
