import sys,json,base64,time
sys.path.insert(0,'scripts'); import manager_client as mc
c=mc.Conf('radiance.conf'); cl=mc.Client(c.manager_url(),c.api_key())
P="rlywinnie, full body shot of a fashion model standing in a sunlit studio, looking at the camera, wearing a beige linen dress, natural light, photograph"
V={'A-as-now':["winnie:1","openkrea2:0.8","realism:1.2"],'B-realism-0.3':["winnie:1","openkrea2:0.8","realism:0.3"],'C-no-character':["openkrea2:0.8","realism:1.2"],'D-plain-decoder':["winnie:1","openkrea2:0.8","realism:1.2"]}
for name in sys.argv[1:]:
    t=time.time()
    st,b=cl.post('/v1/images/generations',{'model':'krea2','prompt':P,'size':'1536x1536','seed':4242,'loras':V[name],'response_format':'b64_json','output_format':'png'})
    if st!=200: print(name,st,b[:300]); continue
    open(f'results/eye-artifacts/{name}.png','wb').write(base64.b64decode(json.loads(b)['data'][0]['b64_json']))
    print(name,round(time.time()-t,1),'s')
