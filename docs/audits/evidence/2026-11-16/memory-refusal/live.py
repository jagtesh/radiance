#!/usr/bin/env python3
"""Live helpers for the fix agent. The key is read from its file and never printed."""
import hashlib, json, sys, time, urllib.request
KEY = [l.strip() for l in open('/opt/radiance/runtime/manager/api-keys') if l.strip() and not l.startswith('#')][0]
REF = 'a3e484936d53d8e1'
def router(path, body=None, method=None, timeout=900):
    data = json.dumps(body).encode() if body is not None else (b'' if method == 'POST' else None)
    req = urllib.request.Request('http://127.0.0.1:8000' + path, data=data, method=method or ('POST' if data is not None else 'GET'))
    req.add_header('Authorization', 'Bearer ' + KEY)
    if body is not None: req.add_header('Content-Type', 'application/json')
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
    try: return json.loads(raw)
    except Exception: return raw.decode(errors='replace')
def ident():
    t0 = time.time()
    r = router('/v1/chat/completions', {'model': 'radiance-swift', 'max_tokens': 200, 'temperature': 0, 'seed': 1,
        'messages': [{'role': 'user', 'content': 'List the first twelve prime numbers and explain briefly why 1 is not prime.'}]})
    m = r['choices'][0]['message']
    t = m.get('content', '') + '|R|' + (m.get('reasoning_content') or '')
    return hashlib.sha256(t.encode()).hexdigest()[:16], time.time() - t0
def status():
    s = router('/manager/status')
    return s
def worker(name):
    return next(w for w in status()['workers'] if w['model'] == name)
def idle_wait(timeout=600):
    t0 = time.time(); n = 0
    while time.time() - t0 < timeout:
        if sum(w['in_flight'] + w['held'] for w in status()['workers']) == 0:
            n += 1
            if n >= 3: return True
        else: n = 0
        time.sleep(2)
    return False
def card():
    import glob
    d = glob.glob('/sys/class/drm/card*/device/mem_info_vram_used')[0].rsplit('/', 1)[0]
    u = int(open(d + '/mem_info_vram_used').read()); t = int(open(d + '/mem_info_vram_total').read())
    return u / 2**30, t / 2**30
if __name__ == '__main__':
    c = sys.argv[1]
    if c == 'ident':
        n = int(sys.argv[2]) if len(sys.argv) > 2 else 1
        for i in range(n):
            h, dt = ident(); print(h, h == REF, '%.2f s' % dt, flush=True)
    elif c == 'card':
        print('card used %.2f of %.2f GiB' % card())
    elif c == 'vram':
        print(status()['manager']['vram_blocks'])
    elif c == 'idle':
        print(idle_wait())
    elif c == 'post':
        print(router(sys.argv[2], method='POST'))
