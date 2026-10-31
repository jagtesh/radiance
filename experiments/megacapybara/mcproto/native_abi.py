"""Guarded calls through Radiance's public native kernel ABI for integration gates."""
import ctypes as c
import math

class Tensor(c.Structure):
    _fields_=[('data',c.c_void_p),('dtype',c.c_uint32),('rank',c.c_uint32),
              ('shape',c.c_int64*6),('stride',c.c_int64*6)]
class Param(c.Structure):
    _fields_=[('key',c.c_char_p),('kind',c.c_int),('ival',c.c_longlong),
              ('ihi',c.c_longlong),('sval',c.c_char_p),('dval',c.c_double)]
class Args(c.Structure):
    _fields_=[('t',c.POINTER(Tensor)),('n_t',c.c_int),('p',c.POINTER(Param)),('n_p',c.c_int),
              ('scratch',c.c_void_p),('scratch_bytes',c.c_int64),('instance',c.c_void_p),
              ('rank',c.c_int),('world_size',c.c_int)]

class NativeOps:
    def __init__(self, driver, library):
        self.d=driver;self.lib=c.CDLL(str(library))
        self.lib.rad_plugin_abi_version.restype=c.c_uint32
        assert self.lib.rad_plugin_abi_version()==29, 'ABI 29 plugin required'

    def call(self, raw, specs, name, params=None, writable=(), expected=0, scratch=None):
        first=len(self.d.allocations)
        try:
            pointers=[self.d.allocate(v) for v in raw]
            tensors=(Tensor*len(specs))()
            for t,spec in zip(tensors,specs):
                if spec is None: continue
                field,dtype,shape,*rest=spec
                strides=rest[0] if rest else [math.prod(shape[i+1:]) for i in range(len(shape))]
                t.data=pointers[field].value;t.dtype=dtype;t.rank=len(shape)
                for i,(a,b) in enumerate(zip(shape,strides)):t.shape[i]=a;t.stride[i]=b
            pv=[]
            for k,v in (params or {}).items():
                p=Param();p.key=k.encode()
                if isinstance(v,str):p.kind=2;p.sval=v.encode()
                elif isinstance(v,float):p.kind=4;p.dval=v
                else:p.kind=1;p.ival=v
                pv.append(p)
            pp=(Param*len(pv))(*pv)
            a=Args(tensors,len(tensors),pp,len(pp),None,0,None,0,1)
            if scratch is not None:a.scratch=pointers[scratch].value;a.scratch_bytes=len(raw[scratch])
            fn=getattr(self.lib,name);fn.argtypes=[c.POINTER(Args),c.c_void_p];fn.restype=c.c_int
            rc=fn(c.byref(a),None)
            if expected==0:assert rc==0,(name,rc)
            else:assert rc<0,(name,'expected rejection',rc)
            self.d.call('cuCtxSynchronize')
            result=[self.d.read_checked(p) for p in pointers]
            for i,(before,after) in enumerate(zip(raw,result)):
                if expected or i not in writable:assert before==after,(name,'unexpected mutation',i)
            return result
        finally:
            while len(self.d.allocations)>first:
                p,_,_=self.d.allocations.pop();self.d.call('cuMemFree_v2',p)
