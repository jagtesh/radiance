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
        assert self.lib.rad_plugin_abi_version()==30, 'ABI 30 plugin required'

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


class Driver:
    def __init__(self, path, hip_mode=False):
        self.lib = c.CDLL(str(path))
        self.allocations, self.modules = [], []
        self.context = c.c_void_p()
        signatures = {
            'cuInit': [c.c_uint], 'cuDeviceGet': [c.POINTER(c.c_int), c.c_int],
            'cuDeviceGetName': [c.c_char_p, c.c_int, c.c_int],
            'cuCtxCreate_v2': [c.POINTER(c.c_void_p), c.c_uint, c.c_int],
            'cuCtxDestroy_v2': [c.c_void_p], 'cuCtxSynchronize': [],
            'cuModuleLoadData': [c.POINTER(c.c_void_p), c.c_void_p],
            'cuModuleUnload': [c.c_void_p],
            'cuModuleGetFunction': [c.POINTER(c.c_void_p), c.c_void_p, c.c_char_p],
            'cuMemAlloc_v2': [c.POINTER(c.c_uint64), c.c_size_t],
            'cuMemFree_v2': [c.c_uint64],
            'cuMemcpyHtoD_v2': [c.c_uint64, c.c_void_p, c.c_size_t],
            'cuMemcpyDtoH_v2': [c.c_void_p, c.c_uint64, c.c_size_t],
            'cuLaunchKernel': [c.c_void_p] + [c.c_uint]*7 + [c.c_void_p, c.POINTER(c.c_void_p), c.POINTER(c.c_void_p)],
            'cuStreamCreate': [c.POINTER(c.c_void_p), c.c_uint],
            'cuStreamDestroy_v2': [c.c_void_p],
            'cuStreamBeginCapture_v2': [c.c_void_p, c.c_int],
            'cuStreamEndCapture': [c.c_void_p, c.POINTER(c.c_void_p)],
            'cuGraphInstantiateWithFlags': [c.POINTER(c.c_void_p), c.c_void_p, c.c_uint64],
            'cuGraphLaunch': [c.c_void_p, c.c_void_p],
            'cuGraphExecDestroy': [c.c_void_p], 'cuGraphDestroy': [c.c_void_p],
            'cuEventCreate': [c.POINTER(c.c_void_p), c.c_uint],
            'cuEventRecord': [c.c_void_p, c.c_void_p],
            'cuEventSynchronize': [c.c_void_p],
            'cuEventElapsedTime': [c.POINTER(c.c_float), c.c_void_p, c.c_void_p],
            'cuEventDestroy_v2': [c.c_void_p],
        }
        # On Linux x86-64 these enumerated HIP driver entry points have the same
        # register/argument ABI as our declared CUDA calls. Device pointer bits
        # are carried in uint64_t storage, not dereferenced on the host.
        hip_names = {
            'cuInit':'hipInit','cuDeviceGet':'hipDeviceGet','cuDeviceGetName':'hipDeviceGetName',
            'cuCtxCreate_v2':'hipCtxCreate','cuCtxDestroy_v2':'hipCtxDestroy',
            'cuCtxSynchronize':'hipDeviceSynchronize','cuModuleLoadData':'hipModuleLoadData',
            'cuModuleUnload':'hipModuleUnload','cuModuleGetFunction':'hipModuleGetFunction',
            'cuMemAlloc_v2':'hipMalloc','cuMemFree_v2':'hipFree',
            'cuMemcpyHtoD_v2':'hipMemcpyHtoD','cuMemcpyDtoH_v2':'hipMemcpyDtoH',
            'cuLaunchKernel':'hipModuleLaunchKernel','cuStreamCreate':'hipStreamCreateWithFlags',
            'cuStreamDestroy_v2':'hipStreamDestroy','cuStreamBeginCapture_v2':'hipStreamBeginCapture',
            'cuStreamEndCapture':'hipStreamEndCapture','cuGraphInstantiateWithFlags':'hipGraphInstantiateWithFlags',
            'cuGraphLaunch':'hipGraphLaunch','cuGraphExecDestroy':'hipGraphExecDestroy',
            'cuGraphDestroy':'hipGraphDestroy','cuEventCreate':'hipEventCreateWithFlags',
            'cuEventRecord':'hipEventRecord','cuEventSynchronize':'hipEventSynchronize',
            'cuEventElapsedTime':'hipEventElapsedTime','cuEventDestroy_v2':'hipEventDestroy',
        }
        assert c.sizeof(c.c_void_p) == 8
        self.api = {}
        for name, sig in signatures.items():
            f = getattr(self.lib, hip_names[name] if hip_mode else name)
            f.argtypes, f.restype = sig, c.c_int
            self.api[name] = f
        self.call('cuInit', 0)
        dev = c.c_int()
        self.call('cuDeviceGet', c.byref(dev), 0)
        name = c.create_string_buffer(256)
        self.call('cuDeviceGetName', name, len(name), dev)
        self.name = name.value.decode()
        self.call('cuCtxCreate_v2', c.byref(self.context), 0, dev)

    def call(self, name, *args):
        rc = self.api[name](*args)
        if rc: raise RuntimeError(f'{name} returned CUDA error {rc}')

    def allocate(self, data):
        # 256-byte guards preserve alignment while detecting adjacent writes.
        guarded = b'\xa5'*256 + data + b'\xa5'*256
        ptr = c.c_uint64()
        self.call('cuMemAlloc_v2', c.byref(ptr), len(guarded))
        self.allocations.append((ptr.value, len(data), bytes(data)))
        host = c.create_string_buffer(guarded)
        self.call('cuMemcpyHtoD_v2', ptr, host, len(guarded))
        return c.c_uint64(ptr.value + 256)

    def read_checked(self, ptr):
        base = ptr.value - 256
        _, n, _ = next(row for row in self.allocations if row[0] == base)
        host = c.create_string_buffer(n + 512)
        self.call('cuMemcpyDtoH_v2', host, base, n + 512)
        raw = host.raw
        if raw[:256] != b'\xa5'*256 or raw[-256:] != b'\xa5'*256:
            raise AssertionError('device allocation guard overwritten')
        return raw[256:-256]

    def close(self):
        for ptr, _, _ in reversed(self.allocations): self.call('cuMemFree_v2', ptr)
        self.allocations.clear()
        for module in reversed(self.modules): self.call('cuModuleUnload', module)
        self.modules.clear()
        if self.context.value:
            self.call('cuCtxDestroy_v2', self.context)
            self.context = c.c_void_p()
