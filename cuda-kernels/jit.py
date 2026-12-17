"""Compile local CUDA C++ for the active GPU. No external compiler required."""
from pathlib import Path
import ctypes as C
import torch
P,I,S=C.c_void_p,C.c_int,C.c_size_t
def check(status):
    if status: raise RuntimeError(f'CUDA status {status}')

class Module:
    def __init__(self):
        torch.cuda.init()
        torch.empty(1,device='cuda')
        self.driver=d=C.WinDLL('nvcuda.dll')
        lib=Path(torch.__file__).parent/'lib'
        nv=C.WinDLL(str(next(lib.glob('nvrtc64_*_0.dll'))))
        self.nv=nv
        self.props={}
        for key,code in [('sm_khz',13),('memory_khz',36),('bus_bits',37),('sm_count',16)]:
            v=I()
            check(d.cuDeviceGetAttribute(C.byref(v),code,0))
            self.props[key]=v.value
        arch='sm_%s%s'%torch.cuda.get_device_capability()
        pr=P()
        src=Path(__file__).with_name('kernels.cu').read_bytes()
        check(nv.nvrtcCreateProgram(C.byref(pr),src,b'kernels.cu',0,None,None))
        opts=(C.c_char_p*2)(('-arch='+arch).encode(),b'--std=c++17')
        status=nv.nvrtcCompileProgram(pr,len(opts),opts)
        n=S()
        check(nv.nvrtcGetProgramLogSize(pr,C.byref(n)))
        log=C.create_string_buffer(n.value)
        check(nv.nvrtcGetProgramLog(pr,log))
        if status: raise RuntimeError(log.value.decode(errors='replace'))
        check(nv.nvrtcGetCUBINSize(pr,C.byref(n)))
        image=C.create_string_buffer(n.value)
        check(nv.nvrtcGetCUBIN(pr,image))
        check(nv.nvrtcDestroyProgram(C.byref(pr)))
        self.mod=P()
        check(d.cuModuleLoadData(C.byref(self.mod),image))

    def bind(self,name,grid,block,*args):
        f=P()
        check(self.driver.cuModuleGetFunction(C.byref(f),self.mod,name.encode()))
        values=[P(a.data_ptr()) if isinstance(a,torch.Tensor) else I(a) for a in args]
        argv=(P*len(values))(*(C.addressof(a) for a in values))
        def launch(keep=(args,values)):
            check(self.driver.cuLaunchKernel(f,*grid,*block,0,P(torch.cuda.current_stream().cuda_stream),argv,None))
        return launch

