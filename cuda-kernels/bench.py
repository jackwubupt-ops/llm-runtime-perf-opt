"""Run from this directory with Python 3.11 and a CUDA 12.6 PyTorch wheel."""
import torch, json, time, subprocess, statistics, random, hashlib, sys, os
from pathlib import Path
from jit import Module
from torch.nn import functional as F
seed=int(sys.argv[1]) if len(sys.argv)>1 else 7104
torch.manual_seed(seed)
torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
random.seed(seed)
torch.backends.cuda.matmul.allow_tf32=False
torch.set_grad_enabled(False)
mod=Module()
side=torch.cuda.Stream()
torch.cuda.set_stream(side)
def smi():
    return subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,clocks.max.sm,clocks.max.memory,clocks.sm,clocks.mem,temperature.gpu,power.draw,power.limit','--format=csv,noheader,nounits'],text=True).strip()
p=mod.props
info=smi()
assert torch.cuda.get_device_capability()==(8,6), "Adapt FP32 lanes/SM for other GPUs"
peak=float(info.split(',')[2])*p['sm_count']*128*2/1e6
bw=p['memory_khz']*2*p['bus_bits']/8/1e6
print(info,peak,bw,flush=True)
out={'environment':dict(gpu=info,torch=torch.__version__,cuda=torch.version.cuda,python=sys.version,
     driver_properties=p,peak_fp32_tflops=peak,peak_gbs=bw,seed=seed,peak_dense_fp16_fp32_tflops=2*peak,
     source_hashes={f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in ('bench.py','kernels.cu','jit.py')}),
     'checks':[],'results':[],'samples':[]}
def save():
    Path(f'measurements_{seed}.tmp').write_text(json.dumps(out,indent=2))
    os.replace(f'measurements_{seed}.tmp',f'measurements_{seed}.json')
def rand(*dims):
    return torch.randn(*dims,device='cuda',dtype=torch.float32)
def cases(m,n,mm,pattern='normal'):
    x,b,w=rand(m,n),rand(n,n) if mm else rand(m,n),rand(n)
    if pattern=='constant':x.fill_(2.)
    if pattern=='range':x.mul_(25.)
    args=(x,b,w)
    if mm==2:
        assert m==n and n%512==0
        a,h=x.half(),b.half()
        def ref():return torch.mm(a,h.T,out_dtype=torch.float32)
        for name in ('tc4','tc4s','tc4p'):
            yield 'fc_tensor',name,(a,h,w),ref,0
        return
    if mm:
        yield 'fc','mm0',args,lambda:x@b,0
        yield 'fc','mm16',args,lambda:x@b,0
        if m%128==0 and n%128==0:yield 'fc','mm128',args,lambda:x@b,0
        return
    specs=[
     ('sum_row',lambda:x.sum(1),m*n+m),
     ('max_row',lambda:x.amax(1),m*n+m),
     ('gemv',lambda:x@w,m*n+n+m),
     ('rms',lambda:F.rms_norm(x,(n,),w,1e-5),2*m*n+n),
     ('layer',lambda:F.layer_norm(x,(n,),w,b[0],1e-5),2*m*n+2*n),
     ('softmax',lambda:x.softmax(-1),2*m*n),
     ('gelu',lambda:F.gelu(x),2*m*n),
     ('silu',lambda:F.silu(x),2*m*n),
     ('add_rms',lambda:F.rms_norm(x+b,(n,),w,1e-5),3*m*n+n),
     ('bias_gelu',lambda:F.gelu(x+w),2*m*n+n),
     ('silu_mul',lambda:F.silu(x)*b,3*m*n),
     ('copy_fp32',lambda:x.clone(),2*m*n)]
    for op,ref,count in specs:
        if op=='rms':yield op,'rms_serial',args,ref,count
        yield op,op,args,ref,count
        if n==4096 and op in ('rms','add_rms','softmax','layer'):yield op,op+'4',args,ref,count
def bind(name,args,y):
    x,b,w=args
    m,n=x.shape
    if name.startswith('tc'):
        return mod.bind(name,(n//128,m//128,1),(128,1,1),x,b,y,n)
    grid,block=(m,1,1),(256,1,1)
    if name.startswith('mm'):
        s=128 if name=='mm128' else 16
        grid,block=((n+s-1)//s,(m+s-1)//s,1),(16,16,1)
    if name in ('gelu','silu','bias_gelu','silu_mul','copy_fp32','rms_serial'):
        grid=(((m if name=='rms_serial' else m*n)+255)//256,1,1)
    return mod.bind(name,grid,block,x,b,w,y,m,n)
def validated(op,name,args,ref,pattern):
    expected=ref()
    y=torch.full_like(expected,float('nan'))
    fn=bind(name,args,y)
    fn()
    tol=0.002 if op in ('sum_row','fc','gemv') else 0.00005
    if pattern=='range':tol*=25
    if op=='fc_tensor':
        tol=0.006
        # Independent FP64 dot products on an evenly spaced 16x16 tile of output.
        x,w,_=args
        step=x.shape[0]//16
        dots=x[::step].double()@w[::step].double().T
        torch.testing.assert_close(y[::step,::step].double(),dots,rtol=1e-4,atol=.002)
    err=(expected-y).abs().max().item()
    torch.testing.assert_close(y,expected,atol=tol,rtol=1e-4)
    out['checks'].append(dict(op=op,name=name,shape=list(args[0].shape),pattern=pattern,max_abs=err,atol=tol,rtol=1e-4))
    return fn
for m,n,mm,pattern in [(7,13,0,'normal'),(41,1031,0,'normal'),(17,4096,0,'constant'),(73,4096,0,'range'),(67,131,1,'normal'),(256,256,1,'normal')]:
    for op,name,args,ref,_ in cases(m,n,mm,pattern):validated(op,name,args,ref,pattern)
print('checks',len(out['checks']),flush=True)
save()

def measure(m,n,mm,only=None):
    data={}
    for op,name,args,ref,count in cases(m,n,mm):
        if only and op not in only:continue
        fn=validated(op,name,args,ref,'normal')
        if op not in data:data[op]=[count,{'torch':ref}]
        data[op][1][name]=fn
    for op,(count,funcs) in data.items():
        graphs={}
        times={key:[] for key in funcs}
        loops=(2 if mm==2 else 3) if mm else 8
        for key,fn in funcs.items():
            for _ in range(4):fn()
            side.synchronize()
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,stream=side):
                for _ in range(loops):fn()
            graphs[key]=g
            g.replay()
        side.synchronize()
        # Interleave variants; synchronize only after recording each event pair.
        for rep in range(17):
            keys=list(graphs)
            random.shuffle(keys)
            for key in keys:
                a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                a.record()
                graphs[key].replay()
                b.record()
                b.synchronize()
                if rep>=2:times[key].append(a.elapsed_time(b)*1000/loops)
        base=statistics.median(times['torch'])
        for key,samples in times.items():
            us=statistics.median(samples)
            value=2*m*n*n/us/1e6 if mm else 4*count/us/1e3
            pct=value/(peak*mm if mm else bw)*100
            out['results'].append(dict(op=op,variant=key,m=m,n=n,loops=loops,us=samples,
              median_us=us,speedup=base/us,unit='TFLOP/s' if mm else 'GB/s',value=value,pct=pct))
            print(m,n,op,key,round(us,3),round(base/us,3),round(value,3),round(pct,2),flush=True)
        save()
    out['samples'].append(smi())
    save()

# Warm-up to exit idle power state.
z=rand(2048,2048)
for _ in range(100):torch.mm(z,z)
side.synchronize()
measure(4096,4096,False)
measure(8192,1024,False)
measure(1024,1024,True)
measure(2048,2048,True)
for size in [2048,3072,4096,4608]:
    measure(size,size,2)
print('PASS',len(out['checks']),len(out['results']))

