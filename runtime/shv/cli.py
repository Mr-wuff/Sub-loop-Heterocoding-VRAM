"""Local diagnostics and isolated two-update smoke, not a steady-state benchmark."""
from __future__ import annotations
import argparse,hashlib,math,importlib.metadata as md,json,os,platform,subprocess,sys,tempfile,time,traceback,zipfile
from dataclasses import asdict
from pathlib import Path

def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def doctor():
    import torch
    from . import __version__
    versions={}
    for k in ('torch','transformers','bitsandbytes','triton'):
        try:versions[k]=md.version(k)
        except md.PackageNotFoundError:versions[k]=None
    r={'version':__version__,'platform':platform.system(),'python':platform.python_version(),'versions':versions,'cuda':torch.version.cuda,'cuda_available':torch.cuda.is_available(),'tested_historical_torch':'2.14.1+cu130','gpu_qualified_by_doctor':False}
    if r['cuda_available']:
        r.update(gpu=torch.cuda.get_device_name(0),capability=list(torch.cuda.get_device_capability(0)),allocator=torch.cuda.get_allocator_backend(),total_memory_bytes=torch.cuda.get_device_properties(0).total_memory)
        try:r['nvidia_smi']=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version','--format=csv,noheader'],text=True,timeout=10).strip()
        except Exception:r['nvidia_smi']=None
    return r

def model_hash(model):
    import torch
    h=hashlib.sha256()
    for n,p in model.named_parameters():
        h.update(n.encode());h.update(hashlib.sha256(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).digest())
    return h.hexdigest()

HISTORICAL_MODEL='725b2240b83eb088dbb6a2ef8bb48d9516b09d49a0951c8a7e3b0c3c80755590'

def worker(mode,out,private):
    import torch
    from transformers import GPT2LMHeadModel
    from .runtime import GPT2Trainer,prepare_gpt2,make_optimizer,_hook_inventory,_describe_hooks
    torch.manual_seed(20261110);torch.set_num_threads(2);torch.cuda.set_device(0)
    torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False
    m=GPT2LMHeadModel.from_pretrained('gpt2',attn_implementation='sdpa').to('cuda')
    identity=model_hash(m)
    if identity!=HISTORICAL_MODEL:raise RuntimeError('MODEL_IDENTITY_HOLD: checkpoint differs from historical initial hash')
    print("Pre-prepare hooks:", _describe_hooks(_hook_inventory(m)), flush=True)
    prepare_gpt2(m)
    print("Prepared hooks:", _describe_hooks(_hook_inventory(m)), flush=True)
    o=make_optimizer(m);trainer=GPT2Trainer(m,o,mode=mode,microbatch=8)
    before={n:p.detach().cpu().clone() for n,p in m.named_parameters()}
    gen=torch.Generator(device='cpu').manual_seed(8101);rows=[]
    for i in range(2):
        ids=torch.randint(0,50257,(32,512),generator=gen).to('cuda');labels=ids.clone();labels[:2,4:9]=-100
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();t=time.perf_counter()
        def audit(model):torch.save({n:p.grad.detach().cpu().clone() for n,p in model.named_parameters()},private/(mode+'_grad.pt'))
        result=trainer._step(ids,labels,audit=audit) if i==0 else trainer.step(ids,labels)
        torch.cuda.synchronize();row=asdict(result);row.update(step=i,step_ms=(time.perf_counter()-t)*1000,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_active_bytes=torch.cuda.memory_stats()['active_bytes.all.peak'],peak_reserved_bytes=torch.cuda.max_memory_reserved());rows.append(row)
        print(mode,'step',i+1,row,flush=True)
        if result.microbatches!=4 or result.resident_reuses!=(3 if mode=='SINK' else 0):raise RuntimeError('unexpected sink contract')
    torch.save({n:p.detach().cpu()-before[n] for n,p in m.named_parameters()},private/(mode+'_delta.pt'))
    dump(out,{'status':'WORKER_OK','mode':mode,'initial_hash':identity,'rows':rows})

def assess_smoke(rows,grads,deltas):
    if set(rows)!= {'TILED','RETURN','SINK'}:return 'INCOMPLETE_HOLD'
    for mode in ('TILED','RETURN','SINK'):
        w=rows[mode]
        if w.get('status')!='WORKER_OK' or w.get('initial_hash')!=HISTORICAL_MODEL or len(w.get('rows',[]))!=2:return 'IDENTITY_HOLD'
        for step,r in enumerate(w['rows']):
            if not math.isfinite(r['loss']):return 'LOSS_HOLD'
            if r.get('microbatches')!=4 or r.get('resident_reuses')!=(3 if mode=='SINK' else 0):return 'SINK_CONTRACT_HOLD'
            if r.get('supervised_tokens')!=32*511-10:return 'TOKEN_COUNT_HOLD'
            if abs(r['loss']-rows['TILED']['rows'][step]['loss'])/max(abs(rows['TILED']['rows'][step]['loss']),1e-6)>.01:return 'LOSS_HOLD'
    for m in ('RETURN','SINK'):
        g,d=grads[m],deltas[m]
        if not all(math.isfinite(q[k]) for q in (g,d) for k in ('global_rel_l2','worst_tensor_rel_l2')):return 'NUMERIC_HOLD'
        if g['tensor_count']!=148 or d['tensor_count']!=148 or g['global_rel_l2']>1e-5 or g['worst_tensor_rel_l2']>1e-4 or d['global_rel_l2']>.005 or d['worst_tensor_rel_l2']>.02:return 'NUMERIC_HOLD'
    return 'R81_PACKAGE_GPU_SMOKE_PASS'

def archive(run):
    manifest={p.relative_to(run).as_posix():sha(p) for p in sorted(run.rglob('*')) if p.is_file() and p.name!='MANIFEST.json'}
    dump(run/'MANIFEST.json',{'files':manifest});z=run.with_suffix('.zip')
    with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as f:
        for p in sorted(run.rglob('*')):
            if p.is_file():f.write(p,p.relative_to(run).as_posix())
    with zipfile.ZipFile(z) as f:
        assert f.testzip() is None and all(hashlib.sha256(f.read(k)).hexdigest()==v for k,v in manifest.items())
    z.with_suffix('.zip.sha256').write_text(sha(z)+'  '+z.name+'\n');return z

def smoke(out):
    import torch
    from .selftest import run,errors
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True);root=out/('R81_smoke_'+time.strftime('%Y%m%dT%H%M%S')+'_'+str(os.getpid()));root.mkdir()
    result={'status':'ERROR_HOLD','scope':'installed package, synthetic two-update GPU smoke; no formal performance qualification','formal_performance_qualified':False,'external_comparison_qualified':False,'errors':[]}
    try:
        result['environment']=doctor();result['cpu_selftest']=run();env=result['environment']
        if not torch.cuda.is_available():result['status']='NO_CUDA_HOLD';return result
        if env['platform']!='Linux' or env['allocator']!='native':result['status']='ENVIRONMENT_HOLD';return result
        if env['versions']['transformers']!='5.22.1' or env['versions']['bitsandbytes']!='0.50.2':result['status']='DEPENDENCY_HOLD';return result
        with tempfile.TemporaryDirectory(prefix='shv_private_smoke_') as td:
            private=Path(td);rows={};g={};d={}
            for mode in ('TILED','RETURN','SINK'):
                path=root/(mode+'.json');print('Starting',mode,flush=True)
                with (root/(mode+'.log')).open('w') as f:
                    rc=subprocess.run([sys.executable,'-u','-m','shv.cli','_worker','--mode',mode,'--out',str(path),'--private',td],stdout=f,stderr=subprocess.STDOUT,timeout=1800,env={**os.environ,'NVIDIA_TF32_OVERRIDE':'0'}).returncode
                if rc or not path.exists():result['status']='WORKER_HOLD';result['failed_mode']=mode;return result
                rows[mode]=json.loads(path.read_text());result['workers']=rows
            for m in ('RETURN','SINK'):
                for kind,dest in [('grad',g),('delta',d)]:
                    a=torch.load(private/('TILED_'+kind+'.pt'),weights_only=True,map_location='cpu');b=torch.load(private/(m+'_'+kind+'.pt'),weights_only=True,map_location='cpu');dest[m]=errors(a,b);del a,b
            result.update(gradient_errors=g,cumulative_delta_errors=d,status=assess_smoke(rows,g,d))
    except Exception as e:result['errors'].append({'type':type(e).__name__,'message':str(e),'traceback':traceback.format_exc()[-4000:]})
    finally:
        dump(root/'summary.json',result);z=archive(root);print(result['status'],z,flush=True)
    return result

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='cmd',required=True);sub.add_parser('doctor');sub.add_parser('self-test');s=sub.add_parser('smoke');s.add_argument('--out',required=True);w=sub.add_parser('_worker');w.add_argument('--mode',choices=['TILED','RETURN','SINK'],required=True);w.add_argument('--out',required=True);w.add_argument('--private',required=True);a=p.parse_args()
    if a.cmd=='doctor':print(json.dumps(doctor(),indent=2));return 0
    if a.cmd=='self-test':
        from .selftest import run
        print(json.dumps(run(),indent=2));return 0
    if a.cmd=='smoke':return 0 if smoke(a.out)['status']=='R81_PACKAGE_GPU_SMOKE_PASS' else 2
    worker(a.mode,Path(a.out),Path(a.private));return 0
if __name__=='__main__':raise SystemExit(main())
