"""One arm, four complete GSV epochs, exact replay GradCache, final two-set eval."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='GPU-cd291413-f70e-b165-c6c4-7ba4eb739b3a'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import sys,json,time,random,math,fcntl,gc
from pathlib import Path
from contextlib import nullcontext
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(OUT))
import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader
from torchvision import transforms as T
from model import AlignedBase as SaladBase
from src.dataloaders.train.gsv_cities import GSVCitiesDataset
from scripts.train_light_abc_vpr import gps_distance,retrieve
from pytorch_metric_learning import losses,miners,distances

CITIES=['Bangkok','BuenosAires','LosAngeles','MexicoCity','OSL','Rome','Barcelona','Chicago','Madrid','Miami','Phoenix','TRT','Boston','Lisbon','Medellin','Minneapolis','PRG','WashingtonDC','Brussels','London','Melbourne','Osaka','PRS']
MS=losses.MultiSimilarityLoss(alpha=1.,beta=50.,base=0.,distance=distances.DotProductSimilarity())
MINER=miners.MultiSimilarityMiner(epsilon=.1,distance=distances.CosineSimilarity())

def write(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix(p.suffix+'.tmp');temp.write_text(json.dumps(value,indent=2));temp.replace(p)
def read(p):return json.loads(Path(p).read_text())
def status(phase,**k):write(OUT/'status.json',dict(phase=phase,arm='base_aligned',**k))
def seed():
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
def rng():return dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all(),python=random.getstate(),numpy=np.random.get_state())
def restore(s):
    torch.set_rng_state(s['cpu'].cpu());torch.cuda.set_rng_state_all([x.cpu() for x in s['cuda']]);random.setstate(s['python']);np.random.set_state(s['numpy'])
def amp(dtype):return torch.amp.autocast('cuda',dtype=dtype) if dtype is not None else nullcontext()

def objective(z,labels,coordinates=None):
    pairs=MINER(z,labels)
    return MS(z,labels,pairs),dict(positive_pairs=len(pairs[0]),negative_pairs=len(pairs[2]))

class EpochBatches(Dataset):
    """Stored full-coverage place schedule; deterministic view/augmentation replay."""
    def __init__(self,data,schedule):self.data,self.schedule=data,schedule
    def __len__(self):return len(self.schedule)
    def __getitem__(self,i):
        batch=self.schedule[i];values=[]
        for place in batch['places']:
            state=random.getstate(),np.random.get_state(),torch.get_rng_state()
            try:
                value=int(np.random.SeedSequence([42,batch['epoch'],int(self.data.places_ids[place])]).generate_state(1)[0])
                random.seed(value);np.random.seed(value);torch.manual_seed(value)
                values.append(self.data[place])
            finally:
                random.setstate(state[0]);np.random.set_state(state[1]);torch.set_rng_state(state[2])
        return torch.cat([v[0] for v in values]),torch.cat([v[1] for v in values]),torch.cat([v[2]['coordinates'] for v in values]),batch['epoch']

def make_data():
    transform=T.Compose([T.Resize((224,224),interpolation=T.InterpolationMode.BILINEAR),T.RandAugment(num_ops=3,interpolation=T.InterpolationMode.BILINEAR),T.ToTensor(),T.Normalize((.485,.456,.406),(.229,.224,.225))])
    return GSVCitiesDataset(dataset_path=ROOT/'datasets/gsv_cities',cities=CITIES,img_per_place=4,random_sample_from_each_place=True,transform=transform,return_metadata=True)

def gradcache(model,images,labels,gps,dtype,micro,scaler=None,check_replay=False):
    """dL/dZ once over full batch, then exact stochastic replay of each chunk."""
    tokens=[];states=[];zs=[];grid=tuple(v//14 for v in images.shape[-2:])
    with torch.no_grad():
        for chunk in images.split(micro):
            with amp(dtype):
                token=model.prefix(chunk)
                states.append(rng());zs.append(model.tail(token,grid));tokens.append(token)
    after=rng()
    leaf=torch.cat(zs).detach().requires_grad_(True)
    loss,stats=objective(leaf,labels,gps)
    assert torch.isfinite(loss)
    derivative,=torch.autograd.grad(loss,leaf)
    replay_error=0.;offset=0
    try:
        for token,state,z0 in zip(tokens,states,zs):
            restore(state)
            with amp(dtype):z=model.tail(token,grid)
            if check_replay:replay_error=max(replay_error,float((z.detach()-z0).abs().max()))
            surrogate=(z*derivative[offset:offset+len(z)]).sum()
            if scaler is None:surrogate.backward()
            else:scaler.scale(surrogate).backward()
            offset+=len(z)
    finally:restore(after)
    if check_replay:assert replay_error<1e-5,replay_error
    return float(loss.detach()),dict(**stats,replay_max_abs=replay_error if check_replay else None)

def gradient_health(model):
    trainable=0;frozen=0;maxima={}
    for name,p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(),name
            trainable+=p.numel()
            group='norm' if name.startswith('dino.norm') else '.'.join(name.split('.')[:3]) if name.startswith('dino.blocks') else 'salad'
            maxima[group]=max(maxima.get(group,0.),float(p.grad.abs().max()))
        else:assert p.grad is None,name;frozen+=p.numel()
    assert all(v>0 for v in maxima.values()),maxima
    assert all(not m.training for m in model.dino.blocks[:8])
    return dict(trainable=trainable,frozen=frozen,gradient_max_by_group=maxima)


BASE=ROOT/'logs/chapter3_salad_official_base'
PREVIOUS=ROOT/'logs/chapter3_salad_official_spclf_f128_v1'
SETS=('pitts-test','msls-val','nordland-salad')
def schedule_data(data):
    schedule=read(BASE/'schedule.json');metadata=read(BASE/'dataset.json')
    assert len(data)==62514 and data.places_ids.tolist()==metadata['place_ids'] and len(schedule)==4168
    for epoch in range(1,5):
        ids=[i for b in schedule if b['epoch']==epoch for i in b['places']]
        assert len(ids)==62514 and sorted(ids)==list(range(62514))
    write(OUT/'schedule.json',schedule);write(OUT/'dataset.json',metadata);return schedule

def gradient_norm(model):
    values=[p.grad.detach().float().square().sum() for p in model.trainable() if p.grad is not None]
    value=torch.stack(values).sum().sqrt();assert torch.isfinite(value)
    return float(value)

def equivalence(model,dtype):
    model.train();images=torch.randn(8,3,224,224,device='cuda')
    labels=torch.tensor([0]*4+[1]*4,device='cuda');gps=np.zeros((8,2))
    results={}
    for precision in (None,dtype):
        masks=[]
        def hook(module,args,result):masks.append(result.detach().eq(0).cpu())
        assert model.salad.cluster_features[1] is model.salad.score[1]
        handle=model.salad.cluster_features[1].register_forward_hook(hook)
        try:
            start=rng();model.zero_grad(set_to_none=True)
            with amp(precision):z=torch.cat([model(x) for x in images.split(5)])
            loss,_=objective(z,labels);loss.backward();expected=float(loss.detach())
            reference={n:p.grad.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}
            direct_masks=list(masks);masks.clear();model.zero_grad(set_to_none=True);restore(start)
            cached,stats=gradcache(model,images,labels,gps,precision,5,check_replay=True)
            assert len(masks)==2*len(direct_masks)==8
            for i,mask in enumerate(direct_masks):
                assert torch.equal(mask,masks[i]) and torch.equal(masks[i],masks[i+len(direct_masks)])
            error=0.;scale=0.;maximum=0.
            for n,p in model.named_parameters():
                if p.requires_grad:
                    a=reference[n];b=p.grad.detach().cpu();error+=float((a-b).double().square().sum());scale+=float(a.double().square().sum());maximum=max(maximum,float((a-b).abs().max()))
            relative=math.sqrt(error/max(scale,1e-30));assert abs(expected-cached)<1e-5
            assert relative<(2e-4 if precision is None else .02),(precision,relative)
            results[str(precision)]=dict(direct_loss=expected,cached_loss=cached,relative_gradient_L2=relative,max_abs_gradient_error=maximum,
                pass1_pass2_dropout_masks_exactly_equal=True,direct_dropout_masks_equal=True,unequal_microchunks=[5,3],**stats)
            print('EQUIVALENCE',precision,results[str(precision)],flush=True)
            del reference,z,loss,direct_masks
        finally:handle.remove()
    model.zero_grad(set_to_none=True);torch.cuda.empty_cache();write(OUT/'gradcache_equivalence.json',results)

def smoke(model,data,schedule,dtype):
    model.train();full=EpochBatches(data,schedule);opt=torch.optim.AdamW(model.trainable(),lr=6e-5,weight_decay=9.5e-9)
    scheduler=torch.optim.lr_scheduler.LinearLR(opt,start_factor=1.,end_factor=.2,total_iters=4000)
    scaler=torch.amp.GradScaler('cuda',enabled=False);rows=[];torch.cuda.reset_peak_memory_stats()
    for i in range(3):
        images,labels,gps,epoch=full[i];images=images.cuda();labels=labels.cuda();opt.zero_grad(set_to_none=True)
        loss,stats=gradcache(model,images,labels,gps.numpy(),dtype,60,scaler,check_replay=True)
        scaler.unscale_(opt);health=gradient_health(model);norm=gradient_norm(model);used=opt.param_groups[0]['lr']
        scaler.step(opt);scaler.update();scheduler.step()
        row=dict(step=i+1,loss=loss,gradient_norm_unclipped=norm,lr_used=used,lr_next=opt.param_groups[0]['lr'],**stats,**health)
        rows.append(row);print('SMOKE',row,flush=True)
    write(OUT/'smoke.json',dict(passed=True,micro_images=60,precision='BF16',rows=rows,peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20))
    del opt,scheduler,images;model.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache()

def state_weights(model):
    return {n:v.detach().cpu() for n,v in model.state_dict().items() if n.startswith(('salad.','dino.norm.')) or any(n.startswith(f'dino.blocks.{i}.') for i in range(8,12))}

def train(model,data,schedule,dtype):
    directory=OUT/'base_aligned';directory.mkdir(exist_ok=True)
    opt=torch.optim.AdamW(model.trainable(),lr=6e-5,weight_decay=9.5e-9)
    scheduler=torch.optim.lr_scheduler.LinearLR(opt,start_factor=1.,end_factor=.2,total_iters=4000)
    scaler=torch.amp.GradScaler('cuda',enabled=False);path=directory/'training.pt';start=0;prior=0.
    if path.exists():
        saved=torch.load(path,map_location='cuda',weights_only=False)
        missing,unexpected=model.load_state_dict(saved['weights'],strict=False);params=dict(model.named_parameters())
        assert not unexpected and all(n not in params or not params[n].requires_grad for n in missing)
        opt.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler']);scaler.load_state_dict(saved['scaler'])
        start=saved['step'];prior=saved['training_seconds'];restore(saved['rng']);del saved
    log=directory/'train.jsonl'
    if log.exists():
        rows=log.read_text().splitlines();extra=[r for r in rows if json.loads(r)['step']>start]
        if extra:write(directory/f'uncheckpointed_{time.time_ns()}.json',extra)
        log.write_text(''.join(r+'\n' for r in rows if json.loads(r)['step']<=start))
    full=EpochBatches(data,schedule)
    loader=DataLoader(torch.utils.data.Subset(full,range(start,len(schedule))),batch_size=None,num_workers=10,pin_memory=True)
    saved_rng=rng();iterator=iter(loader)
    if start:restore(saved_rng)
    model.train();tick=time.monotonic();torch.cuda.reset_peak_memory_stats()
    with log.open('a',buffering=1) as stream:
        for step,(images,labels,gps,epoch) in enumerate(iterator,start+1):
            images=images.cuda(non_blocking=True);labels=labels.cuda();opt.zero_grad(set_to_none=True)
            lr_used=opt.param_groups[0]['lr'];expected=6e-5*(1.-.8*min(step-1,4000)/4000)
            assert abs(lr_used-expected)<1e-12,(step,lr_used,expected)
            loss,stats=gradcache(model,images,labels,gps.numpy(),dtype,60,scaler,check_replay=step in (1,200,4000,4168))
            scaler.unscale_(opt);norm=gradient_norm(model)
            # Deliberately no clipping: norm is observed, never applied as a scale.
            scaler.step(opt);scaler.update();scheduler.step()
            row=dict(step=step,epoch=int(epoch),images=len(labels),places=len(labels)//4,loss=loss,
                gradient_norm_unclipped=norm,lr=lr_used,lr_next=opt.param_groups[0]['lr'],
                elapsed=prior+time.monotonic()-tick,peak_MiB=torch.cuda.max_memory_allocated()/2**20,**stats)
            stream.write(json.dumps(row)+'\n')
            if step%10==0:print('TRAIN',row,flush=True);status('training',**row,total_steps=len(schedule))
            end=step==len(schedule) or schedule[step]['epoch']!=int(epoch)
            if step%50==0 or end:
                temporary=path.with_suffix('.tmp')
                torch.save(dict(step=step,weights=state_weights(model),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),rng=rng(),training_seconds=row['elapsed']),temporary)
                temporary.replace(path)
            if end:print('EPOCH COMPLETE',int(epoch),step,flush=True)
    model.eval();torch.save(state_weights(model),directory/'final.pt')
    write(directory/'complete.json',dict(epochs=4,steps=len(schedule),trainable_parameters=sum(p.numel() for p in model.trainable()),dimension=8448,
        training_seconds=prior+time.monotonic()-tick,peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20))

@torch.inference_mode()
def retrieve(bank,q,gallery,truth):
    db=torch.from_numpy(bank[gallery]).cuda();tops=[]
    for begin in range(0,len(q),32):
        query=torch.from_numpy(bank[q[begin:begin+32]]).cuda();scores=query.new_full((len(query),20),-torch.inf);indices=torch.zeros_like(scores,dtype=torch.long)
        for offset in range(0,len(gallery),512):
            sim=query@db[offset:offset+512].T;v,i=sim.topk(min(20,sim.shape[1]));scores,choose=torch.cat((scores,v),1).topk(20)
            indices=torch.cat((indices,i+offset),1).gather(1,choose)
        tops.append(indices.cpu().numpy())
    top=np.concatenate(tops);hits=np.asarray([[np.isin(row[:k],pos).any() for k in (1,5,10,20)] for row,pos in zip(top,truth)])
    return top,hits

@torch.inference_mode()
def evaluate(model):
    from benchmarks import build
    directory=OUT/'base_aligned';model.eval()
    if not (directory/'latency.json').exists():
        x=torch.randn(1,3,322,322,device='cuda')
        for _ in range(10):model(x)
        times=[]
        for _ in range(50):
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record();model(x);b.record();torch.cuda.synchronize();times.append(a.elapsed_time(b))
        write(directory/'latency.json',dict(ms_mean=float(np.mean(times)),ms_median=float(np.median(times)),batch=1,precision='fp32',resolution=322,repeats=50,shared_GPU=True))
    for name in SETS:
        target=directory/(name+'_322.json')
        if target.exists():continue
        dataset=build(name);nr=dataset.num_references;bank=np.empty((len(dataset),8448),np.float32)
        for batch,(images,ids) in enumerate(DataLoader(dataset,batch_size=8,num_workers=4,pin_memory=True)):
            z=model(images.cuda(non_blocking=True));assert torch.isfinite(z).all() and z.dtype==torch.float32
            bank[ids.numpy()]=z.cpu().numpy()
            if batch%100==0:
                status('evaluation',dataset=name,images_done=batch*8,images_total=len(dataset));print('EVAL',name,batch*8,len(dataset),flush=True)
        top,hits=retrieve(bank,np.arange(nr,len(dataset)),np.arange(nr),dataset.ground_truth)
        query_ids=dataset.query_ids if name=='nordland-salad' else np.arange(nr,len(dataset))
        np.savez_compressed(target.with_suffix('.npz'),query_ids=query_ids,top20=top,hits=hits)
        write(target,dict(queries=len(hits),counts=hits.sum(0).tolist(),recall=(hits.mean(0)*100).tolist(),dimension=8448,resolution=322,protocol=dataset.protocol))
        del bank;report();print('RESULT',name,hits.sum(0).tolist(),flush=True)

def report():
    from report_final import build_report
    build_report(OUT)

def main():
    os.chdir(ROOT);OUT.mkdir(exist_ok=True)
    lock=open('/tmp/chapter3_GPU-cd291413-f70e-b165-c6c4-7ba4eb739b3a.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.mha.set_fastpath_enabled(False);dtype=torch.bfloat16
    try:
        import shutil
        for name in SETS:
            for ext in ('json','npz'):
                dst=OUT/'salad_base'/(name+'_322.'+ext);dst.parent.mkdir(exist_ok=True)
                shutil.copy2(PREVIOUS/'salad_base'/(name+'_322.'+ext),dst)
        for name in ('complete.json','latency.json'):shutil.copy2(BASE/'salad_base'/name,OUT/'salad_base'/name)
        report();seed();status('offline_loading');model=SaladBase(OUT).cuda();data=make_data();schedule=schedule_data(data)
        if not (OUT/'contract.json').exists():
            status('gradcache_and_dropout_checks');equivalence(model,dtype)
            status('fixed_micro60_smoke');smoke(model,data,schedule,dtype)
            write(OUT/'contract.json',dict(arms=['base_aligned'],seed=42,epochs=4,places=62514,steps=4168,batch_places=60,views=4,micro_images=60,precision='BF16',drop_last=False,
                train_resolution=224,eval_resolution=322,lr=6e-5,wd=9.5e-9,warmup=0,clip=None,lr_schedule='torch LinearLR(start_factor1,end_factor.2,total_iters4000), optimizer.step then scheduler.step',
                loss='Official MS alpha1 beta50 base0 + cosine miner epsilon.1; no GPS mask',augmentation='Resize224 bilinear -> RandAugment(num_ops3,magnitude9,num_magnitude_bins31,bilinear,fillNone) -> ToTensor -> ImageNetNormalize',
                aggregator='Downloaded original upstream SALAD implementation; same exact seeded parameters as legacy at initialization',
                rng='Full CPU/CUDA/Python/NumPy snapshot per micro; restore before pass2; restore global post-pass1 RNG afterward; dropout masks checked exactly',
                remaining_differences_from_official=['BF16 two-pass micro60 GradCache instead of direct FP16 full-batch training','Retain legacy deterministic place/view/augmentation sampling for matched control; official dataframe/worker RNG stream is not bitwise reproduced','Seed42 and final-only checkpoint evaluation imposed by user; official main.py does not fix seed and monitors intermediate validation'],
                no_hashes=True,no_extra_runs=True,evaluation_sets=SETS,history_read_only=[str(BASE),str(ROOT/'logs/chapter3_salad_official_bc_v1'),str(PREVIOUS)]))
            del model;gc.collect();torch.cuda.empty_cache();seed();model=SaladBase(OUT).cuda()
        if not (OUT/'base_aligned/complete.json').exists():status('training',total_steps=4168);train(model,data,schedule,dtype)
        else:
            state=torch.load(OUT/'base_aligned/final.pt',map_location='cpu',weights_only=True)
            missing,unexpected=model.load_state_dict(state,strict=False);params=dict(model.named_parameters())
            assert not unexpected and all(n not in params or not params[n].requires_grad for n in missing)
        status('evaluation');evaluate(model);report();status('complete')
        write(OUT/'scope_completion.json',dict(trained=['base_aligned'],epochs=4,steps=4168,evaluation_sets=SETS,historical_weights_unchanged=True,no_extra_runs=True))
    except Exception as e:
        import traceback
        write(OUT/'failure.json',dict(error=str(e),traceback=traceback.format_exc()));status('failed');raise

if __name__=='__main__':main()
