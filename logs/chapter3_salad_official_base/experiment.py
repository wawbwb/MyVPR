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
from model import SaladBase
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
def status(phase,**k):write(OUT/'status.json',dict(phase=phase,arm='salad_base',**k))
def seed():
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
def rng():return dict(cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all(),python=random.getstate(),numpy=np.random.get_state())
def restore(s):
    torch.set_rng_state(s['cpu'].cpu());torch.cuda.set_rng_state_all([x.cpu() for x in s['cuda']]);random.setstate(s['python']);np.random.set_state(s['numpy'])
def amp(dtype):return torch.amp.autocast('cuda',dtype=dtype) if dtype is not None else nullcontext()

def objective(z,labels,coordinates):
    # Exact MultiSimilarityMiner inequalities, after excluding GPS-close negatives.
    with torch.no_grad():
        s=MINER.distance(z,z)
        eye=torch.eye(len(z),device=z.device,dtype=torch.bool)
        pos=labels[:,None].eq(labels[None])&~eye
        neg=labels[:,None].ne(labels[None])&torch.as_tensor(gps_distance(coordinates)>=50.,device=z.device)
        ap,p=torch.where(pos&(s-MINER.epsilon<s.masked_fill(~neg,-torch.inf).amax(1,keepdim=True)))
        an,n=torch.where(neg&(s+MINER.epsilon>s.masked_fill(~pos,torch.inf).amin(1,keepdim=True)))
    return MS(z,labels,(ap,p,an,n)),dict(positive_pairs=len(ap),negative_pairs=len(an))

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

def schedule_data(data):
    p=OUT/'schedule.json'
    if p.exists():
        assert read(OUT/'dataset.json')['place_ids']==data.places_ids.tolist()
        return read(p)
    schedule=[];generator=np.random.default_rng(42);city_ids=np.asarray(data.places_ids)//100000
    for epoch in range(1,5):
        # Official loader shuffle_all=False: cities stay ordered; places shuffle in-city.
        indices=np.concatenate([generator.permutation(np.flatnonzero(city_ids==i)) for i in range(len(CITIES))])
        assert len(indices)==len(data) and len(set(indices.tolist()))==len(data)
        for start in range(0,len(indices),60):schedule.append(dict(epoch=epoch,places=indices[start:start+60].tolist()))
    write(p,schedule);write(OUT/'dataset.json',dict(place_ids=data.places_ids.tolist(),places=len(data),cities=CITIES,full_coverage_each_epoch=True,drop_last=False))
    return schedule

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

def equivalence(model,dtype):
    # Reference stores both microbatch graphs; same boundaries and dropout stream.
    model.train();images=torch.randn(8,3,224,224,device='cuda')
    labels=torch.tensor([0]*4+[1]*4,device='cuda');gps=np.array([[0.,0.]]*4+[[1.,1.]]*4)
    result={}
    for precision in (None,dtype):
        start=rng();model.zero_grad(set_to_none=True)
        with amp(precision):z=torch.cat([model(x) for x in images.split(4)])
        loss,_=objective(z,labels,gps);loss.backward()
        reference={n:p.grad.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}
        model.zero_grad(set_to_none=True);restore(start)
        cached,stats=gradcache(model,images,labels,gps,precision,4,check_replay=True)
        error=0.;scale=0.;maxabs=0.
        for n,p in model.named_parameters():
            if p.requires_grad:
                a=reference[n];b=p.grad.detach().cpu()
                error+=float((a-b).double().square().sum());scale+=float(a.double().square().sum());maxabs=max(maxabs,float((a-b).abs().max()))
        relative=math.sqrt(error/max(scale,1e-30))
        assert abs(cached-float(loss))<1e-5
        assert relative<(2e-4 if precision is None else .02),(precision,relative)
        result[str(precision)]=dict(loss_direct=float(loss),loss_cached=cached,relative_gradient_L2=relative,max_abs_gradient_error=maxabs,**stats)
        print('GRADCACHE EQUIVALENCE',precision,result[str(precision)],flush=True)
        del reference,z,loss
    model.zero_grad(set_to_none=True);torch.cuda.empty_cache()
    write(OUT/'gradcache_equivalence.json',result)

def smoke(model,data,schedule,dtype):
    opt=torch.optim.AdamW(model.trainable(),lr=6e-5,weight_decay=1e-4)
    scaler=torch.amp.GradScaler('cuda',enabled=dtype==torch.float16)
    loader=EpochBatches(data,schedule);trials=[]
    for micro in (60,40,20,12):
        health=[]
        try:
            torch.cuda.reset_peak_memory_stats()
            for step in range(3):
                images,labels,gps,epoch=loader[step];images=images.cuda();labels=labels.cuda()
                opt.zero_grad(set_to_none=True)
                loss,stats=gradcache(model,images,labels,gps.numpy(),dtype,micro,scaler,check_replay=True)
                scaler.unscale_(opt);health.append(dict(step=step+1,loss=loss,**stats,**gradient_health(model)))
                torch.nn.utils.clip_grad_norm_(model.trainable(),1.,error_if_nonfinite=True)
                scaler.step(opt);scaler.update()
                print('SMOKE',step+1,'micro',micro,'loss',loss,flush=True)
            trials.append(dict(micro_images=micro,passed=True,health=health,peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20))
            write(OUT/'smoke.json',dict(passed=True,trials=trials));return micro
        except torch.OutOfMemoryError:
            trials.append(dict(micro_images=micro,passed=False,error='CUDA OOM'))
            model.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache()
            if micro==12:raise

def train(model,data,schedule,dtype,micro):
    directory=OUT/'salad_base';directory.mkdir(exist_ok=True)
    opt=torch.optim.AdamW(model.trainable(),lr=6e-5,weight_decay=1e-4)
    scaler=torch.amp.GradScaler('cuda',enabled=dtype==torch.float16)
    path=directory/'training.pt';start=0;prior_elapsed=0.
    if path.exists():
        state=torch.load(path,map_location='cuda',weights_only=False)
        missing,unexpected=model.load_state_dict(state['weights'],strict=False)
        parameters=dict(model.named_parameters())
        assert not unexpected and all(n not in parameters or not parameters[n].requires_grad for n in missing)
        opt.load_state_dict(state['optimizer']);scaler.load_state_dict(state['scaler'])
        start=state['step'];prior_elapsed=state['training_seconds'];restore(state['rng']);del state
    log=directory/'train.jsonl'
    if log.exists():
        rows=log.read_text().splitlines();extra=[r for r in rows if json.loads(r)['step']>start]
        if extra:write(directory/f'uncheckpointed_{time.time_ns()}.json',extra)
        log.write_text(''.join(r+'\n' for r in rows if json.loads(r)['step']<=start))
    batches=EpochBatches(data,schedule)
    loader=DataLoader(torch.utils.data.Subset(batches,range(start,len(schedule))),batch_size=None,num_workers=8,pin_memory=True)
    model.train();tick=time.monotonic();torch.cuda.reset_peak_memory_stats()
    with log.open('a',buffering=1) as stream:
        for step,(images,labels,gps,epoch) in enumerate(loader,start+1):
            images=images.cuda(non_blocking=True);labels=labels.cuda()
            factor=step/200 if step<=200 else 1.-.8*(step-200)/(len(schedule)-200)
            for group in opt.param_groups:group['lr']=6e-5*factor
            opt.zero_grad(set_to_none=True)
            loss,stats=gradcache(model,images,labels,gps.numpy(),dtype,micro,scaler,check_replay=(step==1))
            scaler.unscale_(opt)
            grad=torch.nn.utils.clip_grad_norm_(model.trainable(),1.,error_if_nonfinite=True)
            scaler.step(opt);scaler.update()
            row=dict(step=step,epoch=int(epoch),places=len(labels)//4,images=len(labels),loss=loss,grad=float(grad),lr=opt.param_groups[0]['lr'],
                elapsed=prior_elapsed+time.monotonic()-tick,peak_MiB=torch.cuda.max_memory_allocated()/2**20,**stats)
            stream.write(json.dumps(row)+'\n')
            if step%10==0:print('TRAIN',row,flush=True);status('training',**row,total_steps=len(schedule))
            epoch_end=step==len(schedule) or schedule[step]['epoch']!=int(epoch)
            if step%50==0 or epoch_end:
                temp=path.with_suffix('.tmp')
                torch.save(dict(step=step,weights={n:v.detach().cpu() for n,v in model.state_dict().items() if n.startswith('salad.') or n.startswith('dino.norm.') or any(n.startswith(f'dino.blocks.{i}.') for i in range(8,12))},
                    optimizer=opt.state_dict(),scaler=scaler.state_dict(),rng=rng(),training_seconds=row['elapsed']),temp);temp.replace(path)
            if epoch_end:
                torch.save({n:v.detach().cpu() for n,v in model.state_dict().items() if n.startswith('salad.') or n.startswith('dino.norm.') or any(n.startswith(f'dino.blocks.{i}.') for i in range(8,12))},directory/f'epoch_{int(epoch)}.pt')
                print('EPOCH COMPLETE',epoch,'steps',step,flush=True)
    model.eval();torch.save({n:v.detach().cpu() for n,v in model.state_dict().items() if n.startswith('salad.') or n.startswith('dino.norm.') or any(n.startswith(f'dino.blocks.{i}.') for i in range(8,12))},directory/'final.pt')
    write(directory/'complete.json',dict(epochs=4,steps=len(schedule),trainable_parameters=sum(p.numel() for p in model.trainable()),
        dimension=8448,training_seconds=prior_elapsed+time.monotonic()-tick,peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20))

@torch.no_grad()
def evaluate(model):
    from src.dataloaders.valid.pittsburgh import PittsburghDataset
    from src.dataloaders.valid.mapillary_sls import MapillarySLSDataset
    directory=OUT/'salad_base';model.eval()
    transform=T.Compose([T.Resize((322,322),interpolation=T.InterpolationMode.BILINEAR),T.ToTensor(),T.Normalize((.485,.456,.406),(.229,.224,.225))])
    x=torch.randn(1,3,322,322,device='cuda')
    for _ in range(10):model(x)
    timings=[]
    for _ in range(50):
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record();model(x);b.record();torch.cuda.synchronize();timings.append(a.elapsed_time(b))
    write(directory/'latency.json',dict(ms_mean=float(np.mean(timings)),ms_median=float(np.median(timings)),batch=1,precision='fp32',resolution=322,repeats=50,shared_GPU=True))
    for ds,folder,expected in (('pitts-test','pitts30k-test',6816),('msls-val','msls-val',740)):
        target=directory/(ds+'_322.json')
        if target.exists():continue
        dataset=(MapillarySLSDataset if ds=='msls-val' else PittsburghDataset)(ROOT/'datasets'/folder,transform)
        assert dataset.num_queries==expected
        bank=np.empty((len(dataset),8448),np.float32)
        for i,(images,ids) in enumerate(DataLoader(dataset,batch_size=8,num_workers=4,pin_memory=True)):
            z=model(images.cuda(non_blocking=True));assert torch.isfinite(z).all()
            bank[ids.numpy()]=z.cpu().numpy()
            if i%100==0:status('evaluation',dataset=ds,images_done=i*8,images_total=len(dataset));print('EVAL',ds,i*8,len(dataset),flush=True)
        q=np.arange(dataset.num_references,len(dataset));gallery=np.arange(dataset.num_references)
        top,hits=retrieve(bank,q,gallery,dataset.ground_truth)
        np.savez_compressed(target.with_suffix('.npz'),query_ids=q,top20=top,hits=hits)
        write(target,dict(queries=len(q),counts=hits.sum(0).tolist(),recall=(hits.mean(0)*100).tolist(),dimension=8448,resolution=322))
        report();print('EVAL COMPLETE',ds,flush=True)

def inventory():
    # Shallow directory metadata only; no image traversal, hashes or dataset validation.
    found=[];unreadable=[]
    roots=[ROOT/'datasets',Path('/home/wt/datasets'),Path('/home/wt/data'),Path('/data'),Path('/mnt'),Path('/media')]
    for root in roots:
        if not root.is_dir():continue
        try:children=[p for p in root.iterdir() if p.is_dir()]
        except PermissionError:unreadable.append(str(root));continue
        for parent in [root]+children:
            found.append(str(parent))
            if parent!=root and parent.name not in ('gsv_cities','cache'):
                try:found.extend(str(p) for p in parent.iterdir() if p.is_dir())
                except PermissionError:unreadable.append(str(parent))
    write(OUT/'dataset_inventory.json',dict(scope='Existing data roots, max two levels, metadata only; path existence does not establish benchmark completeness',paths=sorted(set(found)),unreadable=unreadable))

def report():
    directory=OUT/'salad_base'
    lines=['# DINOv2-B/14 + SALAD, single-arm four-epoch reproduction attempt','',
        'Only salad_base. Original local Meta backbone; train final4 blocks+norm and unmodified repository SALAD. No A/B/C, pretrained SALAD weights, extra losses, hashes or downloads.',
        'User-specified protocol takes precedence: AdamW6e-5/wd1e-4, warmup200 then linear decay to1.2e-5, clip1, GPS50m MS(alpha1,beta50,base0)/miner epsilon.1. Official main.py currently uses wd9.5e-9, no active warmup, and no GPS mask. Therefore not an exact all-settings official-code reproduction.',
        'Official paper table1 reports MSLS-val92.2% and Pitts250k-test95.1%; Pitts30k-test is a different benchmark. User target Pitts30k-test~92% and MSLS91.5-92.2% is a comparison goal, not a guaranteed outcome.',
        'Sources: https://arxiv.org/html/2311.15937v2 ; https://github.com/serizba/salad/blob/main/main.py ; https://github.com/serizba/salad/blob/main/dataloaders/GSVCitiesDataloader.py ; https://github.com/serizba/salad/blob/main/utils/losses.py','']
    if (OUT/'contract.json').exists():
        c=read(OUT/'contract.json');lines+=[f"{c['places']} places; four full-coverage epochs; {c['steps']} updates. Full batch60placesx4=240; last batch of each epoch {c['last_batch_places']}places (official drop_last=False; no repeated/padded places). GradCache micro{c['micro_images']}images; precision {c['precision']}. Train224/eval322; no Pitts-val evaluation.",'']
    lines+=['| Dataset | R@1 | R@5 | R@10 |','|---|---:|---:|---:|']
    for ds in ('pitts-test','msls-val'):
        p=directory/(ds+'_322.json')
        if p.exists():
            r=read(p);lines.append('| '+ds+' | '+' | '.join(f"{n}/{r['queries']} ({v:.4f}%)" for n,v in zip(r['counts'][:3],r['recall'][:3]))+' |')
        else:lines.append(f'| {ds} | pending | pending | pending |')
    for name in ('complete.json','latency.json','gradcache_equivalence.json'):
        p=(OUT if name=='gradcache_equivalence.json' else directory)/name
        if p.exists():lines+=['',name,'```json',p.read_text(),'```']
    p=OUT/'dataset_inventory.json'
    if p.exists():lines+=['','## Existing dataset directories','',read(p)['scope'],'']+['- '+x for x in read(p)['paths']]
    lines+=['','GradCache caches stochastic descriptors and frozen L8 tokens in pass1, computes the complete-batch loss derivative once, restores per-microbatch CPU/CUDA RNG for tail+SALAD replay, accumulates chain-rule gradients, then clips and updates once. Frozen prefix is deterministic and reused read-only in pass2. Replay uses identical dropout masks. Mathematical equivalence is to direct backward with the same microbatch boundaries and random draws, subject to floating-point accumulation. No per-chunk retrieval losses. Formal weights are freshly initialized after discarded smoke updates. Final epoch4 only is evaluated; no test-driven checkpoint selection.']
    (OUT/'final_report.md').write_text('\n'.join(lines)+'\n')

def main():
    os.chdir(ROOT);OUT.mkdir(exist_ok=True)
    lock=open('/tmp/chapter3_GPU-cd291413-f70e-b165-c6c4-7ba4eb739b3a.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.mha.set_fastpath_enabled(False)
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    try:
        inventory();seed();status('offline_loading');model=SaladBase(OUT).cuda();data=make_data();schedule=schedule_data(data)
        if not (OUT/'contract.json').exists():
            status('gradcache_equivalence');equivalence(model,dtype)
            status('full_batch_smoke');micro=smoke(model,data,schedule,dtype)
            write(OUT/'contract.json',dict(arms=['salad_base'],seed=42,epochs=4,places=len(data),steps=len(schedule),batch_places=60,views=4,full_batch_images=240,
                last_batch_places=len(schedule[-1]['places']),micro_images=micro,precision=str(dtype),train_resolution=224,eval_resolution=322,
                augmentation='Resize BILINEAR + RandAugment3 BILINEAR + ToTensor + ImageNet Normalize',
                lr=6e-5,wd=1e-4,warmup=200,lr_final=1.2e-5,clip=1.,loss='MS alpha1 beta50 base0, Cosine miner epsilon.1, GPS50m negative mask',
                official_code_differences=['weight_decay','warmup','GPS filter','deterministic sampling stream','GradCache/mixed precision implementation'],
                trainable_blocks=[8,9,10,11],trainable_norm=True,shuffle='fixed city order; in-city permutation every epoch',drop_last=False,
                gradcache='cached L8 prefix + no-grad descriptors; full-batch derivative; RNG-restored differentiable replay',hashes=False,offline=True))
            del model;gc.collect();torch.cuda.empty_cache()
            seed();model=SaladBase(OUT).cuda() # Clean initialization and optimizer after tests.
        else:micro=read(OUT/'contract.json')['micro_images']
        report();status('training',total_steps=len(schedule))
        if not (OUT/'salad_base/complete.json').exists():train(model,data,schedule,dtype,micro)
        else:
            state=torch.load(OUT/'salad_base/final.pt',map_location='cuda',weights_only=True)
            missing,unexpected=model.load_state_dict(state,strict=False)
            assert not unexpected and all(not dict(model.named_parameters()).get(n,torch.tensor(0.)).requires_grad for n in missing)
        status('evaluation');evaluate(model);report();status('complete')
        write(OUT/'scope_completion.json',dict(completed=['salad_base'],epochs=4,steps=len(schedule),evaluated=['pitts-test','msls-val'],skipped=['pitts-val']))
    except Exception as e:
        import traceback
        write(OUT/'failure.json',dict(error=str(e),traceback=traceback.format_exc()));status('failed');raise

if __name__=='__main__':main()
