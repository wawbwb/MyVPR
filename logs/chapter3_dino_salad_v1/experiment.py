"""Offline Meta DINO FT2 + official SALAD, matched four-arm training."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='GPU-cd291413-f70e-b165-c6c4-7ba4eb739b3a'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import sys
from pathlib import Path
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(OUT))
import random,json,time,math,fcntl
from contextlib import nullcontext
import numpy as np
import torch
from torch.utils.data import DataLoader,Dataset
from torchvision import transforms as T
from model import DinoSalad,extract_prefix,load_backbone
from losses import margin_term
from scripts.train_light_abc_vpr import read,write,gps_distance,retrieve
from scripts.clean_joint_v2_mining import ObjectiveV2
from src.dataloaders.train.gsv_cities import GSVCitiesDataset

ARMS=('arm_base','arm_a','arm_ab','arm_abc')
DIMENSION=8448
MICROBATCH=8

def seed():
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)

def new_model(arm,backbone):
    seed();return DinoSalad(arm,backbone).cuda()

class LiveBatches(Dataset):
    def __init__(self,data,schedule):self.data,self.schedule=data,schedule
    def __len__(self):return len(self.schedule)
    def __getitem__(self,index):
        values=[]
        for place in self.schedule[index]:
            state=random.getstate(),np.random.get_state(),torch.get_rng_state()
            try:
                value=int(np.random.SeedSequence([42,index,place]).generate_state(1)[0])
                random.seed(value);np.random.seed(value);torch.manual_seed(value)
                values.append(self.data[place])
            finally:
                random.setstate(state[0]);np.random.set_state(state[1]);torch.set_rng_state(state[2])
        return torch.cat([v[0] for v in values]),torch.tensor(self.schedule[index]).repeat_interleave(4),torch.cat([v[2]['coordinates'] for v in values])

def context(dtype):return torch.amp.autocast('cuda',dtype=dtype) if dtype else nullcontext()

def encode(model,images,backbone,dtype):
    parts=[]
    for chunk in images.split(MICROBATCH):
        with context(dtype):
            prefix=extract_prefix(backbone,chunk)
            if model.training and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint
                # Frozen blocks 0..9 run once; trainable FT2+head recomputed.
                z=checkpoint(model.from_prefix,*prefix,use_reentrant=False,preserve_rng_state=True)
            else:z=model.from_prefix(*prefix)
        parts.append(torch.nn.functional.normalize(z.float(),dim=1))
    return torch.cat(parts)

def metric_loss(z,labels,coordinates,arm):
    eye=torch.eye(len(labels),device=z.device,dtype=torch.bool)
    pos=labels[:,None].eq(labels[None])&~eye
    neg=labels[:,None].ne(labels[None])&torch.from_numpy(gps_distance(coordinates)>=50.).to(z.device)
    objective=ObjectiveV2()
    with torch.no_grad():
        s=objective.miner.distance(z,z)
        ap,p=torch.where(pos&(s-objective.miner.epsilon<s.masked_fill(~neg,-torch.inf).amax(1,keepdim=True)))
        an,n=torch.where(neg&(s+objective.miner.epsilon>s.masked_fill(~pos,torch.inf).amin(1,keepdim=True)))
    ms=objective.ms(z,labels,(ap,p,an,n))
    margin=margin_term(z,labels,coordinates) if arm=='arm_abc' else z.sum()*0.
    return ms+.5*margin,dict(ms=ms.item(),margin=margin.item())

def optimizer(model):
    tail=list(model.tail.parameters())+list(model.final_norm.parameters())
    tail_ids={id(p) for p in tail}
    head=[p for p in model.parameters() if id(p) not in tail_ids]
    return torch.optim.AdamW([
        dict(params=tail,lr=2e-5,weight_decay=1e-4,base_lr=2e-5,role='backbone_ft2_norm'),
        dict(params=head,lr=3e-4,weight_decay=1e-3,base_lr=3e-4,role='head')])

def status(phase,arm=None,**extra):write(OUT/'status.json',dict(phase=phase,arm=arm,**extra))

def verify_initialization(backbone):
    common={};counts={};errors={};ab_state=None;components={}
    images=torch.randn(2,3,280,280,device='cuda')
    base=new_model('arm_base',backbone).eval()
    with torch.no_grad():reference=base(images,backbone)
    for arm in ARMS:
        model=new_model(arm,backbone).eval()
        for n,p in model.state_dict().items():
            if n in common:assert torch.equal(common[n],p.cpu()),(arm,n)
            else:common[n]=p.cpu().clone()
        counts[arm]=sum(p.numel() for p in model.parameters())
        components[arm]=dict(tail=sum(p.numel() for p in model.tail.parameters()),
            official_norm=sum(p.numel() for p in model.final_norm.parameters()),
            A=0 if model.a is None else sum(p.numel() for p in model.a.parameters()),
            B=0 if model.b is None else sum(p.numel() for p in model.b.parameters()),
            SALAD=sum(p.numel() for p in model.salad.parameters()),C=0)
        assert all(p.requires_grad for p in model.parameters())
        for i in (10,11):
            for p,q in zip(model.tail[str(i)].parameters(),backbone.blocks[i].parameters()):
                assert p.data_ptr()!=q.data_ptr() and torch.equal(p,q)
        if arm=='arm_ab':ab_state={n:p.cpu().clone() for n,p in model.state_dict().items()}
        if arm=='arm_abc':assert all(torch.equal(p.cpu(),ab_state[n]) for n,p in model.state_dict().items())
        if model.a is not None:assert sum(p.numel() for p in model.a.parameters())==1229698
        if model.b is not None:
            assert all(p.data_ptr()!=q.data_ptr() for p,q in zip(model.b[0].parameters(),model.b[1].parameters()))
        with torch.no_grad():
            z=model(images,backbone)
            assert z.shape==(2,DIMENSION) and torch.isfinite(z).all()
            assert torch.allclose(z.norm(dim=1),torch.ones(2,device='cuda'),atol=1e-5)
            assert (z-reference).abs().max()<1e-5
            errors[arm]=float((z-reference).abs().max())
            z322=model(torch.randn(1,3,322,322,device='cuda'),backbone)
            assert z322.shape==(1,DIMENSION) and torch.isfinite(z322).all()
        print('INITIALIZATION',arm,'params',counts[arm],'difference',errors[arm],flush=True)
    # Validate only the extra margin term's exact zero-gradient dead zone.
    labels=torch.tensor([0,0,1,1],device='cuda')
    gps=np.array([[0,0],[0,0],[0,.001],[0,.001]])
    z=torch.tensor([[1.,0],[1.,0],[0,1.],[0,1.]],device='cuda',requires_grad=True)
    loss=margin_term(z,labels,gps)
    assert loss.item()==0 and torch.autograd.grad(loss,z)[0].count_nonzero()==0
    assert components['arm_base']['SALAD']==1411009
    write(OUT/'initialization.json',dict(parameters=counts,components=components,common_parameters_equal=True,
        exact_AB_ABC_initialization=True,dead_zone_zero_gradient=True,
        max_difference_from_base=errors,C_extra_parameters=0,
        explanation='All four models match in eval mode at step0; dropout remains official .3 during training'))
    del model,base;torch.cuda.empty_cache()

def smoke_arm(arm,backbone,data,schedule,dtype):
    model=new_model(arm,backbone).train();opt=optimizer(model)
    scaler=torch.amp.GradScaler('cuda',enabled=dtype==torch.float16)
    loader=LiveBatches(data,schedule[:3]);health=[]
    torch.cuda.reset_peak_memory_stats()
    for step in range(3):
        images,labels,gps=loader[step]
        opt.zero_grad(set_to_none=True)
        z=encode(model,images.cuda(),backbone,dtype)
        assert z.shape==(len(labels),DIMENSION)
        assert torch.allclose(z.norm(dim=1),torch.ones(len(z),device=z.device),atol=1e-5)
        loss,stats=metric_loss(z,labels.cuda(),gps.numpy(),arm)
        assert torch.isfinite(loss)
        scaler.scale(loss).backward();scaler.unscale_(opt)
        gradients={}
        for n,p in model.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(),(arm,step,n)
            gradients[n]=float(p.grad.abs().max())
        assert all(p.grad is None and not p.requires_grad for p in backbone.parameters())
        assert not backbone.training
        if step>0:
            for prefix in ('tail.10.','tail.11.','final_norm.','a.','b.0.','b.1.','salad.'):
                group=[v for k,v in gradients.items() if k.startswith(prefix)]
                if group:assert max(group)>0,(arm,step,prefix)
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        scaler.step(opt);scaler.update()
        health.append(dict(step=step+1,loss=loss.item(),**stats,gradient_max=gradients))
    result=dict(health=health,peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
        peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20)
    print('SMOKE',arm,'passed',result['peak_reserved_MiB'],flush=True)
    del model,opt,z,loss,images;torch.cuda.empty_cache()
    return result

def prepare(backbone,dtype):
    transform=T.Compose([T.Resize((280,280),interpolation=T.InterpolationMode.BICUBIC,antialias=True),T.ToTensor(),T.Normalize((.485,.456,.406),(.229,.224,.225))])
    data=GSVCitiesDataset(dataset_path=ROOT/'datasets/gsv_cities',cities='all',img_per_place=4,random_sample_from_each_place=True,transform=transform,return_metadata=True)
    contract_path=OUT/'contract.json'
    if contract_path.exists():return data,read(OUT/'schedule.json')
    trials=[]
    for places in (32,16):
        rng=np.random.default_rng(42)
        schedule=[rng.choice(len(data),places,replace=False).tolist() for _ in range(2000)]
        free=torch.cuda.mem_get_info()[0]/2**20
        try:
            result=smoke_arm('arm_abc',backbone,data,schedule,dtype)
            trials.append(dict(batch_places=places,free_MiB_before=free,passed=True,**result))
            break
        except torch.OutOfMemoryError:
            trials.append(dict(batch_places=places,free_MiB_before=free,passed=False,reason='CUDA OOM'))
            import gc;gc.collect();torch.cuda.empty_cache()
            if places==16:raise
    smoke={}
    for arm in ARMS:smoke[arm]=smoke_arm(arm,backbone,data,schedule,dtype)
    write(OUT/'smoke.json',dict(passed=True,memory_trials=trials,arms=smoke))
    if places==32:
        assert schedule==read(ROOT/'logs/chapter3_dino_gem_v1/schedule.json'),'Must reuse v1 place schedule at 32 places'
    write(OUT/'schedule.json',schedule)
    write(OUT/'dataset.json',dict(places=len(data),place_ids=data.places_ids.tolist(),all_cities=True))
    write(contract_path,dict(arms=ARMS,seed=42,steps=2000,warmup=100,lr=3e-4,wd=1e-3,clip=1.,
        batch_places=places,views=4,full_batch=places*4,microbatch=MICROBATCH,train_size=280,test_size=322,
        dimension=DIMENSION,rho_a=.25,rho_b=.15,B_independent_blocks=2,MS_GPS=50,margin_GPS=25,margin=.10,margin_weight=.5,
        lr_backbone=2e-5,wd_backbone=1e-4,trainable_DINO_blocks=[10,11],trainable_final_norm=True,frozen_DINO_blocks=list(range(10)),
        pool='Unmodified src.models.aggregators.salad.SALAD',salad_config=dict(num_channels=768,num_clusters=64,cluster_dim=128,token_dim=256,dropout=.3),L12='post-norm; post-norm CLS also passed',
        lambda_anchor=0.,precision=str(dtype),hashes=False,offline=True,real_images=True,feature_cache=False,
        checkpoint_policy='Frozen first10 blocks once per microbatch; recompute trainable last2 blocks+norm+head',
        C='Only arm_abc adds the dead-zone margin; identical architecture and initial weights to arm_ab',
        dropout_reproducibility='Common initial RNG; checkpoint preserves RNG; CPU/CUDA RNG states saved/restored on resume',
        baseline_scope='Official SALAD architecture retrained under user FT2/2000-step protocol, not paper-checkpoint reproduction'))
    return data,schedule

@torch.no_grad()
def activity(model,images,backbone,directory,step):
    modules={n:m for n,m in model.named_modules() if hasattr(m,'record')}
    for m in modules.values():m.record=True
    ratios={n:[] for n in modules}
    was=model.training;model.eval()
    for chunk in images.split(MICROBATCH):
        z=model(chunk,backbone)
        assert torch.isfinite(z).all()
        for n,m in modules.items():ratios[n].extend(m.activity.cpu().tolist())
    write(directory/f'activity_{step}.json',dict(step=step,diagnostic_only=True,
        residuals={n:dict(mean=float(np.mean(v)),maximum=float(max(v))) for n,v in ratios.items()}))
    for m in modules.values():m.record=False
    model.train(was)

def train(arm,backbone,data,schedule,dtype):
    directory=OUT/arm;directory.mkdir(exist_ok=True)
    model=new_model(arm,backbone);opt=optimizer(model)
    scaler=torch.amp.GradScaler('cuda',enabled=dtype==torch.float16)
    path=directory/'training.pt';start=0
    if path.exists():
        state=torch.load(path,map_location='cuda',weights_only=False)
        model.load_state_dict(state['weights']);opt.load_state_dict(state['optimizer']);scaler.load_state_dict(state['scaler']);start=state['step']
        torch.set_rng_state(state['rng_cpu'].cpu());torch.cuda.set_rng_state_all([v.cpu() for v in state['rng_cuda']])
        random.setstate(state['rng_python']);np.random.set_state(state['rng_numpy'])
    log=directory/'train.jsonl'
    if log.exists():
        rows=log.read_text().splitlines()
        extra=[r for r in rows if json.loads(r)['step']>start]
        if extra:write(directory/f'uncheckpointed_{time.time_ns()}.json',extra)
        log.write_text(''.join(r+'\n' for r in rows if json.loads(r)['step']<=start))
    full=LiveBatches(data,schedule)
    loader=DataLoader(torch.utils.data.Subset(full,list(range(start,2000))),batch_size=None,num_workers=4,pin_memory=True)
    model.train();tick=time.monotonic();torch.cuda.reset_peak_memory_stats()
    with log.open('a',buffering=1) as stream:
        for step,(images,labels,gps) in enumerate(loader,start+1):
            images=images.cuda(non_blocking=True);labels=labels.cuda()
            factor=step/100 if step<=100 else .5*(1+math.cos(math.pi*(step-100)/1900))
            for g in opt.param_groups:g['lr']=g['base_lr']*factor
            opt.zero_grad(set_to_none=True)
            z=encode(model,images,backbone,dtype)
            loss,stats=metric_loss(z,labels,gps.numpy(),arm)
            assert torch.isfinite(loss)
            scaler.scale(loss).backward();scaler.unscale_(opt)
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            scaler.step(opt);scaler.update()
            if step in (200,2000):activity(model,images,backbone,directory,step)
            row=dict(step=step,loss=loss.item(),**stats,grad=grad.item(),
                elapsed=time.monotonic()-tick,lr_backbone=opt.param_groups[0]['lr'],lr_head=opt.param_groups[1]['lr'],peak_MiB=torch.cuda.max_memory_allocated()/2**20)
            stream.write(json.dumps(row)+'\n')
            if step%10==0:print(arm,row,flush=True)
            if step%50==0 or step==2000:
                temp=path.with_suffix('.tmp')
                torch.save(dict(step=step,weights=model.state_dict(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),
                    rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state_all(),rng_python=random.getstate(),rng_numpy=np.random.get_state()),temp);temp.replace(path)
    model.eval()
    torch.save({k:v.cpu() for k,v in model.state_dict().items()},directory/'final.pt')
    write(directory/'complete.json',dict(steps=2000,parameters=sum(p.numel() for p in model.parameters()),dimension=DIMENSION))
    return model

@torch.no_grad()
def latency(model,backbone):
    x=torch.randn(1,3,322,322,device='cuda')
    for _ in range(10):model(x,backbone)
    timings=[]
    for _ in range(50):
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record();model(x,backbone);b.record();torch.cuda.synchronize();timings.append(a.elapsed_time(b))
    return dict(ms_mean=float(np.mean(timings)),ms_median=float(np.median(timings)),precision='fp32',batch=1,repeats=50,
        caveat='Shared GPU timings include contention; includes frozen front, trained FT2/norm and complete head')

@torch.no_grad()
def evaluate(model,name,backbone):
    from src.dataloaders.valid.pittsburgh import PittsburghDataset
    from src.dataloaders.valid.mapillary_sls import MapillarySLSDataset
    assert read(OUT/name/'complete.json')['steps']==2000
    transform=T.Compose([T.ToTensor(),T.Resize((322,322),interpolation=T.InterpolationMode.BICUBIC,antialias=True),T.Normalize((.485,.456,.406),(.229,.224,.225))])
    model.eval()
    if not (OUT/name/'latency.json').exists():write(OUT/name/'latency.json',latency(model,backbone))
    for ds,folder,expected in (('pitts-val','pitts30k-val',7608),('pitts-test','pitts30k-test',6816),('msls-val','msls-val',740)):
        target=OUT/name/(ds+'_322.json')
        if target.exists():continue
        dataset=(MapillarySLSDataset if ds=='msls-val' else PittsburghDataset)(ROOT/'datasets'/folder,transform)
        assert dataset.num_queries==expected
        descriptors=np.empty((len(dataset),DIMENSION),np.float32)
        for i,(images,ids) in enumerate(DataLoader(dataset,batch_size=MICROBATCH,num_workers=4,pin_memory=True)):
            z=encode(model,images.cuda(non_blocking=True),backbone,None)
            assert z.shape[1]==DIMENSION
            descriptors[ids.numpy()]=z.cpu().numpy()
            if i%200==0:
                print('EVAL',name,ds,i*MICROBATCH,len(dataset),flush=True)
                status('evaluation',name,dataset=ds,images_done=i*MICROBATCH,images_total=len(dataset))
        q=np.arange(dataset.num_references,len(dataset));gallery=np.arange(dataset.num_references)
        top,hits=retrieve(descriptors,q,gallery,dataset.ground_truth)
        np.savez_compressed(target.with_suffix('.npz'),query_ids=q,top20=top,hits=hits)
        write(target,dict(queries=len(q),counts=hits.sum(0).tolist(),recall=(hits.mean(0)*100).tolist(),dimension=DIMENSION))
        print('EVAL COMPLETE',name,ds,flush=True)

def report():
    from report_final import build_report
    build_report(OUT)

def main():
    os.chdir(ROOT);OUT.mkdir(exist_ok=True)
    inherited=os.environ.pop('CHAPTER3_GPU_LOCK_FD',None)
    lock=os.fdopen(int(inherited),'a') if inherited else open('/tmp/chapter3_GPU-cd291413-f70e-b165-c6c4-7ba4eb739b3a.lock','a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    seed();torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.mha.set_fastpath_enabled(False);torch.backends.cudnn.benchmark=False
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    try:
        status('offline_loading');backbone=load_backbone(ROOT,OUT)
        status('initialization_checks');verify_initialization(backbone)
        status('batch_memory_and_gradient_checks');data,schedule=prepare(backbone,dtype)
        report()
        for arm in ARMS:
            status('training',arm);model=train(arm,backbone,data,schedule,dtype)
            assert not backbone.training and all(p.grad is None and not p.requires_grad for p in backbone.parameters())
            status('evaluation',arm);evaluate(model,arm,backbone);report()
            del model;torch.cuda.empty_cache()
        status('complete');report();write(OUT/'scope_completion.json',dict(completed=ARMS,skipped=[]))
    except Exception as e:
        import traceback
        write(OUT/'failure.json',dict(error=str(e),traceback=traceback.format_exc()));status('failed');raise

if __name__=='__main__':main()
