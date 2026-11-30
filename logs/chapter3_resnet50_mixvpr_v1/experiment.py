"""Two CAR attribution arms: CI+MS only; plain AB+ortho .02."""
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
from model import ModularMix,preserve_bn,slot_stats,extract,load_backbone
from scripts.train_light_abc_vpr import read,write,gps_distance,retrieve
from scripts.clean_joint_v2_mining import ObjectiveV2
from src.dataloaders.train.gsv_cities import GSVCitiesDataset

ARMS=('arm_base','arm_a','arm_ab','arm_abc')
V1=ROOT/'logs/chapter3_frozen_dino_salad_v1'
V4=ROOT/'logs/chapter3_frozen_dino_salad_v4_car'
ORTHO_WEIGHT={a:(.05 if a=='arm_abc' else 0.) for a in ARMS}
DIMENSION=4096
MICROBATCH=8

def seed():
    random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)

def new_model(arm,backbone):
    seed();return ModularMix(arm,backbone).cuda()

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

def encode(model,images,backbone,dtype,aux=False):
    parts=[];regularizers=[]
    for chunk in images.split(MICROBATCH):
        with context(dtype):
            features=extract(backbone,chunk)
            if model.training and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint
                # All12 frozen blocks+norm run once; only the head recomputes.
                forward=model.aggregate_with_aux if aux else model.aggregate
                value=checkpoint(forward,*features,use_reentrant=False,preserve_rng_state=True,context_fn=lambda:(nullcontext(),preserve_bn(model.tail)))
            else:value=model.aggregate_with_aux(*features) if aux else model.aggregate(*features)
            if aux:
                z,regularizer=value;regularizers.append(regularizer.float())
            else:z=value
        parts.append(torch.nn.functional.normalize(z.float(),dim=1))
    return (torch.cat(parts),torch.cat(regularizers)) if aux else torch.cat(parts)

def metric_loss(z,labels,coordinates,arm,ortho=None):
    eye=torch.eye(len(labels),device=z.device,dtype=torch.bool)
    pos=labels[:,None].eq(labels[None])&~eye
    neg=labels[:,None].ne(labels[None])&torch.from_numpy(gps_distance(coordinates)>=50.).to(z.device)
    objective=ObjectiveV2()
    with torch.no_grad():
        s=objective.miner.distance(z,z)
        ap,p=torch.where(pos&(s-objective.miner.epsilon<s.masked_fill(~neg,-torch.inf).amax(1,keepdim=True)))
        an,n=torch.where(neg&(s+objective.miner.epsilon>s.masked_fill(~pos,torch.inf).amin(1,keepdim=True)))
    ms=objective.ms(z,labels,(ap,p,an,n))
    weight=ORTHO_WEIGHT[arm]
    if weight==0:
        assert ortho is None
        return ms,dict(ms=ms.item(),ortho=None,ortho_weight=0.,weighted_ortho=0.)
    assert ortho is not None
    regularizer=ortho.mean()
    return ms+weight*regularizer,dict(ms=ms.item(),ortho=regularizer.item(),ortho_weight=weight,weighted_ortho=weight*regularizer.item())

def optimizer(model):
    return torch.optim.AdamW([
        dict(params=list(model.tail.parameters()),lr=1e-4,base_lr=1e-4,weight_decay=1e-4,role='layer3'),
        dict(params=[p for n,p in model.named_parameters() if not n.startswith('tail.')],lr=3e-4,base_lr=3e-4,weight_decay=1e-3,role='head')])


def status(phase,arm=None,**extra):write(OUT/'status.json',dict(phase=phase,arm=arm,**extra))

def verify_initialization(backbone):
    common={};counts={};errors={}
    images=torch.randn(2,3,320,320,device='cuda')
    base=new_model('arm_base',backbone).eval()
    with torch.no_grad():
        c1,c2=extract(backbone,images)
        assert c1.shape==(2,256,80,80) and c2.shape==(2,512,40,40)
        c3=base.tail(c2);reference=base.head(c3)
    for arm in ARMS:
        model=new_model(arm,backbone).eval()
        for n,p in model.state_dict().items():
            if n in common:assert torch.equal(common[n],p.cpu()),(arm,n)
            else:common[n]=p.cpu().clone()
        with torch.no_grad():
            z=model(images,backbone)
            errors[arm]=float((z-reference).abs().max())
            assert errors[arm]<1e-5 and z.shape==(2,DIMENSION)
        counts[arm]=sum(p.numel() for p in model.parameters())
        if model.b is not None:
            assert all(p.data_ptr()!=q.data_ptr() for p,q in zip(model.b[0].parameters(),model.b[1].parameters()))
        print('INITIALIZATION',arm,counts[arm],errors[arm],flush=True)
    # Verify buffer restoration of training-BN recomputation directly.
    model.train();opt=optimizer(model)
    from torch.utils.checkpoint import checkpoint
    before=[m.num_batches_tracked.item() for m in model.tail.modules() if isinstance(m,torch.nn.BatchNorm2d)]
    z=checkpoint(model.aggregate,*extract(backbone,images),use_reentrant=False,context_fn=lambda:(nullcontext(),preserve_bn(model.tail)))
    z.square().sum().backward()
    after=[m.num_batches_tracked.item() for m in model.tail.modules() if isinstance(m,torch.nn.BatchNorm2d)]
    assert all(b-a==1 for a,b in zip(before,after)),(before,after)
    write(OUT/'initialization.json',dict(parameters=counts,max_difference_from_base=errors,common_initial_tensors_equal=True,
        BN_recompute_single_update=True,features=['256x80x80','512x40x40','1024x20x20'],slot_position='after row_proj',hashes=False))
    del model,base,opt,z,common;torch.cuda.empty_cache()


def smoke_arm(arm,backbone,data,schedule,dtype):
    model=new_model(arm,backbone).train();opt=optimizer(model)
    scaler=torch.amp.GradScaler('cuda',enabled=dtype==torch.float16)
    loader=LiveBatches(data,schedule[:3]);health=[]
    torch.cuda.reset_peak_memory_stats()
    for step in range(3):
        images,labels,gps=loader[step]
        opt.zero_grad(set_to_none=True)
        if ORTHO_WEIGHT[arm]>0:z,ortho=encode(model,images.cuda(),backbone,dtype,aux=True)
        else:z,ortho=encode(model,images.cuda(),backbone,dtype),None
        assert z.shape==(len(labels),DIMENSION)
        assert torch.allclose(z.norm(dim=1),torch.ones(len(z),device=z.device),atol=1e-5)
        loss,stats=metric_loss(z,labels.cuda(),gps.numpy(),arm,ortho)
        assert torch.isfinite(loss)
        scaler.scale(loss).backward();scaler.unscale_(opt)
        gradients={}
        for n,p in model.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(),(arm,step,n)
            gradients[n]=float(p.grad.abs().max())
        assert all(p.grad is None and not p.requires_grad for p in backbone.parameters())
        assert not backbone.training
        if step>0:
            for prefix in ('tail.','a.','b.0.','b.1.','head.','c.down.','c.up.'):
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
    transform=T.Compose([T.Resize((320,320),interpolation=T.InterpolationMode.BICUBIC,antialias=True),T.ToTensor(),T.Normalize((.485,.456,.406),(.229,.224,.225))])
    data=GSVCitiesDataset(dataset_path=ROOT/'datasets/gsv_cities',cities='all',img_per_place=4,random_sample_from_each_place=True,transform=transform,return_metadata=True)
    if (OUT/'contract.json').exists():return data,read(OUT/'schedule.json')
    trials=[]
    for places in (32,16):
        rng=np.random.default_rng(42)
        schedule=[rng.choice(len(data),places,replace=False).tolist() for _ in range(3000)]
        try:
            health=smoke_arm('arm_abc',backbone,data,schedule,dtype)
            trials.append(dict(batch_places=places,passed=True,**health));break
        except torch.OutOfMemoryError:
            import gc
            trials.append(dict(batch_places=places,passed=False,reason='CUDA OOM'))
            gc.collect();torch.cuda.empty_cache()
            if places==16:raise
    smoke={a:smoke_arm(a,backbone,data,schedule,dtype) for a in ARMS}
    write(OUT/'smoke.json',dict(passed=True,memory_trials=trials,arms=smoke))
    write(OUT/'schedule.json',schedule)
    write(OUT/'dataset.json',dict(places=len(data),place_ids=data.places_ids.tolist(),all_cities=True))
    write(OUT/'contract.json',dict(arms=ARMS,seed=42,steps=3000,warmup=150,batch_places=places,views=4,
        full_batch=places*4,microbatch=MICROBATCH,train_size=320,test_size=320,dimension=4096,precision=str(dtype),
        backbone='ResNet50 IMAGENET1K_V1; train layer3 only; frozen stem/layer1/layer2 eval/no_grad',
        lr_backbone=1e-4,wd_backbone=1e-4,lr_head=3e-4,wd_head=1e-3,clip=1.,
        rho_a=.25,rho_b=.15,rho_c=.15,B_independent_blocks=2,MS_GPS=50,ortho_weights=ORTHO_WEIGHT,
        checkpoint='trainable tail+head recompute; BN buffers restored after recompute; training batch stats used both passes',
        BN_microbatch=MICROBATCH,margin_loss=False,anchor_loss=False,hashes=False,offline=True,
        baseline_scope='Official architecture retrained under specified 3000-step protocol, not published paper/checkpoint scores'))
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
    
    cos=[]
    for chunk in images.split(MICROBATCH):cos.extend(slot_stats(model.slots(*extract(backbone,chunk)))[1].cpu().tolist())
    write(directory/f'activity_{step}.json',dict(step=step,diagnostic_only=True,slot_offdiagonal_cosine=float(np.mean(cos)),
        cls_relative_change=dict(mean=0.,maximum=0.),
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
    loader=DataLoader(torch.utils.data.Subset(full,list(range(start,3000))),batch_size=None,num_workers=4,pin_memory=True)
    model.train();tick=time.monotonic();torch.cuda.reset_peak_memory_stats()
    with log.open('a',buffering=1) as stream:
        for step,(images,labels,gps) in enumerate(loader,start+1):
            images=images.cuda(non_blocking=True);labels=labels.cuda()
            factor=step/150 if step<=150 else .5*(1+math.cos(math.pi*(step-150)/2850))
            for g in opt.param_groups:g['lr']=g['base_lr']*factor
            opt.zero_grad(set_to_none=True)
            if ORTHO_WEIGHT[arm]>0:z,ortho=encode(model,images,backbone,dtype,aux=True)
            else:z,ortho=encode(model,images,backbone,dtype),None
            loss,stats=metric_loss(z,labels,gps.numpy(),arm,ortho)
            assert torch.isfinite(loss)
            scaler.scale(loss).backward();scaler.unscale_(opt)
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            scaler.step(opt);scaler.update()
            if step in (300,3000):activity(model,images,backbone,directory,step)
            row=dict(step=step,loss=loss.item(),**stats,grad=grad.item(),
                elapsed=time.monotonic()-tick,lr=opt.param_groups[0]['lr'],peak_MiB=torch.cuda.max_memory_allocated()/2**20)
            stream.write(json.dumps(row)+'\n')
            if step%10==0:print(arm,row,flush=True)
            if step%50==0 or step==3000:
                temp=path.with_suffix('.tmp')
                torch.save(dict(step=step,weights=model.state_dict(),optimizer=opt.state_dict(),scaler=scaler.state_dict(),
                    rng_cpu=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state_all(),rng_python=random.getstate(),rng_numpy=np.random.get_state()),temp);temp.replace(path)
    model.eval()
    torch.save({k:v.cpu() for k,v in model.state_dict().items()},directory/'final.pt')
    write(directory/'complete.json',dict(steps=3000,parameters=sum(p.numel() for p in model.parameters()),dimension=DIMENSION))
    return model

@torch.no_grad()
def latency(model,backbone):
    x=torch.randn(1,3,320,320,device='cuda')
    for _ in range(10):model(x,backbone)
    timings=[]
    for _ in range(50):
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record();model(x,backbone);b.record();torch.cuda.synchronize();timings.append(a.elapsed_time(b))
    return dict(ms_mean=float(np.mean(timings)),ms_median=float(np.median(timings)),precision='fp32',batch=1,repeats=50,
        caveat='Shared GPU timing; includes complete frozen ResNet prefix, trainable layer3 and head')

@torch.no_grad()
def evaluate(model,name,backbone):
    from src.dataloaders.valid.pittsburgh import PittsburghDataset
    from src.dataloaders.valid.mapillary_sls import MapillarySLSDataset
    assert read(OUT/name/'complete.json')['steps']==3000
    transform=T.Compose([T.ToTensor(),T.Resize((320,320),interpolation=T.InterpolationMode.BICUBIC,antialias=True),T.Normalize((.485,.456,.406),(.229,.224,.225))])
    model.eval()
    if not (OUT/name/'latency.json').exists():write(OUT/name/'latency.json',latency(model,backbone))
    for ds,folder,expected in (('pitts-val','pitts30k-val',7608),('pitts-test','pitts30k-test',6816),('msls-val','msls-val',740)):
        target=OUT/name/(ds+'_320.json')
        if target.exists():continue
        dataset=(MapillarySLSDataset if ds=='msls-val' else PittsburghDataset)(ROOT/'datasets'/folder,transform)
        assert dataset.num_queries==expected
        descriptors=np.empty((len(dataset),DIMENSION),np.float32)
        query_cos=[];query_square=[]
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
    lock=open('/tmp/chapter3_GPU-cd291413-f70e-b165-c6c4-7ba4eb739b3a.lock','a')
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
        status('complete');report();write(OUT/'scope_completion.json',dict(completed=ARMS,reused=[],skipped=[]))
    except Exception as e:
        import traceback
        write(OUT/'failure.json',dict(error=str(e),traceback=traceback.format_exc()));status('failed');raise

if __name__=='__main__':main()
