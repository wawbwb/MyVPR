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
from network import SaladAblation,load_trained_baseline,BASE,cluster_gram,offdiag
from benchmarks import build,validate_extra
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
def status(phase,**k):write(OUT/'status.json',dict(phase=phase,arm=CURRENT_ARM,**k))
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


ARMS=('arm_a','arm_ab','arm_abc')
CURRENT_ARM='setup'

def gradient_health(model):
    trainable=0;frozen=0;maxima={}
    for name,p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(),name
            trainable+=p.numel()
            group='norm' if name.startswith('dino.norm') else '.'.join(name.split('.')[:3]) if name.startswith('dino.blocks') else name.split('.')[0] if name.startswith('a.') else '.'.join(name.split('.')[:2]) if name.startswith('b.') else 'salad'
            maxima[group]=max(maxima.get(group,0.),float(p.grad.abs().max()))
        else:assert p.grad is None,name;frozen+=p.numel()
    assert all(v>0 for v in maxima.values()),maxima
    assert all(not m.training for m in model.dino.blocks[:8])
    return dict(trainable=trainable,frozen=frozen,gradient_max_by_group=maxima)

"""Additional orchestration functions assembled with unchanged baseline protocol helpers."""

def schedule_data(data):
    # No baseline writes. Same place indexing, exact stored schedule and view/augmentation seed rule.
    schedule=read(BASE/'schedule.json');metadata=read(BASE/'dataset.json')
    assert data.places_ids.tolist()==metadata['place_ids'] and len(data)==62514
    assert len(schedule)==4168
    for epoch in range(1,5):
        ids=[i for b in schedule if b['epoch']==epoch for i in b['places']]
        assert len(ids)==62514 and sorted(ids)==list(range(62514))
    write(OUT/'schedule.json',schedule);write(OUT/'dataset.json',metadata)
    return schedule

def new_model(arm):
    seed();return SaladAblation(OUT,arm).cuda()

def gradcache(model,images,labels,gps,dtype,micro,scaler=None,check_replay=False):
    weight=.02 if model.arm=='arm_abc' else 0.
    tokens=[];states=[];zs=[];grid=tuple(v//14 for v in images.shape[-2:])
    with torch.no_grad():
        for chunk in images.split(micro):
            with amp(dtype):
                token=model.prefix(chunk);states.append(rng());zs.append(model.tail(token,grid));tokens.append(token)
    after=rng();leaf=torch.cat(zs).detach().requires_grad_(True)
    loss,stats=objective(leaf,labels,gps);assert torch.isfinite(loss)
    derivative,=torch.autograd.grad(loss,leaf)
    replay_error=0.;offset=0;orthogonal=0.
    try:
        for token,state,z0 in zip(tokens,states,zs):
            restore(state)
            with amp(dtype):
                if weight:z,penalty=model.tail(token,grid,return_aux=True)
                else:z=model.tail(token,grid)
            if check_replay:replay_error=max(replay_error,float((z.detach()-z0).abs().max()))
            surrogate=(z*derivative[offset:offset+len(z)]).sum()
            if weight:
                weighted=penalty.mean()*(len(z)/len(labels))
                orthogonal+=float(weighted.detach());surrogate=surrogate+weight*weighted
            if scaler is None:surrogate.backward()
            else:scaler.scale(surrogate).backward()
            offset+=len(z)
    finally:restore(after)
    if check_replay:assert replay_error<1e-5,replay_error
    ms=float(loss.detach())
    return ms+weight*orthogonal,dict(**stats,ms=ms,ortho=orthogonal if weight else None,ortho_weight=weight,
        weighted_ortho=weight*orthogonal,replay_max_abs=replay_error if check_replay else None)

def initialization():
    images=torch.randn(2,3,224,224,device='cuda')
    common={};counts={};errors={};states={}
    base=new_model('salad_base').eval()
    with torch.no_grad():expected=base(images)
    baseline_rng=rng()
    for arm in ARMS:
        model=new_model(arm).eval()
        assert torch.equal(rng()['cpu'],baseline_rng['cpu']) and all(torch.equal(x,y) for x,y in zip(rng()['cuda'],baseline_rng['cuda']))
        for n,p in model.state_dict().items():
            if n in common:assert torch.equal(common[n],p.cpu()),(arm,n)
            else:common[n]=p.cpu().clone()
            if n.startswith(('dino.','salad.')):assert torch.equal(p,base.state_dict()[n]),(arm,n)
        with torch.no_grad():
            actual=model(images);errors[arm]=float((actual-expected).abs().max())
            assert errors[arm]<1e-5
            image322=torch.randn(1,3,322,322,device='cuda')
            assert model(image322).shape==(1,8448)
        counts[arm]=sum(p.numel() for p in model.trainable())
        states[arm]=dict(A=sum(p.numel() for p in model.a.parameters()),B=0 if model.b is None else sum(p.numel() for p in model.b.parameters()))
        print('INITIALIZATION',arm,counts[arm],errors[arm],flush=True)
    assert counts['arm_ab']==counts['arm_abc'] and states['arm_a']['A']==1229698
    write(OUT/'initialization.json',dict(trainable_parameters=counts,modules=states,zero_start_max_abs=errors,
        baseline_DINO_SALAD_tensors_equal=True,all_common_parameters_equal=True,training_RNG_matches_baseline=True,
        AB_ABC_same_structure_and_initial_tensors=True,no_hashes=True))
    del model,base,actual,expected,common;gc.collect();torch.cuda.empty_cache()

def equivalence(model,dtype):
    model.train();images=torch.randn(8,3,224,224,device='cuda')
    labels=torch.tensor([0]*4+[1]*4,device='cuda');gps=np.array([[0.,0.]]*4+[[1.,1.]]*4)
    results={};weight=.02 if model.arm=='arm_abc' else 0.
    for precision in (None,dtype):
        start=rng();model.zero_grad(set_to_none=True);zs=[];regularizers=[]
        with amp(precision):
            for chunk in images.split(4):
                token=model.prefix(chunk)
                if weight:
                    z,p=model.tail(token,(16,16),return_aux=True);regularizers.append(p)
                else:z=model.tail(token,(16,16))
                zs.append(z)
        loss,_=objective(torch.cat(zs),labels,gps)
        if weight:loss=loss+weight*torch.cat(regularizers).mean()
        loss.backward();reference={n:p.grad.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}
        expected=float(loss.detach());model.zero_grad(set_to_none=True);restore(start)
        cached,stats=gradcache(model,images,labels,gps,precision,4,check_replay=True)
        error=0.;scale=0.;maximum=0.
        for n,p in model.named_parameters():
            if p.requires_grad:
                a=reference[n];b=p.grad.detach().cpu();error+=float((a-b).double().square().sum());scale+=float(a.double().square().sum());maximum=max(maximum,float((a-b).abs().max()))
        relative=math.sqrt(error/max(scale,1e-30))
        assert abs(expected-cached)<1e-5 and relative<(2e-4 if precision is None else .02),(precision,expected,cached,relative)
        results[str(precision)]=dict(direct_loss=expected,cached_loss=cached,relative_gradient_L2=relative,max_abs_gradient_error=maximum,**stats)
        print('GRADCACHE EQUIVALENCE',model.arm,precision,relative,flush=True)
        del reference,loss,zs,regularizers
    model.zero_grad(set_to_none=True);torch.cuda.empty_cache()
    write(OUT/(model.arm+'_equivalence.json'),results)

def smoke_all(data,schedule,dtype):
    assert dtype==torch.bfloat16,'User protocol requires BF16 on this GPU'
    checks={};full=EpochBatches(data,schedule)
    for arm in ARMS:
        model=new_model(arm).train();equivalence(model,dtype)
        opt=torch.optim.AdamW(model.trainable(),lr=6e-5,weight_decay=1e-4)
        scaler=torch.amp.GradScaler('cuda',enabled=False);health=[];torch.cuda.reset_peak_memory_stats()
        for i in range(3):
            images,labels,gps,epoch=full[i];images=images.cuda();labels=labels.cuda();opt.zero_grad(set_to_none=True)
            loss,stats=gradcache(model,images,labels,gps.numpy(),dtype,60,scaler,check_replay=True)
            scaler.unscale_(opt);health.append(dict(step=i+1,loss=loss,**stats,**gradient_health(model)))
            torch.nn.utils.clip_grad_norm_(model.trainable(),1.,error_if_nonfinite=True);scaler.step(opt);scaler.update()
            print('SMOKE',arm,i+1,loss,flush=True)
        checks[arm]=dict(health=health,micro_images=60,peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20)
        del model,opt,scaler,images;gc.collect();torch.cuda.empty_cache()
    write(OUT/'smoke.json',dict(passed=True,arms=checks))

def set_record(model,value):
    for module in model.modules():
        if hasattr(module,'record'):module.record=value

@torch.no_grad()
def latency(model):
    model.eval();set_record(model,False);x=torch.randn(1,3,322,322,device='cuda')
    for _ in range(10):model(x)
    values=[]
    for _ in range(50):
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record();model(x);b.record();torch.cuda.synchronize();values.append(a.elapsed_time(b))
    return dict(ms_mean=float(np.mean(values)),ms_median=float(np.median(values)),batch=1,precision='fp32',resolution=322,repeats=50,shared_GPU=True)

def metrics(hits):return dict(queries=len(hits),counts=hits.sum(0).tolist(),recall=(hits.mean(0)*100).tolist(),dimension=8448,resolution=322)

@torch.no_grad()
def evaluate_one(model,arm,name,reuse=False):
    directory=OUT/arm;directory.mkdir(exist_ok=True)
    target=directory/(name+'_322.json');diag=directory/(name+'_clusters.json')
    if target.exists() and diag.exists():return
    dataset=build(name);nr=dataset.num_references;model.eval();set_record(model,True)
    modules={n:m for n,m in model.named_modules() if hasattr(m,'record')}
    cos=[];squares=[];ratios={n:[] for n in modules}
    query_only=reuse and name in ('pitts-test','msls-val')
    source=torch.utils.data.Subset(dataset,range(nr,len(dataset))) if query_only else dataset
    bank=None if query_only else np.empty((len(dataset),8448),np.float32)
    for batch,(images,ids) in enumerate(DataLoader(source,batch_size=8,num_workers=4,pin_memory=True)):
        z=model(images.cuda(non_blocking=True));assert torch.isfinite(z).all() and z.shape[1]==8448
        indexes=ids.numpy()
        if bank is not None:bank[indexes]=z.cpu().numpy()
        mask=np.ones(len(z),bool) if name=='amstertime' else indexes>=nr
        if mask.any():
            off=offdiag(cluster_gram(z[torch.from_numpy(mask).cuda()]))
            cos.extend(off.mean(1).cpu().tolist());squares.extend(off.square().mean(1).cpu().tolist())
            for n,m in modules.items():ratios[n].extend(m.activity.cpu().numpy()[mask].tolist())
        if batch%100==0:
            status('baseline_supplement' if reuse else 'evaluation',dataset=name,images_done=batch*8,images_total=len(source))
            print('EVAL',arm,name,batch*8,len(source),flush=True)
    set_record(model,False)
    q=np.arange(nr,len(dataset));gallery=np.arange(nr)
    if query_only:
        import shutil
        for ext in ('json','npz'):shutil.copy2(BASE/'salad_base'/(name+'_322.'+ext),directory/(name+'_322.'+ext))
    else:
        top,hits=retrieve(bank,q,gallery,dataset.ground_truth)
        if name=='amstertime':
            top_reverse,hits_reverse=retrieve(bank,gallery,q,dataset.ground_truth)
            result=metrics(np.concatenate((hits,hits_reverse)))
            result['old_to_new']=metrics(hits);result['new_to_old']=metrics(hits_reverse)
            result['directions_share_physical_pairs']=True
            np.savez_compressed(target.with_suffix('.npz'),query_ids=np.concatenate((q,gallery)),top20=np.concatenate((top,top_reverse)),hits=np.concatenate((hits,hits_reverse)),old_to_new=hits,new_to_old=hits_reverse)
        else:
            result=metrics(hits);np.savez_compressed(target.with_suffix('.npz'),query_ids=q,top20=top,hits=hits)
        result['protocol']=dataset.protocol;write(target,result)
    assert len(cos)==(len(dataset) if name=='amstertime' else dataset.num_queries)
    write(diag,dict(queries=len(cos),signed_offdiagonal_cosine_mean=float(np.mean(cos)),offdiagonal_squared_mean=float(np.mean(squares)),
        sample_scope='Both directions/all2462 images' if name=='amstertime' else 'Query images only',
        descriptor_layout='Original SALAD local8192 channels reshaped128x64/transposed64x128 and FP32 L2-normalized per cluster',
        residuals={n:dict(mean=float(np.mean(v)),maximum=float(max(v))) for n,v in ratios.items()}))
    np.savez_compressed(directory/(name+'_diagnostic_arrays.npz'),cosine=np.asarray(cos,np.float32),squared=np.asarray(squares,np.float32),**{n:np.asarray(v,np.float32) for n,v in ratios.items()})
    report();print('EVAL COMPLETE',arm,name,read(target)['counts'][:3],flush=True)

def supplement_baseline(extras):
    import shutil
    model=load_trained_baseline(OUT);directory=OUT/'salad_base';directory.mkdir(exist_ok=True)
    for name in ('complete.json','latency.json'):shutil.copy2(BASE/'salad_base'/name,directory/name)
    write(directory/'baseline_provenance.json',dict(weights=str(BASE/'salad_base/final.pt'),read_only=True,retrained=False,existing_Pitts_MSLS_hits_reused=True))
    for name in [x for x in ('amstertime','nordland') if x in extras]+['pitts-test','msls-val']:evaluate_one(model,'salad_base',name,reuse=True)
    del model;gc.collect();torch.cuda.empty_cache()

def report():
    from report_final import build_report
    build_report(OUT)

def main():
    global CURRENT_ARM
    os.chdir(ROOT);OUT.mkdir(exist_ok=True)
    lock=open('/tmp/chapter3_GPU-cd291413-f70e-b165-c6c4-7ba4eb739b3a.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.mha.set_fastpath_enabled(False)
    dtype=torch.bfloat16
    try:
        CURRENT_ARM='salad_base';status('checking_local_benchmarks');extras=validate_extra(OUT)
        write(OUT/'evaluation_sets.json',dict(sets=['pitts-test','msls-val']+extras,no_pitts_val=True))
        plan=read(BASE/'contract.json');plan.update(arms=ARMS,rho_A=.05,rho_B=.15,B_independent_blocks=2,ortho_weight_ABC=.02,
            no_public_score_gate=True,baseline_read_only=True,no_intermediate_public_evaluation=True,
            training_initialization='Original Meta + same seed42 SALAD initial weights, independent fresh4epoch runs',
            final_evaluation_sets=['pitts-test','msls-val']+extras)
        write(OUT/'protocol_plan.json',plan)
        supplement_baseline(extras)
        if not (OUT/'contract.json').exists():
            CURRENT_ARM='checks';status('initialization_checks');initialization()
            seed();temporary=SaladAblation(OUT,'arm_a').cuda();data=make_data();schedule=schedule_data(data)
            del temporary;gc.collect();torch.cuda.empty_cache();status('gradient_checks');smoke_all(data,schedule,dtype)
            contract=read(BASE/'contract.json');contract.update(arms=ARMS,baseline_read_only=str(BASE),
                schedule_source=str(BASE/'schedule.json'),place_index_source=str(BASE/'dataset.json'),
                A='Full sealed CleanCRG/AnchoredCCF1229698 parameters, L12 anchor + L8/L10/L12 conditional branches; rho.05',
                B='Two independent original frozen_salad_v1 EMARes768/G32/rho.15 blocks',
                C='No inference network change; MS+.02*per-sample offdiag64clusterGram squared',
                gradcache_ortho='Pass2 micro_bs/full_bs weighted sum; no microbatch retrieval losses',
                common_initial_DINO_SALAD=True,AB_ABC_same_initial_tensors=True,hashes=False,
                final_epoch_only=True,evaluation_sets=['pitts-test','msls-val']+extras)
            write(OUT/'contract.json',contract)
        else:
            seed();temporary=SaladAblation(OUT,'arm_a').cuda();data=make_data();schedule=schedule_data(data)
            del temporary;gc.collect();torch.cuda.empty_cache()
        for arm in ARMS:
            CURRENT_ARM=arm;model=new_model(arm)
            if not (OUT/arm/'complete.json').exists():status('training',total_steps=4168);train(model,data,schedule,dtype,60)
            else:
                state=torch.load(OUT/arm/'final.pt',map_location='cpu',weights_only=True)
                missing,unexpected=model.load_state_dict(state,strict=False);params=dict(model.named_parameters())
                assert not unexpected and all(n not in params or not params[n].requires_grad for n in missing)
            write(OUT/arm/'latency.json',latency(model))
            for name in ['pitts-test','msls-val']+extras:evaluate_one(model,arm,name)
            report();del model;gc.collect();torch.cuda.empty_cache()
        CURRENT_ARM='complete';status('complete');report()
        write(OUT/'scope_completion.json',dict(trained=list(ARMS),baseline_retrained=False,final_epoch=4,steps_per_arm=4168,evaluation_sets=['pitts-test','msls-val']+extras))
    except Exception as e:
        import traceback
        write(OUT/'failure.json',dict(error=str(e),traceback=traceback.format_exc()));status('failed');raise

def train(model,data,schedule,dtype,micro):
    directory=OUT/model.arm;directory.mkdir(exist_ok=True)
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
                torch.save(dict(step=step,weights={n:v.detach().cpu() for n,v in model.state_dict().items() if n.startswith(('a.','b.','salad.','dino.norm.')) or any(n.startswith(f'dino.blocks.{i}.') for i in range(8,12))},
                    optimizer=opt.state_dict(),scaler=scaler.state_dict(),rng=rng(),training_seconds=row['elapsed']),temp);temp.replace(path)
            if epoch_end:
                print('EPOCH COMPLETE',epoch,'steps',step,flush=True)
    model.eval();torch.save({n:v.detach().cpu() for n,v in model.state_dict().items() if n.startswith(('a.','b.','salad.','dino.norm.')) or any(n.startswith(f'dino.blocks.{i}.') for i in range(8,12))},directory/'final.pt')
    write(directory/'complete.json',dict(epochs=4,steps=len(schedule),trainable_parameters=sum(p.numel() for p in model.trainable()),
        dimension=8448,training_seconds=prior_elapsed+time.monotonic()-tick,peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20))


if __name__=='__main__':main()
