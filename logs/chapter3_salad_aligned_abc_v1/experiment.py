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
from network import Experiment,load_baseline,BASE,ARMS,PHASE1,PHASE2,prototype_loss,cluster_stats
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

def gradcache_ms(model,images,labels,gps,dtype,micro,scaler=None,check_replay=False):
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
            group='norm' if name.startswith('dino.norm') else '.'.join(name.split('.')[:3]) if name.startswith('dino.blocks') else name.split('.')[0] if name.startswith(('cbclf.','dynamic_dustbin.')) else '.'.join(name.split('.')[:2]) if name.startswith('ema.') else 'salad'
            maxima[group]=max(maxima.get(group,0.),float(p.grad.abs().max()))
        else:assert p.grad is None,name;frozen+=p.numel()
    assert all(v>0 for v in maxima.values()),maxima
    assert all(not m.training for m in model.dino.blocks[:8])
    return dict(trainable=trainable,frozen=frozen,gradient_max_by_group=maxima)


BASE=ROOT/'logs/chapter3_salad_official_aligned_v1'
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


CURRENT_ARM="setup"
def state_weights(model):
    names={n for n,p in model.named_parameters() if p.requires_grad}
    return {n:v.detach().cpu() for n,v in model.state_dict().items() if n in names}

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

def wait_memory(required_GiB,stage):
    import pynvml
    pynvml.nvmlInit();device=pynvml.nvmlDeviceGetHandleByUUID('GPU-cd291413-f70e-b165-c6c4-7ba4eb739b3a')
    announced=False
    while True:
        free=pynvml.nvmlDeviceGetMemoryInfo(device).free/2**30
        if free>=required_GiB:
            print('MEMORY READY',stage,free,flush=True);return
        status('waiting_for_GPU_memory',next_stage=stage,free_GiB=free,required_GiB=required_GiB)
        if not announced:print('WAITING GPU MEMORY',stage,'free',free,'need',required_GiB,flush=True);announced=True
        time.sleep(15)

def new_model(arm):seed();return Experiment(OUT,arm).cuda()

def gradcache(model,images,labels,gps,dtype,micro,scaler=None,check_replay=False):
    loss,stats=gradcache_ms(model,images,labels,gps,dtype,micro,scaler,check_replay)
    penalty=0.;backwards=0
    # Parameter-only regularizer is deliberately outside ALL microbatch loops.
    if model.arm=='arm_c2_cproto':
        auxiliary=prototype_loss(model);weighted=.05*auxiliary
        if scaler is None:weighted.backward()
        else:scaler.scale(weighted).backward()
        penalty=float(auxiliary.detach());backwards=1
    return loss+.05*penalty,dict(**stats,ms_loss=loss,prototype_ortho=penalty,prototype_weight=.05 if backwards else 0.,prototype_backward_calls=backwards)

def initialization(data,schedule):
    full=EpochBatches(data,schedule);images,_,_,_=full[0];images=images[:4].cuda()
    base=new_model('base_aligned').eval();common_rng=rng()
    with torch.no_grad():reference=base(images)
    results={};ema_initial=None
    for arm in ARMS:
        model=new_model(arm).eval();assert torch.equal(rng()['cpu'],common_rng['cpu'])
        assert all(torch.equal(a,b) for a,b in zip(rng()['cuda'],common_rng['cuda']))
        for n,p in model.state_dict().items():
            if n.startswith(('dino.','salad.')):assert torch.equal(p,base.state_dict()[n]),(arm,n)
        with torch.no_grad():
            actual=model(images);error=float((actual-reference).abs().max());model.record=True
            recorded=model(images);record_error=float((actual-recorded).abs().max());assert record_error<1e-5
            row=dict(trainable_parameters=sum(p.numel() for p in model.trainable()),delta_parameters=sum(p.numel() for p in model.trainable())-sum(p.numel() for p in base.trainable()),
                common_initial_tensors_exact=True,RNG_matches_base=True,initial_descriptor_max_abs_vs_base=error,recording_readout_max_abs=record_error)
            if model.cbclf is not None:
                values=model.activity['a_residual_ratio'];row['initial_residual_ratio']=dict(mean=float(values.mean()),min=float(values.min()),max=float(values.max()))
                # Do not silently change gamma or claim a failed requested
                # activation check passed. Resolve this with the user first.
                row['activation_in_requested_range']=.01<=float(values.mean())<=.05
                with amp(torch.bfloat16):
                    pack=model.prefix(images);assert pack[1].dtype==pack[2].dtype==torch.bfloat16
                    row['auxiliary_frozen_cache_dtypes']=[str(pack[1].dtype),str(pack[2].dtype)]
            else:assert error<1e-5,(arm,error)
            if model.dynamic_dustbin is not None:
                row['dynamic_z_initial_mean']=float(model.activity['z_image_mean'].mean())
                row['dynamic_z_initial_spatial_std']=float(model.activity['z_spatial_std'].max())
                assert row['dynamic_z_initial_mean']==float(model.salad.dust_bin) and row['dynamic_z_initial_spatial_std']==0.
            model.record=False
            with amp(torch.bfloat16):
                z=model(images);z0=base(images)
                if model.cbclf is None:assert float((z-z0).abs().max())<1e-5,(arm,'bf16 zero start')
            if model.ema is not None:
                if len(model.ema)==2:ema_initial={n:p.detach().cpu().clone() for n,p in model.ema[0].state_dict().items()}
                else:assert all(torch.equal(ema_initial[n],p.cpu()) for n,p in model.ema[0].state_dict().items())
            assert torch.isfinite(actual).all()
        results[arm]=row;print('INITIALIZATION',arm,row,flush=True)
        del model,actual,recorded,z,z0;gc.collect();torch.cuda.empty_cache()
    write(OUT/'initialization.json',results)
    del base,reference,images;gc.collect();torch.cuda.empty_cache()

def equivalence(model,dtype):
    model.train();images=torch.randn(8,3,224,224,device='cuda');labels=torch.tensor([0]*4+[1]*4,device='cuda');gps=np.zeros((8,2));results={}
    for precision in (None,dtype):
        masks=[]
        def hook(module,args,result):masks.append(result.detach().eq(0).cpu())
        handle=model.salad.cluster_features[1].register_forward_hook(hook)
        try:
            start=rng();model.zero_grad(set_to_none=True)
            with amp(precision):z=torch.cat([model(x) for x in images.split(5)])
            loss,_=objective(z,labels)
            if model.arm=='arm_c2_cproto':loss=loss+.05*prototype_loss(model)
            loss.backward();expected=float(loss.detach());reference={n:p.grad.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}
            direct=list(masks);masks.clear();model.zero_grad(set_to_none=True);restore(start)
            cached,stats=gradcache(model,images,labels,gps,precision,5,check_replay=True)
            assert len(masks)==2*len(direct)==8
            for i,a in enumerate(direct):assert torch.equal(a,masks[i]) and torch.equal(a,masks[i+len(direct)])
            error=0.;scale=0.
            for n,p in model.named_parameters():
                if p.requires_grad:
                    a=reference[n];b=p.grad.detach().cpu();error+=float((a-b).double().square().sum());scale+=float(a.double().square().sum())
            relative=math.sqrt(error/max(scale,1e-30));assert relative<(2e-4 if precision is None else .02),(model.arm,precision,relative)
            assert abs(expected-cached)<1e-5
            assert stats['prototype_backward_calls']==int(model.arm=='arm_c2_cproto')
            results[str(precision)]=dict(direct_loss=expected,cached_loss=cached,relative_gradient_L2=relative,dropout_masks_exact=True,unequal_test_chunks=[5,3],**stats)
            print('EQUIVALENCE',model.arm,precision,relative,flush=True)
            del reference,loss,z,direct
        finally:handle.remove()
    model.zero_grad(set_to_none=True);torch.cuda.empty_cache();write(OUT/(model.arm+'_equivalence.json'),results)

def full_smoke(model,data,schedule,dtype):
    full=EpochBatches(data,schedule);model.train();opt=torch.optim.AdamW(model.trainable(),lr=6e-5,weight_decay=9.5e-9)
    scheduler=torch.optim.lr_scheduler.LinearLR(opt,start_factor=1.,end_factor=.2,total_iters=4000)
    scaler=torch.amp.GradScaler('cuda',enabled=False);rows=[];torch.cuda.reset_peak_memory_stats()
    for i in range(3):
        images,labels,gps,_=full[i];images=images.cuda();labels=labels.cuda();opt.zero_grad(set_to_none=True)
        loss,stats=gradcache(model,images,labels,gps.numpy(),dtype,60,scaler,check_replay=True)
        scaler.unscale_(opt);health=gradient_health(model);norm=gradient_norm(model);lr=opt.param_groups[0]['lr']
        scaler.step(opt);scaler.update();scheduler.step()
        row=dict(step=i+1,loss=loss,gradient_norm_unclipped=norm,lr=lr,**stats,**health);rows.append(row);print('SMOKE',model.arm,row,flush=True)
    write(OUT/(model.arm+'_smoke.json'),dict(passed=True,micro_images=60,rows=rows,peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20))
    del opt,scheduler,scaler,images;model.zero_grad(set_to_none=True);gc.collect();torch.cuda.empty_cache()

@torch.inference_mode()
def latency(model):
    model.eval();model.record=False;x=torch.randn(1,3,322,322,device='cuda')
    for _ in range(10):model(x)
    values=[]
    for _ in range(50):
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True);a.record();model(x);b.record();torch.cuda.synchronize();values.append(a.elapsed_time(b))
    return dict(ms_mean=float(np.mean(values)),ms_median=float(np.median(values)),batch=1,precision='fp32',resolution=322,repeats=50,shared_GPU=True)

@torch.inference_mode()
def evaluate_one(model,arm,name,diagnostic_only=False):
    from benchmarks import build
    directory=OUT/arm;directory.mkdir(exist_ok=True);target=directory/(name+'_322.json');diagpath=directory/(name+'_diagnostics.json')
    if diagpath.exists() and target.exists():return
    dataset=build(name);nr=dataset.num_references;model.eval();model.record=True
    source=torch.utils.data.Subset(dataset,range(nr,len(dataset))) if diagnostic_only else dataset
    bank=None if diagnostic_only else np.empty((len(dataset),8448),np.float32);stats={}
    for batch,(images,ids) in enumerate(DataLoader(source,batch_size=8,num_workers=4,pin_memory=True)):
        z=model(images.cuda(non_blocking=True));assert z.dtype==torch.float32 and torch.isfinite(z).all();indexes=ids.numpy()
        if bank is not None:bank[indexes]=z.cpu().numpy()
        mask=indexes>=nr
        if mask.any():
            row=cluster_stats(z);row.update(model.activity)
            for key,value in row.items():stats.setdefault(key,[]).extend(value.cpu().numpy()[mask].tolist())
        if batch%100==0:
            status('baseline_query_diagnostics' if diagnostic_only else 'evaluation',dataset=name,images_done=batch*8,images_total=len(source));print('EVAL',arm,name,batch*8,len(source),flush=True)
    model.record=False
    if not diagnostic_only:
        top,hits=retrieve(bank,np.arange(nr,len(dataset)),np.arange(nr),dataset.ground_truth)
        query_ids=dataset.query_ids if name=='nordland-salad' else np.arange(nr,len(dataset))
        if name=='nordland-salad':
            official=np.load(dataset.protocol['GT'],allow_pickle=True)
            direct=np.asarray([[np.isin(row[:k],pos).any() for k in (1,5,10,20)] for row,pos in zip(top,official)])
            np.testing.assert_array_equal(hits,direct)
            write(directory/'official_GT_check.json',dict(queries=2760,all_hit_arrays_equal=True,GT_source=dataset.protocol['GT'],no_hashes=True))
        np.savez_compressed(target.with_suffix('.npz'),query_ids=query_ids,top20=top,hits=hits)
        write(target,dict(queries=len(hits),counts=hits.sum(0).tolist(),recall=(hits.mean(0)*100).tolist(),dimension=8448,resolution=322,protocol=dataset.protocol))
        print('RESULT',arm,name,hits.sum(0).tolist(),flush=True)
    assert all(len(v)==dataset.num_queries for v in stats.values())
    summary={k:dict(mean=float(np.mean(v)),std=float(np.std(v)),min=float(min(v)),max=float(max(v))) for k,v in stats.items()}
    zmean=summary['z_image_mean']['mean'];zsecond=summary['z_square_mean']['mean']
    result=dict(query_only=True,queries=dataset.num_queries,statistics=summary,parameter_diagnostics=model.parameter_diagnostics(),
        dynamic_z=dict(mean=zmean,across_image_mean_std=summary['z_image_mean']['std'],mean_within_image_spatial_std=summary['z_spatial_std']['mean'],combined_std=math.sqrt(max(0.,zsecond-zmean*zmean))),
        dustbin_note='Sinkhorn has fixed row marginals. Average dustbin mass alone is not an unconstrained discard-rate metric; finite-iteration/spatial changes must be interpreted with retrieval.')
    write(diagpath,result);np.savez_compressed(directory/(name+'_diagnostic_arrays.npz'),**{k:np.asarray(v,np.float32) for k,v in stats.items()})
    del bank;report()

def report():
    from report_final import build_report
    build_report(OUT,'progress_report.md',ARMS)

def copy_baseline():
    import shutil
    directory=OUT/'base_aligned';directory.mkdir(exist_ok=True)
    for name in SETS:
        for ext in ('json','npz'):shutil.copy2(BASE/'base_aligned'/(name+'_322.'+ext),directory/(name+'_322.'+ext))
    for name in ('complete.json','latency.json'):shutil.copy2(BASE/'base_aligned'/name,directory/name)

def main():
    global CURRENT_ARM
    os.chdir(ROOT);OUT.mkdir(exist_ok=True)
    lock=open('/tmp/chapter3_GPU-cd291413-f70e-b165-c6c4-7ba4eb739b3a.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.mha.set_fastpath_enabled(False);dtype=torch.bfloat16
    try:
        copy_baseline();report();seed();data=make_data();schedule=schedule_data(data)
        if not (OUT/'initialization.json').exists():
            wait_memory(3.,'lightweight_shared_initialization');status('initialization_checks');initialization(data,schedule)
        # These checks do backward-only comparisons on disposable models;
        # no optimizer updates or formal training occur before spec resolution.
        for arm in ARMS:
            if not (OUT/(arm+'_equivalence.json')).exists():
                CURRENT_ARM=arm;wait_memory(3.,arm+'_small_gradient_check');model=new_model(arm);status('gradient_checks');equivalence(model,dtype)
                del model;gc.collect();torch.cuda.empty_cache()
        initial=read(OUT/'initialization.json')['arm_a_cbclf']
        resolution=read(OUT/'a_spec_resolution.json') if (OUT/'a_spec_resolution.json').exists() else {}
        if not initial['activation_in_requested_range'] and not resolution.get('accept_measured_initial_ratio',False):
            status('awaiting_A_spec_resolution',initial_A_ratio=initial['initial_residual_ratio'],gamma=.10,formal_training_started=False)
            write(OUT/'preflight_completion.json',dict(common_initialization_checked=True,all_five_gradient_checks_complete=True,
                formal_training_started=False,waiting_for='User decision on fixed gamma.10 approved; verify requested1-5% activation'))
            report();return
        contract=read(BASE/'contract.json');contract.update(arms=ARMS,phases=[PHASE1,PHASE2],baseline_read_only=str(BASE),
            initialization_source='Exact seed42 aligned constructor with common parameter elementwise/RNG checks; fresh training per arm',
            A='Frozen blocks5/7 auxiliary BF16 caches,own LN,Linear1536->128/GELU/Linear128->768,gamma.10 (explicit user approval) nonzero default initialization',
            B='Independent original768/G32/rho.15 EMARes x2/x1,only cluster_features branch;clean score and CLS',
            C1='Zero global/local heads;float32 z=dust_bin+2*tanh(global+local);upstream float32 Sinkhorn',
            C2='MS+.05*||normalized score prototypes Gram-I||F^2/64;ONE parameter-only backward after all pass2 micros',
            no_extra_runs=True,no_hashes=True,phase1_report_before_phase2=True)
        write(OUT/'contract.json',contract)
        # All required baseline query diagnostics use only read-only historical weights.
        if not all((OUT/'base_aligned'/(name+'_diagnostics.json')).exists() for name in SETS):
            CURRENT_ARM='base_aligned';wait_memory(3.,'baseline_query_diagnostics');model=load_baseline(OUT)
            write(OUT/'base_aligned/parameter_diagnostics.json',model.parameter_diagnostics())
            for name in SETS:evaluate_one(model,'base_aligned',name,True)
            del model;gc.collect();torch.cuda.empty_cache()
        for index,arm in enumerate(ARMS):
            CURRENT_ARM=arm
            if not (OUT/(arm+'_equivalence.json')).exists():
                wait_memory(3.,arm+'_small_gradient_check');model=new_model(arm);status('gradient_checks');equivalence(model,dtype)
                del model;gc.collect();torch.cuda.empty_cache()
            if not (OUT/(arm+'_smoke.json')).exists():
                wait_memory(6.5,arm+'_fixed_micro60_smoke');model=new_model(arm);status('full_batch_smoke');full_smoke(model,data,schedule,dtype)
                del model;gc.collect();torch.cuda.empty_cache()
            if not (OUT/arm/'complete.json').exists():wait_memory(6.5,arm+'_formal_training')
            else:wait_memory(3.,arm+'_final_evaluation')
            model=new_model(arm)
            if not (OUT/arm/'complete.json').exists():status('training',total_steps=4168);train(model,data,schedule,dtype)
            else:
                state=torch.load(OUT/arm/'final.pt',map_location='cpu',weights_only=True);missing,unexpected=model.load_state_dict(state,strict=False);params=dict(model.named_parameters())
                assert not unexpected and all(n not in params or not params[n].requires_grad for n in missing)
            model.eval();write(OUT/arm/'latency.json',latency(model));write(OUT/arm/'parameter_diagnostics.json',model.parameter_diagnostics())
            for name in SETS:evaluate_one(model,arm,name)
            del model;gc.collect();torch.cuda.empty_cache();report()
            if index==2:
                from report_final import build_report
                build_report(OUT,'phase1_report.md',PHASE1)
                write(OUT/'phase1_completion.json',dict(arms=PHASE1,all_final_tests_complete=True,next_phase=PHASE2))
                print('PHASE1 REPORT WRITTEN; START PHASE2',flush=True)
        from report_final import build_report
        build_report(OUT,'final_report.md',ARMS)
        status('complete');write(OUT/'scope_completion.json',dict(trained=ARMS,epochs=4,steps_per_arm=4168,evaluation_sets=SETS,no_extra_runs=True,phase1_report_written=True))
    except Exception as e:
        import traceback
        write(OUT/'failure.json',dict(error=str(e),traceback=traceback.format_exc()));status('failed');raise

def train(model,data,schedule,dtype):
    directory=OUT/model.arm;directory.mkdir(exist_ok=True)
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

if __name__=='__main__':main()
