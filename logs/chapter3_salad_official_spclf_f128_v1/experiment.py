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
from network import SaladExperiment,load_history,BASE,HISTORY,cluster_gram,offdiag
from benchmarks import build,nordland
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


ARMS=('arm_a_spclf','arm_b_f128')
CURRENT_ARM='setup'
SETS=('pitts-test','msls-val','nordland-salad','nordland-legacy')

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
            group='norm' if name.startswith('dino.norm') else '.'.join(name.split('.')[:3]) if name.startswith('dino.blocks') else 'spclf' if name.startswith('spclf.') else '.'.join(name.split('.')[:2]) if name.startswith('f128.') else 'salad'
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
        with amp(precision):z=torch.cat([model(x) for x in images.split(5)])
        loss,_=objective(z,labels,gps);loss.backward()
        reference={n:p.grad.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}
        model.zero_grad(set_to_none=True);restore(start)
        cached,stats=gradcache(model,images,labels,gps,precision,5,check_replay=True)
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
    write(OUT/(model.arm+'_gradcache_equivalence.json'),result)


def schedule_data(data):
    schedule=read(BASE/'schedule.json');metadata=read(BASE/'dataset.json')
    assert data.places_ids.tolist()==metadata['place_ids'] and len(data)==62514 and len(schedule)==4168
    for epoch in range(1,5):
        ids=[i for b in schedule if b['epoch']==epoch for i in b['places']]
        assert len(ids)==62514 and sorted(ids)==list(range(62514))
    write(OUT/'schedule.json',schedule);write(OUT/'dataset.json',metadata);return schedule
def new_model(arm):seed();return SaladExperiment(OUT,arm).cuda()
def set_record(model,value):
    for m in model.modules():
        if hasattr(m,'record'):m.record=value

def initialization():
    images=torch.randn(2,3,224,224,device='cuda');base=new_model('salad_base').eval()
    with torch.no_grad():expected=base(images)
    baseline_rng=rng();checks={}
    for arm in ARMS:
        model=new_model(arm).eval()
        assert torch.equal(rng()['cpu'],baseline_rng['cpu']) and all(torch.equal(a,b) for a,b in zip(rng()['cuda'],baseline_rng['cuda']))
        for n,p in model.state_dict().items():
            if n.startswith(('dino.','salad.')):assert torch.equal(p,base.state_dict()[n]),(arm,n)
        with torch.no_grad():
            actual=model(images);error=float((actual-expected).abs().max())
            if arm=='arm_b_f128':assert error==0,error
            else:
                weights=model.spclf.layer_logits.softmax(0)
                torch.testing.assert_close(weights[:,0],torch.tensor([-2.2,-2.2,0.],device='cuda').softmax(0),rtol=0,atol=0)
                assert error>0,'SP-CLF intentionally starts at 9/9/82 mixture, not identity'
            assert model(torch.randn(1,3,322,322,device='cuda')).shape==(1,8448)
        checks[arm]=dict(trainable_parameters=sum(p.numel() for p in model.trainable()),initial_descriptor_max_abs_vs_base=error,
            common_DINO_SALAD_tensors_exact=True,RNG_matches_baseline=True,
            identity_required=arm=='arm_b_f128',SPCLF_initial_weights=None if model.spclf is None else model.spclf.layer_logits.softmax(0)[:,0].tolist())
        print('INITIALIZATION',arm,checks[arm],flush=True)
        del model;gc.collect();torch.cuda.empty_cache()
    write(OUT/'initialization.json',checks)
    del base,expected,actual;gc.collect();torch.cuda.empty_cache()

def smoke_all(data,schedule,dtype):
    results={};full=EpochBatches(data,schedule)
    for arm in ARMS:
        model=new_model(arm).train();equivalence(model,dtype)
        opt=torch.optim.AdamW(model.trainable(),lr=6e-5,weight_decay=1e-4)
        scaler=torch.amp.GradScaler('cuda',enabled=False);health=[];torch.cuda.reset_peak_memory_stats()
        for i in range(3):
            images,labels,gps,_=full[i];images=images.cuda();labels=labels.cuda();opt.zero_grad(set_to_none=True)
            loss,stats=gradcache(model,images,labels,gps.numpy(),dtype,60,scaler,check_replay=True)
            scaler.unscale_(opt);health.append(dict(step=i+1,loss=loss,**stats,**gradient_health(model)))
            torch.nn.utils.clip_grad_norm_(model.trainable(),1.,error_if_nonfinite=True);scaler.step(opt);scaler.update()
            print('SMOKE',arm,i+1,loss,flush=True)
        results[arm]=dict(health=health,micro_images=60,peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20)
        del model,opt,scaler,images;gc.collect();torch.cuda.empty_cache()
    write(OUT/'smoke.json',dict(passed=True,arms=results))

@torch.no_grad()
def retrieve(bank,queries,gallery,truth):
    gallery_gpu=torch.from_numpy(bank[gallery]).cuda();top=[]
    for start in range(0,len(queries),32):
        query=torch.from_numpy(bank[queries[start:start+32]]).cuda()
        scores=query.new_full((len(query),20),-torch.inf);indices=torch.zeros_like(scores,dtype=torch.long)
        for offset in range(0,len(gallery),512):
            sim=query@gallery_gpu[offset:offset+512].T;val,ids=sim.topk(min(20,sim.shape[1]))
            scores,selection=torch.cat((scores,val),1).topk(20)
            indices=torch.cat((indices,ids+offset),1).gather(1,selection)
        top.append(indices.cpu().numpy())
    top=np.concatenate(top);hits=np.asarray([[np.isin(row[:k],gt).any() for k in (1,5,10,20)] for row,gt in zip(top,truth)])
    return top,hits

@torch.no_grad()
def latency(model):
    model.eval();set_record(model,False);x=torch.randn(1,3,322,322,device='cuda')
    for _ in range(10):model(x)
    values=[]
    for _ in range(50):
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record();model(x);b.record();torch.cuda.synchronize();values.append(a.elapsed_time(b))
    return dict(ms_mean=float(np.mean(values)),ms_median=float(np.median(values)),batch=1,precision='fp32',resolution=322,repeats=50,shared_GPU=True)

def save_result(directory,name,top,hits,query_ids,protocol):
    counts=hits.sum(0).tolist();result=dict(queries=len(hits),counts=counts,recall=(hits.mean(0)*100).tolist(),dimension=8448,resolution=322,protocol=protocol)
    np.savez_compressed(directory/(name+'_322.npz'),query_ids=query_ids,top20=top,hits=hits)
    write(directory/(name+'_322.json'),result);print('RESULT',directory.name,name,counts[:3],flush=True)

@torch.no_grad()
def evaluate_one(model,arm,name):
    directory=OUT/arm;directory.mkdir(exist_ok=True)
    target=directory/(('nordland-salad' if name=='nordland' else name)+'_322.json')
    if target.exists() and (name!='nordland' or (directory/'nordland-legacy_322.json').exists()):return
    dataset=build(name);nr=dataset.num_references;model.eval();set_record(model,True)
    modules={n:m for n,m in model.named_modules() if hasattr(m,'record')}
    bank=np.empty((len(dataset),8448),np.float32);cos=[];squares=[];ratios={n:[] for n in modules};spstats={}
    for batch,(images,ids) in enumerate(DataLoader(dataset,batch_size=8,num_workers=4,pin_memory=True)):
        z=model(images.cuda(non_blocking=True));assert torch.isfinite(z).all() and z.shape[1]==8448
        indexes=ids.numpy();bank[indexes]=z.cpu().numpy()
        mask=indexes>=nr
        if name=='nordland':mask &= ((indexes-nr)%10==0)
        if mask.any():
            off=offdiag(cluster_gram(z[torch.from_numpy(mask).cuda()]))
            cos.extend(off.mean(1).cpu().tolist());squares.extend(off.square().mean(1).cpu().tolist())
            for n,m in modules.items():
                ratios[n].extend(m.activity.cpu().numpy()[mask].tolist())
                if hasattr(m,'diagnostics'):
                    for k,v in m.diagnostics.items():spstats.setdefault(k,[]).extend(v.cpu().numpy()[mask].tolist())
        if batch%100==0:
            status('historical_nordland_evaluation' if arm in ('salad_base','arm_b') else 'evaluation',dataset=name,images_done=batch*8,images_total=len(dataset))
            print('EVAL',arm,name,batch*8,len(dataset),flush=True)
    set_record(model,False)
    if name=='nordland':
        top,hits=retrieve(bank,nr+dataset.primary_frames,np.arange(nr),dataset.primary_truth)
        save_result(directory,'nordland-salad',top,hits,dataset.primary_frames,dataset.protocol)
        # Original direction/labels retained ONLY in compatibility appendix.
        top,hits=retrieve(bank,np.arange(nr),np.arange(nr,2*nr),dataset.ground_truth)
        legacy_protocol=dict(name='Historical Nordland27592 Summer gallery / Winter query',positive_rule=dataset.protocol['legacy_positive_rule'])
        save_result(directory,'nordland-legacy',top,hits,np.arange(nr,2*nr),legacy_protocol)
        if arm in ('salad_base','arm_b'):
            with np.load(HISTORY/arm/'nordland_322.npz') as old:
                np.testing.assert_array_equal(old['hits'],hits)
            write(directory/'legacy_recheck.json',dict(previous_hit_arrays_exactly_equal=True,history_read_only=True))
        diagnostic_name='nordland-salad';expected_queries=2760
    else:
        top,hits=retrieve(bank,np.arange(nr,len(dataset)),np.arange(nr),dataset.ground_truth)
        save_result(directory,name,top,hits,np.arange(nr,len(dataset)),dataset.protocol)
        diagnostic_name=name;expected_queries=dataset.num_queries
    assert len(cos)==expected_queries,(len(cos),expected_queries)
    diagnostic=dict(queries=len(cos),query_only=True,signed_offdiagonal_cosine_mean=float(np.mean(cos)),offdiagonal_squared_mean=float(np.mean(squares)),
        residuals={n:dict(mean=float(np.mean(v)),std=float(np.std(v)),maximum=float(max(v))) for n,v in ratios.items()},
        spclf_contribution={k:dict(mean=float(np.mean(v)),std=float(np.std(v))) for k,v in spstats.items()},
        nonlast_contribution_definition='||w8*LN8(U8)+w10*LN10(U10)||F / ||fused||F per query; also relative to weighted last. Norm ratios are not additive attribution shares.')
    write(directory/(diagnostic_name+'_clusters.json'),diagnostic)
    np.savez_compressed(directory/(diagnostic_name+'_diagnostic_arrays.npz'),cosine=np.asarray(cos,np.float32),squared=np.asarray(squares,np.float32),
        **{n:np.asarray(v,np.float32) for n,v in ratios.items()},**{'spclf_'+k:np.asarray(v,np.float32) for k,v in spstats.items()})
    del bank;report()

def supplement():
    import shutil
    for arm in ('salad_base','arm_b'):
        directory=OUT/arm;directory.mkdir(exist_ok=True)
        for name in ('pitts-test','msls-val'):
            for suffix in ('_322.json','_322.npz','_clusters.json'):shutil.copy2(HISTORY/arm/(name+suffix),directory/(name+suffix))
        for name in ('complete.json','latency.json'):shutil.copy2(HISTORY/arm/name,directory/name)
        model=load_history(OUT,arm);evaluate_one(model,arm,'nordland')
        del model;gc.collect();torch.cuda.empty_cache()

def report():
    from report_final import build_report
    build_report(OUT)

def main():
    global CURRENT_ARM
    os.chdir(ROOT);OUT.mkdir(exist_ok=True)
    lock=open('/tmp/chapter3_GPU-cd291413-f70e-b165-c6c4-7ba4eb739b3a.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.mha.set_fastpath_enabled(False);dtype=torch.bfloat16
    try:
        CURRENT_ARM='setup';status('nordland_protocol_check');dataset=nordland(OUT);del dataset
        write(OUT/'evaluation_sets.json',dict(main=['pitts-test','msls-val','nordland-salad'],appendix=['nordland-legacy'],no_pitts_val=True,no_amstertime=True))
        if not (OUT/'contract.json').exists():
            status('initialization_checks');initialization()
            seed();temporary=SaladExperiment(OUT,'arm_a_spclf').cuda();data=make_data();schedule=schedule_data(data)
            del temporary;gc.collect();torch.cuda.empty_cache();status('gradient_checks');smoke_all(data,schedule,dtype)
            contract=read(BASE/'contract.json');contract.update(arms=ARMS,history_read_only=[str(BASE),str(HISTORY)],schedule_source=str(BASE/'schedule.json'),
                modules=dict(SPCLF='blocks[8]/[10] own LN, blocks[11] native finalnorm; per-channel softmax logits[-2.2,-2.2,0]; CLS unchanged',
                F128='Two independent original EMARes arithmetic blocks,channels128/groups16/rho.15; after cluster_features only, score and token branches unchanged'),
                loss='Only standard GPS50m MS, no orthogonal/anchor/margin penalties',
                SPCLF_not_identity_by_design=True,F128_zero_start_exact=True,hashes=False,downloads=False,final_epoch_only=True,evaluation_sets=SETS)
            write(OUT/'contract.json',contract)
        else:
            seed();temporary=SaladExperiment(OUT,'arm_a_spclf').cuda();data=make_data();schedule=schedule_data(data)
            del temporary;gc.collect();torch.cuda.empty_cache()
        CURRENT_ARM='historical_inference';supplement()
        for arm in ARMS:
            CURRENT_ARM=arm;model=new_model(arm)
            if not (OUT/arm/'complete.json').exists():status('training',total_steps=4168);train(model,data,schedule,dtype,60)
            else:
                state=torch.load(OUT/arm/'final.pt',map_location='cpu',weights_only=True)
                missing,unexpected=model.load_state_dict(state,strict=False);params=dict(model.named_parameters())
                assert not unexpected and all(n not in params or not params[n].requires_grad for n in missing)
            write(OUT/arm/'latency.json',latency(model))
            if model.spclf is not None:
                w=model.spclf.layer_logits.softmax(0).detach().cpu()
                write(OUT/arm/'layer_weights.json',dict(indices=[8,10,11],mean=w.mean(1).tolist(),std=w.std(1,unbiased=False).tolist(),weights=w.tolist(),channel_count=768))
            for name in ('pitts-test','msls-val','nordland'):evaluate_one(model,arm,name)
            del model;gc.collect();torch.cuda.empty_cache();report()
        CURRENT_ARM='complete';status('complete');report()
        write(OUT/'scope_completion.json',dict(trained=ARMS,steps_per_arm=4168,epochs=4,historical_models_retrained=False,evaluation_sets=SETS,no_additional_runs=True))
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
                torch.save(dict(step=step,weights={n:v.detach().cpu() for n,v in model.state_dict().items() if n.startswith(('spclf.','f128.','salad.','dino.norm.')) or any(n.startswith(f'dino.blocks.{i}.') for i in range(8,12))},
                    optimizer=opt.state_dict(),scaler=scaler.state_dict(),rng=rng(),training_seconds=row['elapsed']),temp);temp.replace(path)
            if epoch_end:
                print('EPOCH COMPLETE',epoch,'steps',step,flush=True)
    model.eval();torch.save({n:v.detach().cpu() for n,v in model.state_dict().items() if n.startswith(('spclf.','f128.','salad.','dino.norm.')) or any(n.startswith(f'dino.blocks.{i}.') for i in range(8,12))},directory/'final.pt')
    write(directory/'complete.json',dict(epochs=4,steps=len(schedule),trainable_parameters=sum(p.numel() for p in model.trainable()),
        dimension=8448,training_seconds=prior_elapsed+time.monotonic()-tick,peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20))


if __name__=='__main__':main()
