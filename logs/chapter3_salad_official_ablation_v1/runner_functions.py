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
