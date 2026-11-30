
PRIOR=ROOT/'logs/chapter3_salad_official_ablation_v1'
SETS=('pitts-test','msls-val','nordland')

@torch.no_grad()
def retrieve(bank,queries,gallery,truth):
    # Identical 32x512 products/topk merge order; cache gallery once on GPU.
    # No approximate search or changes to benchmark ground truth.
    gallery_cpu=bank[gallery];gallery_gpu=torch.from_numpy(gallery_cpu).cuda()
    top=[]
    for start in range(0,len(queries),32):
        query=torch.from_numpy(bank[queries[start:start+32]]).cuda()
        scores=torch.full((len(query),20),-torch.inf,device='cuda');indices=torch.zeros_like(scores,dtype=torch.long)
        for offset in range(0,len(gallery),512):
            sim=query@gallery_gpu[offset:offset+512].T
            val,ids=sim.topk(min(20,sim.shape[1]),dim=1)
            scores,selection=torch.cat((scores,val),dim=1).topk(20,dim=1)
            indices=torch.cat((indices,ids+offset),dim=1).gather(1,selection)
        top.append(indices.cpu().numpy())
    top=np.concatenate(top)
    hits=np.asarray([[np.isin(row[:k],gt).any() for k in (1,5,10,20)] for row,gt in zip(top,truth)])
    return top,hits

def search_check():
    from scripts.train_light_abc_vpr import retrieve as original_search
    rng0=np.random.default_rng(42);bank=rng0.normal(size=(1100,8448)).astype(np.float32)
    bank/=np.linalg.norm(bank,axis=1,keepdims=True)
    q=np.arange(1024,1100);g=np.arange(1024);gt=[np.asarray([i%1024]) for i in q]
    a,h0=original_search(bank,q,g,gt);b,h1=retrieve(bank,q,g,gt)
    np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(h0,h1)
    write(OUT/'retrieval_equivalence.json',dict(exact_top20_equal=True,all_hits_equal=True,query_block=32,gallery_block=512,no_hashes=True))

def load_old(arm):
    seed();model=SaladAblation(OUT,arm).cuda()
    state=torch.load(PRIOR/arm/'final.pt',map_location='cpu',weights_only=True)
    missing,unexpected=model.load_state_dict(state,strict=False);params=dict(model.named_parameters())
    assert not unexpected and all(n not in params or not params[n].requires_grad for n in missing)
    return model.eval()

def parameter_audit(model):
    if (OUT/'a_parameter_audit.json').exists():return
    initial=new_model('arm_a').eval();rows={}
    for name,p in model.a.named_parameters():
        a=initial.a.state_dict()[name].float();b=p.detach().float();delta=(b-a).norm().item();n=a.norm().item()
        rows[name]=dict(shape=list(p.shape),initial_norm=n,final_norm=b.norm().item(),update_norm=delta,
            relative_update=delta/n if n else None,final_rms=b.square().mean().sqrt().item(),zero_initialized=n==0)
    write(OUT/'a_parameter_audit.json',dict(reference='Exactly recreated prior seed42 constructor, including original SALAD then full A then two B initializations',parameters=rows))
    del initial;gc.collect();torch.cuda.empty_cache()

@torch.no_grad()
def diagnose_a():
    if (OUT/'diagnosis_complete.json').exists():return
    import shutil
    CURRENT='arm_a_off';model=load_old('arm_a');parameter_audit(model)
    # Baseline/normal A recalls are reused without evaluation of any forbidden set.
    for arm in ('salad_base','arm_a'):
        directory=OUT/arm;directory.mkdir(exist_ok=True)
        for name in SETS:
            for ext in ('json','npz'):shutil.copy2(PRIOR/arm/(name+'_322.'+ext),directory/(name+'_322.'+ext))
            shutil.copy2(PRIOR/arm/(name+'_clusters.json'),directory/(name+'_clusters.json'))
        for name in ('complete.json','latency.json'):
            shutil.copy2(PRIOR/arm/name,directory/name)
    # Hooks observe exact existing forward tensors; no parameter is modified.
    capture={};handles=[]
    def hook(name):
        def save(module,args,result):capture[name]=result[0].detach() if isinstance(result,tuple) else result.detach()
        return save
    handles.append(model.a.up.register_forward_hook(hook('anchor_raw')))
    handles.append(model.a.complement.register_forward_hook(hook('addition')))
    for name in SETS:
        directory=OUT/CURRENT;directory.mkdir(exist_ok=True)
        target=directory/(name+'_322.json')
        if target.exists():continue
        dataset=build(name);nr=dataset.num_references
        bank=np.empty((len(dataset),8448),np.float32)
        measures={k:[] for k in ('descriptor_L2_on_off','raw_rms','anchor_raw_rms','addition_rms','raw_abs_over_1','residual_ratio','linear_relative_error')}
        set_record(model,True)
        for batch,(images,ids) in enumerate(DataLoader(dataset,batch_size=8,num_workers=4,pin_memory=True)):
            tokens=model.prefix(images.cuda(non_blocking=True));features=model.features(tokens,(23,23))
            zoff=model.readout(features,disable_a=True);bank[ids.numpy()]=zoff.cpu().numpy()
            mask=ids.numpy()>=nr
            if mask.any():
                zon=model.readout(features);raw=capture['anchor_raw']+capture['addition'];last=features[2]
                delta=.05*last.square().mean(1,keepdim=True).sqrt()*raw.tanh()
                linear=.05*last.square().mean(1,keepdim=True).sqrt()*raw
                values=dict(descriptor_L2_on_off=(zon-zoff).norm(dim=1),raw_rms=raw.square().flatten(1).mean(1).sqrt(),
                    anchor_raw_rms=capture['anchor_raw'].square().flatten(1).mean(1).sqrt(),addition_rms=capture['addition'].square().flatten(1).mean(1).sqrt(),
                    raw_abs_over_1=(raw.abs()>1).float().flatten(1).mean(1),residual_ratio=model.a.activity,
                    linear_relative_error=(linear-delta).flatten(1).norm(dim=1)/delta.flatten(1).norm(dim=1).clamp_min(1e-12))
                for k,v in values.items():measures[k].extend(v.cpu().numpy()[mask].tolist())
            if batch%100==0:
                status('a_off_readout_diagnosis',dataset=name,images_done=min(batch*8,len(dataset)),images_total=len(dataset))
                print('A OFF DIAG',name,batch*8,len(dataset),flush=True)
        top,hits=retrieve(bank,np.arange(nr,len(dataset)),np.arange(nr),dataset.ground_truth)
        result=metrics(hits);result['protocol']=dataset.protocol;result['same_trained_A_backbone_and_SALAD']=True
        np.savez_compressed(target.with_suffix('.npz'),query_ids=np.arange(nr,len(dataset)),top20=top,hits=hits)
        write(target,result)
        write(directory/(name+'_mechanism.json'),{k:dict(mean=float(np.mean(v)),median=float(np.median(v)),maximum=float(max(v))) for k,v in measures.items()})
        np.savez_compressed(directory/(name+'_mechanism_arrays.npz'),**{k:np.asarray(v,np.float32) for k,v in measures.items()})
        del bank;report();print('A OFF DONE',name,result['counts'][:3],flush=True)
    for handle in handles:handle.remove()
    del model;gc.collect();torch.cuda.empty_cache()
    # Add missing threshold diagnostic for baseline; only query images inferred.
    model=load_trained_baseline(OUT)
    for name in SETS:
        p=OUT/'salad_base'/(name+'_clusters.json')
        if 'absolute_cosine_over_015_fraction' not in read(p):
            p.unlink() # Only the newly copied diagnostic, never a historical file.
            evaluate_one(model,'salad_base',name,reuse=True)
    del model;gc.collect();torch.cuda.empty_cache()
    write(OUT/'diagnosis_complete.json',dict(training_performed=False,sets=SETS,existing_weights_unchanged=True))
    report()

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
        CURRENT_ARM='diagnosis';status('checking_local_benchmarks');extras=validate_extra(OUT);assert extras==['nordland']
        write(OUT/'evaluation_sets.json',dict(sets=SETS,no_pitts_val=True,no_amstertime=True))
        search_check();diagnose_a()
        if not (OUT/'contract.json').exists():
            CURRENT_ARM='checks';status('initialization_checks');initialization()
            seed();temporary=SaladAblation(OUT,'arm_b').cuda();data=make_data();schedule=schedule_data(data)
            del temporary;gc.collect();torch.cuda.empty_cache();status('gradient_checks');smoke_all(data,schedule,dtype)
            contract=read(BASE/'contract.json');contract.update(arms=ARMS,baseline_read_only=str(BASE),prior_read_only=str(PRIOR),
                schedule_source=str(BASE/'schedule.json'),B='Two independent original EMARes768/G32/rho.15; no A instantiated in forward or optimizer',
                C='MS + .02*mean(relu(abs(offdiag64clusterGram)-.15)^2)',
                gradcache_ortho='Pass2 sample-weighted micro_bs/full_bs; unequal micro split checked; one full-batch MS gradient',
                common_initial_DINO_SALAD=True,B_BC_same_initial_tensors=True,hashes=False,
                final_epoch_only=True,evaluation_sets=SETS)
            write(OUT/'contract.json',contract)
        else:
            seed();temporary=SaladAblation(OUT,'arm_b').cuda();data=make_data();schedule=schedule_data(data)
            del temporary;gc.collect();torch.cuda.empty_cache()
        for arm in ARMS:
            CURRENT_ARM=arm;model=new_model(arm)
            if not (OUT/arm/'complete.json').exists():status('training',total_steps=4168);train(model,data,schedule,dtype,60)
            else:
                state=torch.load(OUT/arm/'final.pt',map_location='cpu',weights_only=True)
                missing,unexpected=model.load_state_dict(state,strict=False);params=dict(model.named_parameters())
                assert not unexpected and all(n not in params or not params[n].requires_grad for n in missing)
            write(OUT/arm/'latency.json',latency(model))
            for name in SETS:evaluate_one(model,arm,name)
            report();del model;gc.collect();torch.cuda.empty_cache()
        CURRENT_ARM='complete';status('complete');report()
        write(OUT/'scope_completion.json',dict(trained=list(ARMS),baseline_retrained=False,final_epoch=4,steps_per_arm=4168,evaluation_sets=SETS))
    except Exception as e:
        import traceback
        write(OUT/'failure.json',dict(error=str(e),traceback=traceback.format_exc()));status('failed');raise
