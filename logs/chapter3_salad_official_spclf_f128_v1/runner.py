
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
