"""Build isolated runner from the previously exercised data/evaluation harness."""
from pathlib import Path
out=Path(__file__).resolve().parent
root=out.parents[1]
s=(root/'logs/chapter3_frozen_dino_salad_v5_car_ablation/experiment.py').read_text()
s=s.replace('FrozenDinoSalad,orthogonal_penalty,extract,load_backbone','ModularMix,preserve_bn,slot_stats,extract,load_backbone')
s=s.replace("ARMS=('arm_v1ab_ci','arm_v1ab_ortho002')","ARMS=('arm_base','arm_a','arm_ab','arm_abc')")
s=s.replace("ORTHO_WEIGHT={'arm_v1ab_ci':0.,'arm_v1ab_ortho002':.02}","ORTHO_WEIGHT={a:(.05 if a=='arm_abc' else 0.) for a in ARMS}")
s=s.replace('DIMENSION=8448','DIMENSION=4096').replace('FrozenDinoSalad(arm,backbone)','ModularMix(arm,backbone)')
s=s.replace('280','320').replace('322','320').replace('2000','3000')
s=s.replace('factor=step/100 if step<=100 else .5*(1+math.cos(math.pi*(step-100)/1900))','factor=step/150 if step<=150 else .5*(1+math.cos(math.pi*(step-150)/2850))')
s=s.replace('if step in (200,3000)','if step in (300,3000)')
s=s.replace('value=checkpoint(forward,*features,use_reentrant=False,preserve_rng_state=True)',"value=checkpoint(forward,*features,use_reentrant=False,preserve_rng_state=True,context_fn=lambda:(nullcontext(),preserve_bn(model.tail)))")
start=s.index('def optimizer(model):');end=s.index('\ndef status(',start)
s=s[:start]+'''def optimizer(model):
    return torch.optim.AdamW([
        dict(params=list(model.tail.parameters()),lr=1e-4,base_lr=1e-4,weight_decay=1e-4,role='layer3'),
        dict(params=[p for n,p in model.named_parameters() if not n.startswith('tail.')],lr=3e-4,base_lr=3e-4,weight_decay=1e-3,role='head')])

'''+s[end:]
start=s.index('def verify_initialization(');end=s.index('\ndef smoke_arm(',start)
s=s[:start]+'''def verify_initialization(backbone):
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

'''+s[end:]
# Replace obsolete prefix checks with the groups present in the new model.
s=s.replace("('a.','b.0.','b.1.','salad.','c.interaction.norm.','c.interaction.cluster_mix.','c.interaction.up.')","('tail.','a.','b.0.','b.1.','head.','c.down.','c.up.')")
start=s.index('def prepare(');end=s.index('\n@torch.no_grad()\ndef activity(',start)
s=s[:start]+'''def prepare(backbone,dtype):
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

'''+s[end:]
# Add slot diagnostics without altering model's aggregation forward.
s=s.replace("write(directory/f'activity_{step}.json',dict(step=step,diagnostic_only=True,", "\n    cos=[]\n    for chunk in images.split(MICROBATCH):cos.extend(slot_stats(model.slots(*extract(backbone,chunk)))[1].cpu().tolist())\n    write(directory/f'activity_{step}.json',dict(step=step,diagnostic_only=True,slot_offdiagonal_cosine=float(np.mean(cos)),")
s=s.replace("caveat='Shared GPU timings include contention; includes all12 frozen DINO blocks/norm and complete trained head'","caveat='Shared GPU timing; includes complete frozen ResNet prefix, trainable layer3 and head'")
s=s.replace("if target.exists() and (ds not in ('pitts-test','msls-val') or (OUT/name/(ds+'_cluster_diagnosis.json')).exists()):continue","if target.exists():continue")
start=s.index("            if ds in ('pitts-test','msls-val'):",s.index('def evaluate('));end=s.index('            if i%200==0:',start)
s=s[:start]+s[end:]
start=s.index("        if ds in ('pitts-test','msls-val'):",s.index('def evaluate('));end=s.index("        print('EVAL COMPLETE'",start)
s=s[:start]+s[end:]
s=s.replace("        status('baseline_reuse');reuse_baseline();report()","        report()")
s=s.replace("reused=['arm_base','arm_ab','arm_v4ab_car']","reused=[]")
(out/'experiment.py').write_text(s)
(out/'launch.py').write_text("import experiment\nexperiment.main()\n")
