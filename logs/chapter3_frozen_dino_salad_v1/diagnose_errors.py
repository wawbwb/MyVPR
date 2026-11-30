"""Inference-only error/branch/transport diagnosis of sealed v1 final weights.

Never constructs an optimizer, calls backward, downloads weights or hashes.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']='GPU-cd291413-f70e-b165-c6c4-7ba4eb739b3a'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import sys,json,time,fcntl,importlib.util
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision import transforms as T

EXPERIMENT=Path(__file__).resolve().parent
ROOT=EXPERIMENT.parents[1]
OUT=EXPERIMENT/'error_diagnosis'
sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('diagnosis_v1_model',EXPERIMENT/'model.py')
v1=importlib.util.module_from_spec(spec);spec.loader.exec_module(v1)
from src.models.aggregators.salad import log_optimal_transport
from src.dataloaders.valid.pittsburgh import PittsburghDataset
from src.dataloaders.valid.mapillary_sls import MapillarySLSDataset

ARMS=('arm_base','arm_a','arm_ab')
DATA=('pitts-test','msls-val')
METRICS=('dustbin','column_error','effective_clusters','entropy','max_min_load_ratio',
         'active_clusters_1pct_uniform','winning_clusters','conditional_patch_entropy','cluster_cosine')

def read(p):return json.loads(p.read_text())
def write(p,value):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def status(phase,**extra):write(OUT/'status.json',dict(phase=phase,**extra))
def stats(values):
    a=np.asarray(values,np.float64)
    if not len(a):return dict(n=0,mean=None,median=None,std=None,min=None,max=None)
    return dict(n=len(a),mean=float(a.mean()),median=float(np.median(a)),std=float(a.std()),min=float(a.min()),max=float(a.max()))

def dataset(name):
    transform=T.Compose([T.ToTensor(),T.Resize((322,322),interpolation=T.InterpolationMode.BICUBIC,antialias=True),T.Normalize((.485,.456,.406),(.229,.224,.225))])
    cls=MapillarySLSDataset if name=='msls-val' else PittsburghDataset
    d=cls(ROOT/'datasets'/('msls-val' if name=='msls-val' else 'pitts30k-test'),transform)
    assert d.num_queries==(740 if name=='msls-val' else 6816)
    assert len(d.ground_truth)==d.num_queries
    assert all(len(gt)>0 and np.asarray(gt).min()>=0 and np.asarray(gt).max()<d.num_references for gt in d.ground_truth)
    return d

@torch.inference_mode()
def ot_metrics(scores,dust_bin,z):
    scores=scores.flatten(2)
    p=log_optimal_transport(scores,dust_bin,3).exp()
    column_error=(p.sum(1)-1).abs().amax(1)
    # Returned OT columns already sum to1. Normalize only residual rounding
    # error so reported values are actual per-patch assignment probabilities.
    p=p/p.sum(1,keepdim=True).clamp_min(1e-30)
    dust=p[:,-1].mean(1)
    local=p[:,:64]
    load=local.sum(2)
    distribution=load/load.sum(1,keepdim=True).clamp_min(1e-30)
    entropy=-(distribution*distribution.clamp_min(1e-30).log()).sum(1)
    active=(load>=.01*load.mean(1,keepdim=True)).sum(1)
    conditional=local/local.sum(1,keepdim=True).clamp_min(1e-30)
    conditional_entropy=-(conditional*conditional.clamp_min(1e-30).log()).sum(1).mean(1)
    winners=conditional.argmax(1)
    win_count=torch.stack([row.unique().numel()*torch.ones((),device=z.device) for row in winners])
    # SALAD flattens (cluster_dim128,num_clusters64), NOT (64,128).
    clusters=F.normalize(z[:,256:].reshape(-1,128,64).transpose(1,2),dim=2)
    gram=clusters@clusters.transpose(1,2)
    off_diagonal=(gram.sum((1,2))-gram.diagonal(dim1=1,dim2=2).sum(1))/(64*63)
    vals=(dust,column_error,entropy.exp(),entropy,load.amax(1)/load.amin(1).clamp_min(1e-30),active,win_count,conditional_entropy,off_diagonal)
    return {k:v.float().cpu().numpy() for k,v in zip(METRICS,vals)}

@torch.inference_mode()
def infer(name,d,backbone,models):
    folder=OUT/name;folder.mkdir(exist_ok=True)
    if (folder/'inference_complete.json').exists():return
    n=len(d);nr=d.num_references;nq=d.num_queries
    cursor=read(folder/'resume_cursor.json')['next_image'] if (folder/'resume_cursor.json').exists() else 0
    values={a:np.lib.format.open_memmap(folder/(a+'_descriptors.npy'),mode='r+' if cursor else 'w+',dtype=np.float32,shape=(n,8448)) for a in ARMS}
    mechanisms={a:{k:np.full(nq,np.nan,np.float32) for k in METRICS} for a in ARMS}
    captures={}
    handles=[]
    for arm,model in models.items():
        def hook(module,args,output,arm=arm):captures[arm]=output.detach()
        handles.append(model.salad.score.register_forward_hook(hook))
    tick=time.monotonic()
    subset=torch.utils.data.Subset(d,list(range(cursor,n))) if cursor else d
    for batch,(images,ids) in enumerate(DataLoader(subset,batch_size=8,num_workers=4,pin_memory=True)):
        ids=ids.numpy();features=v1.extract(backbone,images.cuda(non_blocking=True))
        mask=ids>=nr
        for arm,model in models.items():
            z=F.normalize(model.aggregate(*features).float(),dim=1)
            assert z.shape==(len(ids),8448) and torch.isfinite(z).all()
            values[arm][ids]=z.cpu().numpy()
            if mask.any():
                q=ids[mask]-nr
                keep=torch.from_numpy(mask).to(z.device)
                current=ot_metrics(captures[arm][keep],model.salad.dust_bin,z[keep])
                for key,val in current.items():mechanisms[arm][key][q]=val
        if batch%100==0:
            print('INFER',name,int(ids[-1])+1,n,'seconds',round(time.monotonic()-tick,1),flush=True)
            status('inference',dataset=name,images_done=int(ids[-1])+1,images_total=n,elapsed=time.monotonic()-tick)
    for h in handles:h.remove()
    for arm in ARMS:
        values[arm].flush()
        assert all(np.isfinite(v).all() for v in mechanisms[arm].values())
        np.savez_compressed(folder/(arm+'_mechanisms.npz'),**mechanisms[arm])
    write(folder/'inference_complete.json',dict(images=n,queries=nq,references=nr,precision='fp32',backbone_shared_once=True,seconds=time.monotonic()-tick))

@torch.inference_mode()
def retrieval(name,d,arm):
    folder=OUT/name;target=folder/(arm+'_retrieval.npz')
    if target.exists():return
    bank=np.load(folder/(arm+'_descriptors.npy'),mmap_mode='r')
    nr,nq=d.num_references,d.num_queries
    saved={};ratios=np.empty(len(bank),np.float32)
    for start in range(0,len(bank),256):
        z=np.asarray(bank[start:start+256]);ratios[start:start+len(z)]=np.linalg.norm(z[:,:256],axis=1)/np.linalg.norm(z[:,256:],axis=1).clip(1e-30)
    np.save(folder/(arm+'_branch_norm_ratios.npy'),ratios)
    for branch,lo,hi in (('full',0,8448),('t',0,256),('f',256,8448)):
        gallery=torch.from_numpy(np.array(bank[:nr,lo:hi],copy=True)).cuda()
        if branch!='full':gallery=F.normalize(gallery,dim=1)
        predictions=[];hits=[];ranks=[];margins=[];best_pos_ids=[];best_neg_ids=[];tops=[]
        for start in range(0,nq,32):
            count=min(32,nq-start)
            query=torch.from_numpy(np.array(bank[nr+start:nr+start+count,lo:hi],copy=True)).cuda()
            if branch!='full':query=F.normalize(query,dim=1)
            scores=torch.empty((count,nr),device='cuda',dtype=torch.float32)
            # Match historical query32/gallery512 GEMM and top20 update order.
            running_scores=scores.new_full((count,20),-torch.inf)
            running_ids=torch.zeros((count,20),device='cuda',dtype=torch.long)
            for offset in range(0,nr,512):
                sim=query@gallery[offset:offset+512].T
                scores[:,offset:offset+sim.shape[1]]=sim
                val,ids=sim.topk(min(20,sim.shape[1]))
                running_scores,selection=torch.cat((running_scores,val),1).topk(20)
                running_ids=torch.cat((running_ids,ids+offset),1).gather(1,selection)
            top=running_ids.cpu().numpy();pred=top[:,0]
            truth=d.ground_truth[start:start+count]
            hit=np.array([np.isin(p,gt) for p,gt in zip(pred,truth)],dtype=bool)
            predictions.extend(pred.tolist());hits.extend(hit.tolist())
            if branch=='full':
                tops.extend(top.tolist())
                for row,gt in enumerate(truth):
                    gt=torch.as_tensor(np.asarray(gt),dtype=torch.long,device='cuda')
                    positive_scores=scores[row,gt]
                    best=positive_scores.max()
                    best_id=gt[positive_scores==best].min()
                    negative=scores[row].clone();negative[gt]=-torch.inf
                    neg_score,neg_id=negative.max(0)
                    # Beyond top20 use deterministic ascending gallery-ID ties.
                    rank=1+int((scores[row]>best).sum())+int(((scores[row]==best)&(torch.arange(nr,device='cuda')<best_id)).sum())
                    positions=np.flatnonzero(np.isin(top[row],gt.cpu().numpy()))
                    if len(positions):rank=int(positions[0])+1
                    else:rank=max(rank,21)
                    ranks.append(rank);margins.append(float(best-neg_score))
                    best_pos_ids.append(int(best_id));best_neg_ids.append(int(neg_id))
            if start%1024==0:
                print('RETRIEVE',name,arm,branch,start,nq,flush=True)
                status('retrieval',dataset=name,arm=arm,branch=branch,queries_done=start,queries_total=nq)
        saved[branch+'_pred']=np.asarray(predictions,np.int64);saved[branch+'_hit']=np.asarray(hits,bool)
        if branch=='full':
            saved.update(first_positive_rank=np.asarray(ranks,np.int64),margin=np.asarray(margins,np.float32),
                best_pos_id=np.asarray(best_pos_ids,np.int64),top1_neg_id=np.asarray(best_neg_ids,np.int64),top20=np.asarray(tops,np.int64))
        del gallery;torch.cuda.empty_cache()
    with np.load(EXPERIMENT/arm/(name+'_322.npz')) as old:
        expected=old['hits'][:,0].copy()
        saved['historical_hit']=expected
        discrepancy=int((expected!=saved['full_hit']).sum())
    write(folder/(arm+'_consistency.json'),dict(historical_R1=int(expected.sum()),inferred_R1=int(saved['full_hit'].sum()),query_hit_discrepancies=discrepancy))
    assert discrepancy==0,(name,arm,'FP32 historical query-hit mismatch',discrepancy)
    np.savez_compressed(target,**saved)

def flips(x,y):return dict(wins=int((~x&y).sum()),losses=int((x&~y).sum()))

def summarize(name,d):
    folder=OUT/name
    r={};m={}
    for arm in ARMS:
        with np.load(folder/(arm+'_retrieval.npz')) as z:r[arm]={k:z[k].copy() for k in z.files}
        with np.load(folder/(arm+'_mechanisms.npz')) as z:m[arm]={k:z[k].copy() for k in z.files}
    base,ab=r['arm_base'],r['arm_ab']
    wrong=~ab['full_hit'];repaired=~base['full_hit']&ab['full_hit'];damaged=base['full_hit']&~ab['full_hit']
    bins={}
    for label,low,high in (('Rank2-5',2,5),('Rank6-10',6,10),('Rank11-20',11,20),('Rank>20',21,d.num_references)):
        count=int((wrong&(ab['first_positive_rank']>=low)&(ab['first_positive_rank']<=high)).sum())
        bins[label]=dict(count=count,percent_of_R1_errors=count/int(wrong.sum())*100)
    assert sum(v['count'] for v in bins.values())==int(wrong.sum())
    result=dict(queries=d.num_queries,AB_errors=int(wrong.sum()),rank_bins=bins,
        flips=flips(base['full_hit'],ab['full_hit']),repair_margin=stats(ab['margin'][repaired]),damage_margin=stats(ab['margin'][damaged]),models={},cases={})
    for arm in ARMS:
        correct=r[arm]['full_hit'];metrics={k:stats(v) for k,v in m[arm].items()}
        metrics['dustbin_correct']=stats(m[arm]['dustbin'][correct]);metrics['dustbin_wrong']=stats(m[arm]['dustbin'][~correct])
        metrics['dustbin_wrong_minus_correct']=float(np.mean(m[arm]['dustbin'][~correct],dtype=np.float64)-np.mean(m[arm]['dustbin'][correct],dtype=np.float64))
        ratio=np.load(folder/(arm+'_branch_norm_ratios.npy'))
        result['models'][arm]=dict(R1={branch:dict(count=int(r[arm][branch+'_hit'].sum()),percent=float(r[arm][branch+'_hit'].mean()*100)) for branch in ('full','t','f')},
            norm_ratio_all=stats(ratio),norm_ratio_queries=stats(ratio[d.num_references:]),OT=metrics,
            full_errors_also_wrong_in_f=int((~correct&~r[arm]['f_hit']).sum()),
            f_to_full=flips(r[arm]['f_hit'],r[arm]['full_hit']))
    groups={'AB_wrong_Rank2-5':np.flatnonzero(wrong&(ab['first_positive_rank']>=2)&(ab['first_positive_rank']<=5)),
        'base_correct_AB_wrong':np.flatnonzero(damaged)}
    for group,ids in groups.items():
        rng=np.random.default_rng(42)
        selected=np.sort(rng.choice(ids,min(10,len(ids)),replace=False))
        result['cases'][group]=[dict(query_idx=int(i),dataset_image_idx=int(d.num_references+i),query_path=str(d.qImages[i]),
            first_positive_rank=int(ab['first_positive_rank'][i]),margin=float(ab['margin'][i]),
            f_only_hit=bool(ab['f_hit'][i]),t_only_hit=bool(ab['t_hit'][i]),dustbin=float(m['arm_ab']['dustbin'][i]),
            best_pos_id=int(ab['best_pos_id'][i]),top1_neg_id=int(ab['top1_neg_id'][i])) for i in selected]
    write(folder/'summary.json',result)
    return result

def render(summaries):
    lines=['# v1 最终权重错例与 SALAD 内部机制诊断','',
        '仅加载 arm_base/arm_a/arm_ab 的 final.pt，冻结所有参数并在 inference_mode 下推理；无训练、无优化器、无反向传播、无文件或权重哈希。仅 Pitts30k-test 与 MSLS-val，322×322、FP32、原评测预处理，复用同一冻结 Meta 骨干前向供三头读取。',
        '正样本严格采用数据集随附 *_gt_25m.npy。query_idx 为查询列表的0起始索引，图库ID为参考列表0起始索引。间隔为全图库 best-positive cosine 减去所有非25m正样本中最大 cosine；不是只在top20内找正样本。前20排名沿用历史topk计算顺序，20之后全图库同分按图库ID升序处理。两组案例各按seed42均匀无放回抽10条，再按query_idx排序，允许组间重叠，无人工挑选或视觉语义归因。','',
        '## 定义与结构约束','',
        'SALAD 按 [t256, f8192] 拼接。t先独立L2归一化；f的64个128维聚类各自独立L2归一化，随后整体L2。因此非退化情况下 ||t||/||f|| 理论恒为1/8=.125，余弦相似度为 (cos(tq,td)+64*cos(fq,fd))/65；范数比本身不是学习出的分支重要性。',
        '322输入产生23×23=529个patch。OT含64个聚类行和1个共享标量dustbin行。理想Sinkhorn边缘约束指定每聚类负载1、dustbin总负载529−64=465、每patch列质量1；理论平均dustbin为465/529=87.9017%。实际仅迭代3次，仍报告偏离。这是软分配质量比例，不是同等比例的patch被硬删除，更不是动态像素比例。正确/错误查询均值差按各模型自身完整描述子的R@1划分。',
        '聚类负载 q_k 为非dustbin质量按64聚类归一化后的分布；熵为−sum(q log q)，单位nat；有效聚类数=exp(熵)，均匀上限64；活跃计数定义负载≥均匀负载的1%。max/min为同一查询内聚类负载比。这些量受边缘约束，均匀负载不能单独排除聚类表征冗余。额外报告每patch条件聚类熵、成为patch最大非dustbin分配的聚类数，以及64个聚类向量平均非对角余弦，以区分质量均匀与表征冗余。','']
    for name,s in summaries.items():
        lines += ['## '+name,'',f"AB错例总数：{s['AB_errors']}/{s['queries']}。三模型推理命中逐查询与历史结果完全一致。",'',
            '| 第一个25m正样本排名 | 数量 | 占AB的R@1错例 |','|---|---:|---:|']
        for label,v in s['rank_bins'].items():lines.append(f"| {label} | {v['count']} | {v['percent_of_R1_errors']:.2f}% |")
        lines += ['','| base→AB集合 | 数量 | 间隔均值 | 间隔中位数 |','|---|---:|---:|---:|']
        for title,key in [('新修复','repair_margin'),('新误伤','damage_margin')]:
            v=s[key];lines.append(f"| {title} | {v['n']} | {v['mean']:.6f} | {v['median']:.6f} |")
        lines += ['','| 模型 | 完整R@1 | 仅t R@1 | 仅f R@1 | 范数比均值(所有图) | f→完整 修复/误伤 |','|---|---|---|---|---:|---|']
        for arm,v in s['models'].items():
            cells=[f"{v['R1'][k]['count']} ({v['R1'][k]['percent']:.4f}%)" for k in ('full','t','f')]
            lines.append(f"| {arm} | "+' | '.join(cells)+f" | {v['norm_ratio_all']['mean']:.8f} | {v['f_to_full']['wins']}/{v['f_to_full']['losses']} |")
        lines += ['','| 模型 | Dustbin均值 | 正确查询 | 错例查询 | 错−对(百分点) | 有效聚类数 | 熵(nat) | 最大/最小负载比 | 活跃聚类数 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for arm,v in s['models'].items():
            x=v['OT'];lines.append(f"| {arm} | {100*x['dustbin']['mean']:.5f}% | {100*x['dustbin_correct']['mean']:.5f}% | {100*x['dustbin_wrong']['mean']:.5f}% | {100*x['dustbin_wrong_minus_correct']:.6f} | {x['effective_clusters']['mean']:.5f} | {x['entropy']['mean']:.6f} | {x['max_min_load_ratio']['mean']:.6f} | {x['active_clusters_1pct_uniform']['mean']:.3f} |")
        lines += ['','| 模型 | 每patch条件聚类熵 | 至少赢得1个patch的聚类数 | 聚类向量非对角cos均值 | OT列质量最大误差 |','|---|---:|---:|---:|---:|']
        for arm,v in s['models'].items():
            x=v['OT'];lines.append(f"| {arm} | {x['conditional_patch_entropy']['mean']:.6f} | {x['winning_clusters']['mean']:.3f} | {x['cluster_cosine']['mean']:.6f} | {x['column_error']['max']:.3e} |")
        for group,cases in s['cases'].items():
            lines += ['', '### 案例：'+group,'','| query_idx | 首正排名 | 间隔 | 仅f命中 | 仅t命中 | Dustbin |','|---:|---:|---:|---|---|---:|']
            for v in cases:lines.append(f"| {v['query_idx']} | {v['first_positive_rank']} | {v['margin']:.6f} | {'是' if v['f_only_hit'] else '否'} | {'是' if v['t_only_hit'] else '否'} | {100*v['dustbin']:.5f}% |")
    lines += ['','## 客观摘要','']
    for name,s in summaries.items():
        b=s['rank_bins'];near=b['Rank2-5']['count']+b['Rank6-10']['count']
        ab=s['models']['arm_ab'];effect=ab['f_to_full']
        lines.append(f"- {name}：AB的{near}/{s['AB_errors']}个首位错例的正样本位于前10；{b['Rank>20']['count']}个位于20名之后。仅f命中{ab['R1']['f']['count']}，仅t命中{ab['R1']['t']['count']}；加入全局分支相对仅f修复{effect['wins']}、误伤{effect['losses']}。完整描述子的{s['AB_errors']}个错例中，{ab['full_errors_also_wrong_in_f']}个在仅f读出中也错，不能把这些错误归为全局分支加入造成。这是固定训练权重的读出诊断，不等同于重新训练去掉分支的消融。")
        x=ab['OT']
        lines.append(f"- {name}：AB查询的dustbin平均{100*x['dustbin']['mean']:.5f}%，正确/错误查询分别为{100*x['dustbin_correct']['mean']:.5f}%/{100*x['dustbin_wrong']['mean']:.5f}%，错例均值减正确均值为{100*x['dustbin_wrong_minus_correct']:.6f}个百分点。有效负载聚类数均值{x['effective_clusters']['mean']:.4f}/64，聚类向量平均非对角余弦{x['cluster_cosine']['mean']:.6f}，未见聚类质量明显集中到少数聚类的证据；这些指标不能单独作动态区域过滤或语义塌缩的因果解释。")
    lines += ['', 'dustbin均值与聚类负载受上述OT结构约束；不能据其均匀性直接宣称存在或不存在语义塌缩。所有案例仅列真实数值，未用未经验证的动态物体、遮挡或场景类别解释错误。完整逐查询排名、间隔、机制指标及一致性记录位于 error_diagnosis/；没有根据这些公开集结果启动新训练。']
    (EXPERIMENT/'error_diagnosis.md').write_text('\n'.join(lines)+'\n',encoding='utf8')

def main():
    os.chdir(ROOT);OUT.mkdir(exist_ok=True)
    lock=open('/tmp/chapter3_GPU-cd291413-f70e-b165-c6c4-7ba4eb739b3a.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(2);torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.mha.set_fastpath_enabled(False);torch.backends.cudnn.benchmark=False
    write(OUT/'contract.json',dict(training=False,hashes=False,precision='fp32',resolution=322,datasets=DATA,arms=ARMS,ground_truth='provided gt_25m',batch=8,case_seed=42))
    try:
        status('loading_final_weights');backbone=v1.load_backbone(ROOT,OUT)
        models={}
        for arm in ARMS:
            model=v1.FrozenDinoSalad(arm,backbone).cuda()
            model.load_state_dict(torch.load(EXPERIMENT/arm/'final.pt',map_location='cuda',weights_only=True),strict=True)
            models[arm]=model.requires_grad_(False).eval()
        summaries={}
        for name in DATA:
            d=dataset(name);status('inference',dataset=name);infer(name,d,backbone,models)
            for arm in ARMS:retrieval(name,d,arm)
            summaries[name]=summarize(name,d)
        assert all(p.grad is None and not p.requires_grad for p in backbone.parameters())
        assert all(p.grad is None and not p.requires_grad for m in models.values() for p in m.parameters())
        render(summaries);write(OUT/'summary.json',summaries);status('complete')
        print('DIAGNOSIS_COMPLETE',str(EXPERIMENT/'error_diagnosis.md'),flush=True)
    except Exception as e:
        import traceback
        write(OUT/'failure.json',dict(error=str(e),traceback=traceback.format_exc()));status('failed');raise

if __name__=='__main__':main()
