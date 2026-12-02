"""Run the four archived option-2 heads on official SPED.

Start from the local MyVPR research checkout, or set MYVPR_ROOT.
This launcher needs the matching local dataset and experiment artifacts.
GPU evaluation uses the aligned Pillow build on PYTHONPATH.
"""
from pathlib import Path
import json, os, sys, time, fcntl, gc
import numpy as np
import torch
from scipy.stats import binomtest
from PIL import Image, features
from torch.utils.data import Dataset, DataLoader

repo=Path(os.environ.get('MYVPR_ROOT', Path.cwd())).resolve()
out=repo/'logs/stage3_opt2_sped_3090'
history=repo/'logs/stage3_extra_benchmarks_3090'
package=repo/'logs/imported_4090_eval'
out=Path(os.environ.get('MYVPR_OUTPUT',out)).resolve()
export=repo/'logs/stage3_opt2_sped_3090/export_for_3090'
out.mkdir(parents=True,exist_ok=True)
sys.path[:0]=[str(export),str(package)]
from ch3_inference.inference import load_frontend, preprocess_image, fp32_settings
from opt2_inference import load_head, MODELS

old_names=['Base_FP16','arm2_scdn','s25_scdn_bcd','Ch3_Final','R3_base','R2_c3','R3_c3']
controls=['Base_FP16','Ch3_Final','R2_c3','R3_base','R3_c3']
ranks=(1,5,10)

def write(name,obj):
    target=out/name
    tmp=target.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2)+'\n')
    tmp.replace(target)

def log(*args): print(time.strftime('%H:%M:%S'),*args,flush=True)

class Images(Dataset):
    def __init__(self, paths): self.paths=paths
    def __len__(self): return len(self.paths)
    def __getitem__(self,i):
        with Image.open(self.paths[i]) as im:return preprocess_image(im)[0]

def get_hits(top,truth):
    return np.asarray([[np.isin(row[:k],gt).any() for k in ranks] for row,gt in zip(top,truth)],dtype=bool)

@torch.inference_mode()
def evaluate(group,front,coarse,refs,queries,truth):
    tick=time.monotonic()
    assert coarse.shape==(607,20)
    ids=np.unique(coarse)
    mapped=np.searchsorted(ids,coarse)
    assert np.array_equal(ids[mapped],coarse)
    paths=[refs[i] for i in ids]+queries
    model=load_frontend(front,Path.home()/'.cache/torch/hub/facebookresearch_dinov2_main')
    heads={}
    for entry in group:
        name=entry['name']
        assert (export/entry['weight']).stat().st_size==entry['bytes']
        heads[name]=load_head(name,package/'weights_stage2'/entry['pca_suggested_filename'])
    cache={name:torch.empty((len(paths),529,128),dtype=torch.float32) for name in heads}
    prior=torch.empty((len(paths),529),dtype=torch.float32)
    stream=DataLoader(Images(paths),batch_size=32,shuffle=False,num_workers=2,pin_memory=True,prefetch_factor=1)
    start=0
    for x in stream:
        patch,p=model.extract_stage2_inputs(x)
        assert patch.dtype==torch.float16 and p.dtype==torch.float32
        end=start+len(x)
        prior[start:end]=p.cpu()
        for name,head in heads.items():cache[name][start:end]=head.embed(patch).cpu()
        start=end
    assert start==len(paths)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    extraction=time.monotonic()-tick
    log(front,'local features ready',len(ids),len(queries),f'{extraction:.1f}s')
    result={}
    for name,head in heads.items():
        t=time.monotonic()
        score=np.empty(coarse.shape,dtype=np.float32)
        bank=cache[name]
        for i,candidate in enumerate(mapped):
            q=bank[len(ids)+i:len(ids)+i+1].cuda().expand(20,-1,-1)
            p=prior[len(ids)+i:len(ids)+i+1].cuda().expand(20,-1)
            r=bank[candidate].cuda()
            rp=prior[candidate].cuda()
            score[i]=head.score(q,r,p,rp,(23,23)).cpu().numpy()
        assert np.isfinite(score).all()
        order=np.argsort(-score,axis=1,kind='stable')
        idx=np.take_along_axis(coarse,order,axis=1)
        sorted_scores=np.take_along_axis(score,order,axis=1)
        assert np.array_equal(np.sort(idx,axis=1),np.sort(coarse,axis=1))
        hits=get_hits(idx,truth)
        np.savez_compressed(out/(name+'.npz'),top20_indices=idx,top20_scores=sorted_scores,candidate_indices=coarse,
                            candidate_scores=score,query_indices=np.arange(607),hits=hits,
                            hit_at_1=hits[:,0],hit_at_5=hits[:,1],hit_at_10=hits[:,2])
        result[name]=dict(frontend=front,counts=hits.sum(0).tolist(),unique_candidate_refs=len(ids),score_seconds=time.monotonic()-t,frontend_extract_seconds=extraction)
        log(name,result[name])
    return result

def exact(a,b):
    rows=[]
    for j,k in enumerate(ranks):
        wins=int((~a[:,j]&b[:,j]).sum()); losses=int((a[:,j]&~b[:,j]).sum())
        rows.append(dict(rank=k,wins=wins,losses=losses,net=wins-losses,p=binomtest(wins,wins+losses,.5,alternative='two-sided').pvalue if wins+losses else 1.))
    return rows

def main():
    started=time.monotonic()
    lock=(out/'job.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest=json.loads((export/'manifest.json').read_text())
    entries=manifest['models']
    assert len(entries)==4 and set(MODELS)=={e['name'] for e in entries}
    assert manifest['fp32'] and manifest['resolution']==[322,322] and manifest['candidates']==20
    assert features.check_feature('libjpeg_turbo') and Path(Image.__file__).resolve().is_relative_to(history/'aligned_pillow')
    fp32_settings()
    torch.set_num_threads(2)
    free,total=torch.cuda.mem_get_info()
    assert free>=5*2**30,free
    torch.cuda.set_per_process_memory_fraction(2.5*2**30/total)
    folder=history/'sped'
    img=folder/'images/SPEDTEST'
    md=folder/'metadata'
    refs=[img/str(p) for p in np.load(md/'SPED_dbImages.npy')]
    queries=[img/str(p) for p in np.load(md/'SPED_qImages.npy')]
    truth=np.load(md/'SPED_gt.npy',allow_pickle=True)
    assert len(refs)==len(queries)==len(truth)==607 and all(p.is_file() for p in refs+queries)
    assert all(len(row)>0 and min(row)>=0 and max(row)<607 for row in truth)
    hitmap={}
    candidates={}
    for name in old_names:
        with np.load(folder/(name+'.npz')) as a:
            top=a['top20_indices']; hits=get_hits(top,truth)
            np.testing.assert_array_equal(a['query_indices'],np.arange(607))
            np.testing.assert_array_equal(hits,a['hits'])
            hitmap[name]=hits
            if name in ('Base_FP16','Ch3_Final'):candidates[name]=top
    metrics={}
    for front,pca in [('Base_FP16','pca_base.pt'),('Ch3_Final','pca_c3.pt')]:
        group=[e for e in entries if e['frontend']==front]
        assert all(e['pca_frontend']==front and e['pca_suggested_filename']==pca and MODELS[e['name']][0]==front for e in group)
        metrics.update(evaluate(group,front,candidates[front],refs,queries,truth))
    new=[e['name'] for e in entries]
    for name in new:
        with np.load(out/(name+'.npz')) as a:
            hitmap[name]=a['hits']
            np.testing.assert_array_equal(hitmap[name],get_hits(a['top20_indices'],truth))
            np.testing.assert_array_equal(a['candidate_indices'],candidates[metrics[name]['frontend']])
    comparisons=[(control,new_name) for new_name in new for control in controls]
    comparisons.append(('R3_res_scale_flow_base','R3_res_scale_flow'))
    paired={f'{control} -> {name}':exact(hitmap[control],hitmap[name]) for control,name in comparisons}
    write('paired.json',paired)
    peak=torch.cuda.max_memory_allocated()/2**20
    write('metrics.json',dict(queries=607,references=607,models=metrics,peak_allocated_mib=peak,total_seconds=time.monotonic()-started))
    lines=['# SPED option 2 reranking on RTX 3090','',
           'SPED official SALAD lists and ground truth (607 database images, 607 queries). The seven historical rows were read and their hits were recomputed against the same ground truth. The four new rows use the archived Base_FP16 or Ch3_Final coarse Top-20 from the previous run, the corresponding frozen frontend and unwhitened PCA artifact, and strictly loaded 4090 exported final Stage-2 weights.','',
           f'322×322 FP32 with aligned Pillow ({Image.__version__}, libjpeg-turbo {features.version_feature("libjpeg_turbo")}), bilinear antialias, autocast and TF32 disabled, eval and inference_mode. Unit 768-d patches are rounded to FP16 before the head renormalizes and projects in FP32. Priors remain FP32. Stable pure Stage-2 sorting, no score fusion. No training or hash verification. The concurrent large-benchmark task was left running.','',
           '| Model | R@1 | R@5 | R@10 | Δhits vs Base_FP16 (1/5/10) | Δhits vs own coarse (1/5/10) |',
           '|---|---:|---:|---:|---:|---:|']
    def delta(a,b): return ' / '.join(f'{int(v):+d}' for v in (hitmap[a].sum(0)-hitmap[b].sum(0)))
    historical_parents={'R3_base':'Base_FP16','R2_c3':'Ch3_Final','R3_c3':'Ch3_Final'}
    for n in old_names+new:
        front=metrics[n]['frontend'] if n in metrics else historical_parents.get(n)
        vals=' | '.join(f'{int(c)}/607 ({c/607*100:.4f}%)' for c in hitmap[n].sum(0))
        lines.append(f'| {n} | {vals} | {delta(n,"Base_FP16")} | {delta(n,front) if front else "—"} |')
    lines+=['','## Exact paired McNemar tests','',
            'Two-sided exact binomial test on discordant queries. No multiple-comparison adjustment. Wins and losses refer to changes from the left model to the right model. The final contrast simultaneously changes frontend and its matching trained head/PCA.','',
            '| Contrast | Rank | Wins | Losses | Net | p |','|---|---:|---:|---:|---:|---:|']
    for name,rows in paired.items():
        for r in rows:lines.append(f'| {name} | {r["rank"]} | {r["wins"]} | {r["losses"]} | {r["net"]:+d} | {r["p"]:.10g} |')
    lines+=['','## Artifacts and run details','',
            'Each NPZ stores original and reranked Top-20 indices, corresponding raw Stage-2 scores and per-query Boolean recall flags. All reranked candidate sets were verified unchanged.', '',
            f'Peak PyTorch allocation: {peak:.1f} MiB. Elapsed: {time.monotonic()-started:.1f} s.']
    for n in new:
        r=metrics[n];lines.append(f'- {n}: {r["unique_candidate_refs"]} unique reference images; Stage-2 scoring {r["score_seconds"]:.2f} s.')
    (out/'opt2_sped_report.md').write_text('\n'.join(lines)+'\n')
    write('complete.json',dict(models=new,paired_tests=len(paired)*len(ranks),zero_training=True,zero_hash_checks=True))
    log('COMPLETE',peak)
if __name__=='__main__':main()
