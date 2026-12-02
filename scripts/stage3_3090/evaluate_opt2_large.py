"""Run option-2 Tokyo24/7 and Pitts250k and build the six-benchmark table.

Start from the local MyVPR research checkout, or set MYVPR_ROOT.
This launcher needs the matching local dataset and experiment artifacts.
GPU evaluation uses the aligned Pillow build on PYTHONPATH.
Place read-only 4090 prediction files in archive_4090 under the output path.
"""
from pathlib import Path
import fcntl, gc, json, os, sys, time
import numpy as np
import psutil
import torch
from PIL import Image, features
from scipy.stats import binomtest
from torch.utils.data import DataLoader, Dataset

root=Path(os.environ.get('MYVPR_ROOT', Path.cwd())).resolve()
logs=root/'logs'
out=logs/'stage3_opt2_large_3090'
out=Path(os.environ.get('MYVPR_OUTPUT',out)).resolve()
out.mkdir(parents=True,exist_ok=True)
previous=logs/'stage3_extra_benchmarks_3090'
large=previous/'large_benchmarks'
sped=logs/'stage3_opt2_sped_3090'
nord=logs/'stage3_nordland_tolerance_3090'
export=sped/'export_for_3090'
package=logs/'imported_4090_eval'
sys.path[:0]=[str(export),str(package)]
from ch3_inference.inference import fp32_settings,load_frontend,preprocess_image
from opt2_inference import load_head,MODELS

source_dirs={"Base_FP16":"salad_fp16_diag_v1/baseline_preds","arm2_scdn":"salad_fp16_innov1_v2/arm2_scdn/preds","s25_scdn_bcd":"salad_fp16_innov1_v2_stage25/s25_scdn_bcd/preds","Ch3_Final":"salad_fp16_innov1_v2_stage25_scdn_dicw/s25_scdn_bcd_dicw/preds","R2_c3":"stage3_unified_v1/R2_c3/preds","R3_base":"stage3_unified_v1/R3_base/preds","R3_c3":"stage3_unified_v1/R3_c3/preds","R3_res_flow":"stage3_refine_v1/R3_res_flow/preds","R3_res_scale_flow":"stage3_refine_v1/R3_res_scale_flow/preds","R3_scale_flow":"stage3_scale_flow_v1/R3_scale_flow/preds","R3_res_scale_flow_base":"stage3_opt2_wrapup/R3_res_scale_flow_base/preds"}
old=list(source_dirs)[:7]
new=['R3_res_scale_flow','R3_res_scale_flow_base','R3_res_flow','R3_scale_flow']
models=old+new
controls=['Base_FP16','Ch3_Final','R2_c3','R3_base','R3_c3']
ks=(1,5,10)
parents={n:MODELS[n][0] for n in new}
old_parents={'R3_base':'Base_FP16','R3_c3':'Ch3_Final','R2_c3':'Ch3_Final'}
tokens=529

def log(*v):print(time.strftime('%H:%M:%S'),*v,flush=True)
def json_save(path,value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')
    tmp.replace(path)
def rows_to_hits(top,truth):
    member=np.asarray([np.isin(row,gt) for row,gt in zip(top,truth)])
    return np.stack([member[:,:k].any(1) for k in ks],axis=1)
def pairs(a,b):
    r=[]
    for i,k in enumerate(ks):
        win=int(np.sum(~a[:,i]&b[:,i]));lose=int(np.sum(a[:,i]&~b[:,i]))
        r.append(dict(k=k,wins=win,losses=lose,net=win-lose,p=binomtest(win,win+lose,.5,alternative='two-sided').pvalue if win+lose else 1.))
    return r

class Images(Dataset):
    def __init__(self,paths):self.paths=paths
    def __len__(self):return len(self.paths)
    def __getitem__(self,i):
        with Image.open(self.paths[i]) as im:return preprocess_image(im)[0]

def historical_hits(path,truth=None):
    with np.load(path) as a:
        top=a['top20_indices']
        h=a['hits'] if 'hits' in a.files else np.stack([a[f'hit_at_{k}'] for k in ks],axis=1)
        np.testing.assert_array_equal(a['query_indices'],np.arange(len(h)))
        if truth is None:
            i=a['gt_indices'];o=a['gt_offsets']
            truth=[i[l:r] for l,r in zip(o[:-1],o[1:])]
        np.testing.assert_array_equal(h,rows_to_hits(top,truth))
    return h,top

def manifest_data(ds):
    folder=large/ds
    data=json.loads((folder/'prepared.json').read_text())
    with np.load(folder/'truth.npz') as a:
        i=a['indices'];o=a['offsets']
    truth=[i[l:r] for l,r in zip(o[:-1],o[1:])]
    expected=(75984,315) if ds=='tokyo247' else (83952,8280)
    assert (len(data['refs']),len(data['queries']))==expected and len(truth)==expected[1]
    return data,truth

@torch.inference_mode()
def run_front(ds,dest,data,truth,front,top,arms,entries):
    waiting=[a for a in arms if not (dest/(a+'.json')).is_file()]
    if not waiting:return
    start=time.monotonic()
    unique=np.unique(top)
    mapped=np.searchsorted(unique,top)
    assert np.array_equal(unique[mapped],top)
    paths=[data['refs'][i] for i in unique]+data['queries']
    required=len(paths)*tokens*(128*4*len(waiting)+4)
    assert psutil.virtual_memory().available>required+8*2**30,('Insufficient host RAM for shared projected features',required)
    log(ds,front,'local image count',len(paths),'unique refs',len(unique),'projected bank GiB',round(required/2**30,2))
    model=load_frontend(front,Path.home()/'.cache/torch/hub/facebookresearch_dinov2_main')
    heads={}
    for n in waiting:
        e=entries[n]
        assert e['frontend']==front==e['pca_frontend']==MODELS[n][0]
        assert (export/e['weight']).stat().st_size==e['bytes']
        heads[n]=load_head(n,package/'weights_stage2'/e['pca_suggested_filename'])
    bank={n:torch.empty((len(paths),tokens,128),dtype=torch.float32) for n in waiting}
    priors=torch.empty((len(paths),tokens),dtype=torch.float32)
    stream=DataLoader(Images(paths),batch_size=32,shuffle=False,num_workers=4,pin_memory=True,prefetch_factor=1)
    done=0
    with torch.autocast('cuda',enabled=False):
        for images in stream:
            patch,prior=model.extract_stage2_inputs(images)
            assert patch.dtype==torch.float16 and prior.dtype==torch.float32
            end=done+len(images)
            priors[done:end]=prior.cpu()
            for name,head in heads.items():bank[name][done:end]=head.embed(patch).cpu()
            done=end
            if done%1600==0:log(ds,front,'local extraction',done,len(paths))
        assert done==len(paths)
        del patch,prior,model,stream
        gc.collect()
        torch.cuda.empty_cache()
        extraction=time.monotonic()-start
        log(ds,front,'local ready',done,round(extraction,2))
        for n,head in heads.items():
            start_score=time.monotonic()
            nref=len(unique)
            desc=bank.pop(n)
            scores=np.empty(top.shape,np.float32)
            for j in range(0,len(top),2):
                c=mapped[j:j+2]
                q=desc[nref+j:nref+j+len(c)].cuda().repeat_interleave(20,dim=0)
                r=desc[c.ravel()].cuda()
                wq=priors[nref+j:nref+j+len(c)].cuda().repeat_interleave(20,dim=0)
                wr=priors[c.ravel()].cuda()
                scores[j:j+len(c)]=head.score(q,r,wq,wr,(23,23)).reshape(len(c),20).cpu().numpy()
                if j%1000==0:log(ds,n,'scoring',j,len(top))
            del desc,q,r,wq,wr
            assert np.isfinite(scores).all()
            perm=np.argsort(-scores,axis=1,kind='stable')
            ids=np.take_along_axis(top,perm,axis=1)
            np.testing.assert_array_equal(np.sort(ids,axis=1),np.sort(top,axis=1))
            hits=rows_to_hits(ids,truth)
            tmp=dest/(n+'.tmp.npz')
            np.savez_compressed(tmp,top20_indices=ids,top20_scores=np.take_along_axis(scores,perm,axis=1),
                candidate_indices=top,candidate_scores=scores,query_indices=np.arange(len(top)),hits=hits)
            tmp.replace(dest/(n+'.npz'))
            json_save(dest/(n+'.json'),dict(frontend=front,counts=hits.sum(0).tolist(),unique_candidate_references=nref,
                queries=len(top),shared_extract_seconds=extraction,head_score_seconds=time.monotonic()-start_score,
                pca=entries[n]['pca_suggested_filename']))
            log(ds,n,'complete',hits.sum(0).tolist())
    del priors,heads
    gc.collect()
    torch.cuda.empty_cache()

def collect_other():
    result={}
    for ds in ['pitts30k-test','msls-val']:
        folder=out/'archive_4090'
        example=folder/source_dirs['Base_FP16']/(ds+'.npz')
        with np.load(example) as a:
            offsets=a['gt_offsets'];i=a['gt_indices']
        truth=[i[l:r] for l,r in zip(offsets[:-1],offsets[1:])]
        per={}
        for n in models:
            path=folder/source_dirs[n]/(ds+'.npz')
            with np.load(path) as a:
                np.testing.assert_array_equal(a['gt_offsets'],offsets)
                np.testing.assert_array_equal(a['gt_indices'],i)
            per[n]=historical_hits(path,truth)[0].sum(0).tolist()
        result[ds]=dict(queries=len(truth),counts=per,source='RTX 4090 archived predictions. Official 25 m GT.')
    data=json.loads((nord/'metrics.json').read_text())
    result['nordland-salad']=dict(queries=2760,counts={n:data['counts']['A'][n][0] for n in models},
        source='RTX 4090 archived predictions; independently rescored on RTX 3090 against the official ±1-frame Nordland-SALAD GT.')
    dm=previous/'sped/metadata'
    truth=np.load(dm/'SPED_gt.npy',allow_pickle=True)
    per={}
    for n in models:
        f=previous/'sped' if n in old else sped
        per[n]=historical_hits(f/(n+'.npz'),truth)[0].sum(0).tolist()
    result['sped']=dict(queries=607,counts=per,source='RTX 3090 archived SPED results. Official SALAD GT.')
    return result

def build_report(evaluated,other,stats,runtime):
    lines=['# Option 2 Tokyo24/7 and Pitts250k-test','',
           'The two new tests were run on RTX 3090 using archived exact CPU FAISS Top-20 candidates. Stage-1 global descriptors and search were reused. For each dataset and frontend, one deduplicated local extraction supplied every corresponding head. Unwhitened PCA artifacts and the four RTX 4090 exported heads were read only. No training, hash checks or score fusion. The projected FP32 banks were held in RAM and released after scoring.','',
           f'Aligned Pillow {Image.__version__}, libjpeg-turbo {features.version_feature("libjpeg_turbo")}. 322×322 FP32 evaluation, bilinear antialias, autocast and TF32 disabled. Unit patch features were rounded to FP16 before FP32 projection. Candidate and ranking checks were verified for every query.','']
    for ds,d in evaluated.items():
        q=d['queries']
        lines+=[f'## {ds}','',f'{d["references"]} references and {q} queries. {d["protocol"]}.',
          'Pitts250k-test SALAD paper R@1 reference = 95.1%.' if ds=='pitts250k-test' else 'Additional NetVLAD v2 benchmark.',
          '', '| Model | R@1 | R@5 | R@10 | Δ hits vs Base_FP16 (1/5/10) | Δ hits vs Ch3_Final (1/5/10) | Δ hits vs R3_c3 (1/5/10) |',
          '|---|---:|---:|---:|---:|---:|---:|']
        for n in models:
            v=d['counts'][n]
            recalls=[f'{i}/{q} ({100*i/q:.4f}%)' for i in v]
            deltas=[' / '.join(f'{a-b:+d}' for a,b in zip(v,d['counts'][r])) for r in ['Base_FP16','Ch3_Final','R3_c3']]
            lines.append('| '+' | '.join([n]+recalls+deltas)+' |')
        lines+=['','### Exact paired McNemar tests','', 'Two-sided exact binomial p-values, without multiple-comparison correction. Wins and losses refer to right-hand model gains and losses. The base-versus-Ch3 residual-scale contrast changes both the frontend/PCA and its corresponding trained head.','',
         '| Contrast | Rank | Wins | Losses | Net | p |','|---|---:|---:|---:|---:|---:|']
        for label,rows in stats[ds].items():
            for r in rows:lines.append(f'| {label} | {r["k"]} | {r["wins"]} | {r["losses"]} | {r["net"]:+d} | {r["p"]:.9g} |')
        lines+=['','### Local extraction and scoring','']
        for n,v in d['new_runs'].items():
            lines.append(f'- {n}: {v["unique_candidate_references"]} unique references, {q} queries, shared frontend extraction {v["shared_extract_seconds"]:.1f} s, scoring {v["head_score_seconds"]:.1f} s.')
        lines.append('')
    all_data=other|evaluated
    ds_order=['pitts30k-test','msls-val','nordland-salad','sped','tokyo247','pitts250k-test']
    lines+=['## Six-benchmark, 11-model comparison','','Each cell is R@1 / R@5 / R@10 in percent.','',
        '| Model | '+' | '.join(ds_order)+' |','|---|'+'---:|'*6]
    for n in models:
        cells=[]
        for ds in ds_order:
            d=all_data[ds]
            cells.append(' / '.join(f'{100*v/d["queries"]:.2f}' for v in d['counts'][n]))
        lines.append('| '+' | '.join([n]+cells)+' |')
    lines+=['','Sources for the four previously completed datasets:','']
    for ds,d in other.items():lines.append(f'- {ds}: {d["source"]}')
    lines+=['',f'Wall time of current run: {runtime:.1f} s. Peak PyTorch allocation: {torch.cuda.max_memory_allocated()/2**20:.1f} MiB.']
    (out/'opt2_large_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    json_save(out/'six_benchmark_metrics.json',all_data)

def main():
    with (out/'pipeline.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        start=time.monotonic()
        assert features.check_feature('libjpeg_turbo') and Path(Image.__file__).resolve().is_relative_to(previous/'aligned_pillow')
        fp32_settings()
        torch.set_num_threads(4)
        free,total=torch.cuda.mem_get_info()
        assert free>=5*2**30,free
        torch.cuda.set_per_process_memory_fraction(4*2**30/total)
        manifest=json.loads((export/'manifest.json').read_text())
        assert manifest['fp32'] and manifest['resolution']==[322,322] and manifest['candidates']==20
        entries={v['name']:v for v in manifest['models']}
        assert set(entries)==set(new)
        other=collect_other()
        log('six-benchmark historical rows verified')
        evaluated={};stats={}
        for ds in ['tokyo247','pitts250k-test']:
            dest=out/ds
            dest.mkdir(exist_ok=True)
            data,truth=manifest_data(ds)
            hits={};top={}
            for n in old:
                hits[n],top[n]=historical_hits(large/ds/(n+'.npz'),truth)
            for n,f in old_parents.items():np.testing.assert_array_equal(np.sort(top[n],1),np.sort(top[f],1))
            for f in ['Ch3_Final','Base_FP16']:
                run_front(ds,dest,data,truth,f,top[f],[n for n in new if parents[n]==f],entries)
            for n in new:
                hits[n],top[n]=historical_hits(dest/(n+'.npz'),truth)
                f=parents[n]
                np.testing.assert_array_equal(np.sort(top[n],1),np.sort(top[f],1))
                with np.load(dest/(n+'.npz')) as a:np.testing.assert_array_equal(a['candidate_indices'],top[f])
            contrast=[(a,b) for b in new for a in controls]+[('R3_res_scale_flow_base','R3_res_scale_flow')]
            stats[ds]={a+' → '+b:pairs(hits[a],hits[b]) for a,b in contrast}
            json_save(dest/'paired.json',stats[ds])
            evaluated[ds]=dict(queries=len(truth),references=len(data['refs']),protocol=data['gt_protocol'],
                counts={n:hits[n].sum(0).tolist() for n in models},
                new_runs={n:json.loads((dest/(n+'.json')).read_text()) for n in new})
            json_save(dest/'summary.json',evaluated[ds])
            log(ds,'complete and verified')
        build_report(evaluated,other,stats,time.monotonic()-start)
        json_save(out/'complete.json',dict(new_predictions=8,exact_tests=126,full_table_models=11,full_table_datasets=6,
            no_training=True,no_hash_verification=True,no_stage1_global_recompute=True))
        log('ALL_COMPLETE')

if __name__=='__main__':main()
