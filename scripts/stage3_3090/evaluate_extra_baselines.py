"""Verify MSLS alignment or evaluate the seven standard models on SPED.

Start from the local MyVPR research checkout, or set MYVPR_ROOT.
This launcher needs the matching local dataset and experiment artifacts.
GPU evaluation uses the aligned Pillow build on PYTHONPATH.
Use positional align, sped or report.
"""
from pathlib import Path
import argparse, gc, json, time, os, sys, fcntl
import numpy as np
import torch
import faiss
from PIL import Image
from scipy.stats import binomtest
from torch.utils.data import DataLoader, Dataset

root=Path(os.environ.get('MYVPR_ROOT', Path.cwd())).resolve()
out=root/'logs/stage3_extra_benchmarks_3090'
package=root/'logs/imported_4090_eval'
sys.path.insert(0,str(package))
from ch3_inference.inference import load_frontend, load_reranker, preprocess_image, fp32_settings
fronts={'Base_FP16':['R3_base'],'arm2_scdn':[],'s25_scdn_bcd':[],'Ch3_Final':['R2_c3','R3_c3']}
parents={h:f for f,heads in fronts.items() for h in heads}
pairs=[('Base_FP16','arm2_scdn'),('arm2_scdn','s25_scdn_bcd'),('s25_scdn_bcd','Ch3_Final'),('Base_FP16','R3_base'),('Ch3_Final','R2_c3'),('Ch3_Final','R3_c3'),('R3_base','R3_c3'),('Base_FP16','R2_c3'),('Base_FP16','R3_c3')]
ks=(1,5,10)
def write(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2)+'\n')
    tmp.replace(path)
def log(*a):print(time.strftime('%H:%M:%S'),*a,flush=True)

class Images(Dataset):
    def __init__(self,paths):self.paths=paths
    def __len__(self):return len(self.paths)
    def __getitem__(self,i):
        with Image.open(self.paths[i]) as im:return preprocess_image(im)[0]

def loader(paths):
    return DataLoader(Images(paths),batch_size=32,num_workers=4,pin_memory=True,shuffle=False,prefetch_factor=1)

def dataset(name):
    if name=='msls-val':
        path=root/'datasets/msls-val'
        p=path
        prefix='msls_val'
        gt_file=p/'msls_val_gt_25m.npy'
    elif name=='sped':
        path=out/'sped'
        p=path/'metadata'
        prefix='SPED'
        gt_file=p/'SPED_gt.npy'
        candidates=list(path.glob('**/SPEDTEST'))
        assert len(candidates)==1,candidates
        path=candidates[0]
    else:raise ValueError(name)
    def resolve(v):return path/str(v).removeprefix('train_val/').lstrip('/')
    refs=[resolve(v) for v in np.load(p/(prefix+'_dbImages.npy'))]
    queries=[resolve(v) for v in np.load(p/(prefix+'_qImages.npy'))]
    truth=np.load(gt_file,allow_pickle=True)
    assert len(queries)==len(truth) and (name!='msls-val' or len(queries)==740)
    truth=[np.asarray(g,dtype=int).reshape(-1) for g in truth]
    assert all(len(g)>0 and g.min()>=0 and g.max()<len(refs) for g in truth)
    missing=[str(x) for x in refs+queries if not x.is_file()]
    assert not missing,(len(missing),missing[:3])
    return refs,queries,truth

def save(folder,name,top,scores,truth,seconds,used=None,original=None):
    h=np.array([[np.isin(row[:k],g).any() for k in ks] for row,g in zip(top,truth)])
    payload=dict(top20_indices=top,top20_scores=scores,hits=h,query_indices=np.arange(len(top)))
    if original is not None:payload.update(candidate_indices=original)
    tmp=folder/(name+'.tmp.npz')
    np.savez_compressed(tmp,**payload)
    tmp.replace(folder/(name+'.npz'))
    write(folder/(name+'.json'),dict(counts=h.sum(0).tolist(),seconds=seconds,unique_candidate_refs=used))
    log(name,h.sum(0).tolist(),seconds)

@torch.inference_mode()
def evaluate(name,only_alignment=False):
    folder=out/name;folder.mkdir(exist_ok=True)
    refs,queries,truth=dataset(name)
    ranges={'Ch3_Final':['R3_c3']} if only_alignment else fronts
    for f,hnames in ranges.items():
        if all((folder/(m+'.json')).is_file() for m in [f]+hnames):continue
        tick=time.monotonic()
        model=load_frontend(f,Path.home()/'.cache/torch/hub/facebookresearch_dinov2_main')
        if not (folder/(f+'.json')).exists():
            index=faiss.IndexFlatL2(8448)
            for j,x in enumerate(loader(refs)):
                index.add(model.extract_global(x).cpu().numpy())
                if (j+1)%80==0:log(name,f,'global references',min((j+1)*32,len(refs)),len(refs))
            q=np.concatenate([model.extract_global(x).cpu().numpy() for x in loader(queries)])
            dist,top=index.search(q,20)
            del index,q
            save(folder,f,top,dist,truth,time.monotonic()-tick)
        else:
            with np.load(folder/(f+'.npz')) as a:top=a['top20_indices']
        outstanding=[h for h in hnames if not (folder/(h+'.json')).exists()]
        if outstanding:
            tick2=time.monotonic()
            heads={h:load_reranker(h) for h in outstanding}
            unique=np.unique(top);mapped=np.searchsorted(unique,top);nr=len(unique)
            paths=[refs[i] for i in unique]+queries
            prior=np.empty((len(paths),529),np.float32)
            # File-backed projected FP32 arrays keep RAM bounded, even for large candidate unions.
            banks={h:np.lib.format.open_memmap(folder/(h+'_scratch.npy'),mode='w+',dtype=np.float32,shape=(len(paths),529,128)) for h in outstanding}
            try:
                pos=0
                for x in loader(paths):
                    patches,w=model.extract_stage2_inputs(x)
                    end=pos+len(x)
                    prior[pos:end]=w.cpu().numpy()
                    for h,head in heads.items():banks[h][pos:end]=head.embed(patches).cpu().numpy()
                    pos=end
                assert pos==len(paths)
                log(name,f,'unique local references and queries',nr,len(queries))
                for h,head in heads.items():
                    scoring=time.monotonic()
                    score=np.empty(top.shape,np.float32)
                    for j in range(0,len(top),8):
                        idx=mapped[j:j+8]
                        n=len(idx)
                        q=torch.from_numpy(banks[h][nr+j:nr+j+n]).cuda().repeat_interleave(20,dim=0)
                        r=torch.from_numpy(banks[h][idx.ravel()]).cuda()
                        wq=torch.from_numpy(prior[nr+j:nr+j+n]).cuda().repeat_interleave(20,dim=0)
                        wr=torch.from_numpy(prior[idx.ravel()]).cuda()
                        score[j:j+n]=head.score(q,r,wq,wr,(23,23)).reshape(n,20).cpu().numpy()
                    assert np.isfinite(score).all()
                    order=np.argsort(-score,axis=1,kind='stable')
                    save(folder,h,np.take_along_axis(top,order,1),np.take_along_axis(score,order,1),truth,time.monotonic()-scoring+(scoring-tick2 if h==outstanding[0] else 0),nr,top)
            finally:
                banks.clear()
                for h in outstanding:(folder/(h+'_scratch.npy')).unlink(missing_ok=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    write(folder/'dataset.json',dict(queries=len(queries),references=len(refs),total_seconds=time.monotonic()-dataset_started,gt='SALAD official SPED_gt.npy' if name=='sped' else 'MSLS validation official 25 m GT'))

def report():
    alignment=out/'msls-val'
    models=list(fronts)+list(parents)
    lines=['# Additional benchmark evaluation','', '322x322 PIL RGB, bilinear antialias, FP32, exact CPU FAISS IndexFlatL2, pure Stage 2 Top-20.']
    verdict=False
    if all((alignment/(m+'.json')).exists() for m in ('Ch3_Final','R3_c3')):
        actual=[json.loads((alignment/(m+'.json')).read_text())['counts'][0] for m in ('Ch3_Final','R3_c3')]
        expected=[678,670]
        verdict=max(abs(a-b) for a,b in zip(actual,expected))<=1
        lines+=['','## Cross-machine MSLS-val', '', '| Model | 3090 R@1 | 4090 archive R@1 | Delta |','|---|---:|---:|---:|']
        lines += [f'| {m} | {a}/740 | {b}/740 | {a-b:+d} |' for m,a,b in zip(('Ch3_Final','R3_c3'),actual,expected)]
        lines+=['',f'Gate passed: {verdict}.']
    for ds in ['sped']:
        folder=out/ds
        if not all((folder/(m+'.json')).exists() for m in models):continue
        meta=json.loads((folder/'dataset.json').read_text())
        lines+=['',f'## {ds.upper()}','',f"Gallery {meta['references']}; queries {meta['queries']}; ground truth {meta['gt']}; elapsed {meta['total_seconds']:.1f} s.",
        'SALAD paper reference R@1 92.1%.','',
        '| Model | R@1 | R@5 | R@10 | Delta R@1 vs base | Delta R@1 vs own coarse | Local refs |',
        '|---|---:|---:|---:|---:|---:|---:|']
        h={}
        for m in models:
            with np.load(folder/(m+'.npz')) as a:h[m]=a['hits']
        for m in models:
            vals=h[m].sum(0)
            cells=' | '.join(f'{n} ({100*n/len(h[m]):.4f}%)' for n in vals)
            own=str(int(vals[0]-h[parents[m]][:,0].sum())) if m in parents else '—'
            used=json.loads((folder/(m+'.json')).read_text())['unique_candidate_refs']
            lines.append(f"| {m} | {cells} | {int(vals[0]-h['Base_FP16'][:,0].sum()):+d} | {own} | {used if used is not None else '—'} |")
        lines+=['','| Paired contrast | Rank | Wins | Losses | Exact two-sided p |','|---|---:|---:|---:|---:|']
        for a,b in pairs:
            for j,k in enumerate(ks):
                w=int((~h[a][:,j]&h[b][:,j]).sum())
                l=int((h[a][:,j]&~h[b][:,j]).sum())
                p=binomtest(w,w+l,.5).pvalue if w+l else 1.
                lines.append(f'| {a} → {b} | {k} | {w} | {l} | {p:.9g} |')
    note=out/'dataset_availability.md'
    if note.exists():lines+=['',note.read_text()]
    (out/'extra_benchmarks_report.md').write_text('\n'.join(lines)+'\n')
    return verdict

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['align','sped','report'])
    a=parser.parse_args()
    if a.mode=='report':report();sys.exit()
    torch.set_num_threads(4);faiss.omp_set_num_threads(8)
    fp32_settings()
    lock=open(os.environ.get('MYVPR_GPU_LOCK','/tmp/myvpr-evaluation-gpu.lock'),'a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert torch.cuda.mem_get_info()[0] >= 5*2**30
    torch.cuda.set_per_process_memory_fraction(4*2**30/torch.cuda.get_device_properties(0).total_memory)
    dataset_started=time.monotonic()
    if a.mode=='align':
        evaluate('msls-val',True)
        if not report():sys.exit(2)
    else:
        assert report(),'MSLS cross-machine gate has not passed'
        evaluate(a.mode)
        report()
    log('complete',a.mode)
