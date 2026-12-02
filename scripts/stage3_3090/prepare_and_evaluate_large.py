"""Prepare official Tokyo and Pitts images from local archives and evaluate seven models.

Start from the local MyVPR research checkout, or set MYVPR_ROOT.
This launcher needs the matching local dataset and experiment artifacts.
GPU evaluation uses the aligned Pillow build on PYTHONPATH.
"""
from pathlib import Path, PurePosixPath
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import ast, io, json, os, shutil, subprocess, sys, tarfile, time, zipfile
import numpy as np
from scipy.io import loadmat
from scipy.spatial import cKDTree

repo=Path(os.environ.get('MYVPR_ROOT', Path.cwd())).resolve()
parent=repo/'logs/stage3_extra_benchmarks_3090'
output=parent/'large_benchmarks'
source=Path(__file__).with_name('evaluate_extra_baselines.py')
python=sys.executable
names=('tokyo247','pitts250k-test')
def log(*args):print(time.strftime('%H:%M:%S'),*args,flush=True)

def load_split(raw,name):
    with tarfile.open(raw/'netvlad_v100_datasets.tar.gz') as archive:
        field=archive.extractfile('datasets/'+name+'.mat').read()
    data=loadmat(io.BytesIO(field),simplify_cells=True)['dbStruct']
    assert data['whichSet']=='test' and data['posDistThr']==25
    return data

def save_file(reader,dst,size):
    assert size>0
    if dst.is_file() and dst.stat().st_size==size:return
    dst.parent.mkdir(parents=True,exist_ok=True)
    temp=dst.with_name(dst.name+'.part')
    with reader as inp,temp.open('wb') as file:shutil.copyfileobj(inp,file)
    if temp.stat().st_size!=size:raise OSError(f'Short archive member {dst}')
    temp.replace(dst)

def extract_tar(archive,target,required):
    found=set()
    with tarfile.open(archive,'r:') as t:
        for member in t:
            name=member.name.removeprefix('./')
            if name not in required:continue
            assert member.isfile() and name not in found
            save_file(t.extractfile(member),target/name,member.size)
            found.add(name)
    if found!=required:raise FileNotFoundError(f'{archive.name}: {len(required-found)} missing {sorted(required-found)[:4]}')
    log('extracted',archive.name,len(found))

def local_pitts_name(value,query):
    path=PurePosixPath(str(value))
    assert len(path.parts)>=2 and path.parts[-2].isdigit() and path.suffix=='.jpg'
    return ('queries_real/' if query else '')+'/'.join(path.parts[-2:])

def prepare(name):
    job=output/name
    job.mkdir(exist_ok=True)
    if (job/'prepared.json').is_file():return
    raw=repo/'datasets'/name/'raw_data'
    assert not list(raw.glob('*.aria2')),raw
    target=repo/'datasets'/name/'benchmark_images'
    target.mkdir(exist_ok=True)
    tokyo=name=='tokyo247'
    split=load_split(raw,'tokyo247' if tokyo else 'pitts250k_test')
    if tokyo:
        refs=[str(PurePosixPath(v).with_suffix('.png')) for v in split['dbImageFns']]
        queries=['247query_v2/'+str(v) for v in split['qImageFns']]
        assert (len(refs),len(queries))==(75984,315)
        db=split['utmDb'].T
        q=split['utmQ'].T
        gt=[np.asarray(v,dtype=np.int64) for v in cKDTree(db).query_ball_point(q,25,return_sorted=True)]
        protocol='NetVLAD tokyo247.mat, standard v2 315 queries, UTM radius 25 m'
    else:
        meta=output/'salad_pitts_metadata'
        a=np.load(meta/'pitts250k_test_dbImages.npy')
        b=np.load(meta/'pitts250k_test_qImages.npy')
        refs=[local_pitts_name(v,False) for v in a]
        queries=[local_pitts_name(v,True) for v in b]
        gt=np.load(meta/'pitts250k_test_gt.npy',allow_pickle=True)
        assert (len(refs),len(queries))==(83952,8280)
        d=[local_pitts_name(v,False) for v in split['dbImageFns']]
        q=[local_pitts_name(v,True) for v in split['qImageFns']]
        assert set(d)==set(refs) and set(q)==set(queries), 'SALAD and NetVLAD image sets differ'
        log(name,'same official split sets; exact order:',d==refs,q==queries)
        protocol='SALAD official Pitts250k-test dbImages/qImages/gt .npy, official order'
    assert len(gt)==len(queries) and len(set(refs))==len(refs) and len(set(queries))==len(queries)
    assert all(len(g)>0 and min(g)>=0 and max(g)<len(refs) for g in gt)
    groups=defaultdict(set)
    for n in refs:groups[n.split('/')[0]+'.tar'].add(n)
    if not tokyo:groups['queries_real.tar'].update(queries)
    for archive,paths in sorted(groups.items()):extract_tar(raw/archive,target,paths)
    if tokyo:
        with zipfile.ZipFile(raw/'247query_v2.zip') as archive:
            for n in queries:
                member=archive.getinfo(n)
                save_file(archive.open(member),target/n,member.file_size)
        log('extracted Tokyo v2 queries',len(queries))
    refs=[str(target/r) for r in refs];queries=[str(target/q) for q in queries]
    assert all(Path(v).is_file() for v in refs+queries)
    offsets=np.r_[0,np.cumsum([len(v) for v in gt])]
    np.savez_compressed(job/'truth.npz',offsets=offsets,indices=np.concatenate(gt).astype(np.int64))
    payload=dict(refs=refs,queries=queries,gt_protocol=protocol)
    (job/'prepared.tmp').write_text(json.dumps(payload))
    (job/'prepared.tmp').replace(job/'prepared.json')
    log('ready',name,len(refs),len(queries))

def create_runner():
    code=source.read_text().replace("out=root/'logs/stage3_extra_benchmarks_3090'","out=root/'logs/stage3_extra_benchmarks_3090/large_benchmarks'")
    a,b=code.index('def dataset(name):'),code.index('def save(folder')
    code=code[:a]+'''def dataset(name):
    folder=out/name
    payload=json.loads((folder/'prepared.json').read_text())
    with np.load(folder/'truth.npz') as saved:
        offsets=saved['offsets']
        idx=saved['indices']
    truth=[idx[a:b] for a,b in zip(offsets[:-1],offsets[1:])]
    return payload['refs'],payload['queries'],truth

'''+code[b:]
    code=code.replace("gt='SALAD official SPED_gt.npy' if name=='sped' else 'MSLS validation official 25 m GT'","gt=json.loads((folder/'prepared.json').read_text())['gt_protocol']")
    a,b=code.index("    alignment=out/'msls-val'"),code.index("    for ds in ['sped']:")
    code=code[:a]+'''    models=list(fronts)+list(parents)
    lines=['# Tokyo24/7 and Pitts250k-test supplemental evaluation','',
           '322x322 PIL RGB (aligned Pillow with libjpeg-turbo), bilinear antialias, FP32, exact CPU FAISS IndexFlatL2, stable pure Stage 2 Top-20.']
'''+code[b:]
    code=code.replace("for ds in ['sped']:","for ds in ['tokyo247','pitts250k-test']:")
    code=code.replace("'SALAD paper reference R@1 92.1%.','',","('SALAD paper Table 4 reference R@1 95.1%.' if ds=='pitts250k-test' else 'Tokyo24/7 is an additional benchmark; no original SALAD paper score is attributed.'),'',")
    code=code.replace("    return verdict","    return True")
    code=code.replace("choices=['align','sped','report']","choices=['tokyo247','pitts250k-test','report']")
    code=code.replace("        assert report(),'MSLS cross-machine gate has not passed'","        assert 'Gate passed: True' in (out.parent/'extra_benchmarks_report.md').read_text(), 'MSLS alignment is required'")
    code=code.replace('                    for j in range(0,len(top),8):','                    for j in range(0,len(top),8):\n                        if j%800==0:log(name,h,"Stage2 queries",j,len(top))')
    code=code.replace('                for x in loader(paths):','                for x in loader(paths):\n                    if pos%2560==0:log(name,f,"local extraction",pos,len(paths))')
    code=code.replace("            banks={h:np.lib.format.open_memmap(folder/(h+'_scratch.npy'),mode='w+',dtype=np.float32,shape=(len(paths),529,128)) for h in outstanding}","            import psutil\n            shape=(len(paths),529,128)\n            required=len(paths)*529*128*4*len(outstanding)\n            in_ram=psutil.virtual_memory().available>required+7*2**30\n            log(name,f,'projected bank', 'RAM' if in_ram else 'disk',round(required/2**30,2),'GiB')\n            banks={h:np.empty(shape,np.float32) if in_ram else np.lib.format.open_memmap(folder/(h+'_scratch.npy'),mode='w+',dtype=np.float32,shape=shape) for h in outstanding}")
    ast.parse(code)
    f=output/'evaluate_large.py'
    f.write_text(code)
    return f

def main():
    import fcntl
    output.mkdir(parents=True,exist_ok=True)
    with (output/'job.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        f=create_runner()
        env=dict(os.environ,PYTHONPATH=str(parent/'aligned_pillow'),PYTHONDONTWRITEBYTECODE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONUNBUFFERED='1')
        with ThreadPoolExecutor(max_workers=1) as pool:
            next_prepare=pool.submit(prepare,names[0])
            for i,name in enumerate(names):
                next_prepare.result()
                if i+1<len(names):next_prepare=pool.submit(prepare,names[i+1])
                subprocess.run([python,'-Bu',str(f),name],cwd=output,env=env,check=True)
        out_report=output/'extra_benchmarks_report.md'
        log('ALL_COMPLETE',out_report)

if __name__=='__main__':main()
