"""Local-only published split adapters; no downloads, hashing or invented labels."""
from pathlib import Path
import csv,json
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T
ROOT=Path(__file__).resolve().parents[2]

def transform():
    return T.Compose([T.Resize((322,322),interpolation=T.InterpolationMode.BILINEAR),T.ToTensor(),T.Normalize((.485,.456,.406),(.229,.224,.225))])

class LocalImages(Dataset):
    def __init__(self,paths,nref,truth,protocol):
        self.paths=paths;self.num_references=nref;self.num_queries=len(truth);self.ground_truth=truth;self.protocol=protocol;self.transform=transform()
    def __len__(self):return len(self.paths)
    def __getitem__(self,index):
        with Image.open(self.paths[index]) as im:image=self.transform(im.convert('RGB'))
        return image,index

def nordland():
    from scipy.spatial import cKDTree
    root=ROOT/'datasets/nordland';d=root/'images/test'
    if not (root/'README.txt').is_file():raise FileNotFoundError('Missing source protocol README')
    text=(root/'README.txt').read_text()
    if '25 meters' not in text or '10 frames' not in text:raise ValueError('Unexpected local Nordland protocol; cannot infer positives')
    db=(d/'database_images_paths.txt').read_text().splitlines();q=(d/'queries_images_paths.txt').read_text().splitlines()
    if len(db)!=27592 or len(q)!=27592 or len(set(db))!=27592 or len(set(q))!=27592:raise ValueError('Incomplete standard mirror split')
    for role,names in [('database',db),('queries',q)]:
        actual={p.name for p in (d/role).glob('*.jpg')}
        if actual!=set(names):raise ValueError('Nordland index/image file mismatch: '+role)
    # Author-provided pseudo UTM labels are in the actual filenames; do not assign new GPS/frame GT.
    coordinates=lambda names:np.asarray([[float(n.split('@')[1]),float(n.split('@')[2])] for n in names],np.float64)
    gt=cKDTree(coordinates(db)).query_ball_point(coordinates(q),25.)
    if any(not x for x in gt):raise ValueError('Queries without published-label positives')
    paths=[d/'database'/n for n in db]+[d/'queries'/n for n in q]
    protocol=dict(name='Nordland Patch-NetVLAD mirror, published pseudo-UTM radius25m',
        source_readme=str(root/'README.txt'),source_index=[str(d/'database_images_paths.txt'),str(d/'queries_images_paths.txt')],
        source_url='https://github.com/gmberton/VPR-datasets-downloader#nordland',
        positive_definition='Euclidean distance <=25 in author-provided filename pseudo-UTM; approximately +/-10 frames per local README',
        not_SALAD_VPRBench_split=True,warning='Not directly comparable to SALAD paper76.0; official SALAD precomputed Nordland GT/index are not present',
        positive_count_min=min(map(len,gt)),positive_count_max=max(map(len,gt)))
    return LocalImages(paths,len(db),[np.asarray(x,np.int64) for x in gt],protocol)

def build(name):
    if name=='pitts-test':
        from src.dataloaders.valid.pittsburgh import PittsburghDataset
        ds=PittsburghDataset(ROOT/'datasets/pitts30k-test',transform());ds.protocol=dict(name='Repository native Pittsburgh25m, final test split');return ds
    if name=='msls-val':
        from src.dataloaders.valid.mapillary_sls import MapillarySLSDataset
        ds=MapillarySLSDataset(ROOT/'datasets/msls-val',transform());ds.protocol=dict(name='Repository native MSLS validation25m');return ds
    assert name=='nordland',name
    return nordland()

def validate_extra(out):
    inventory={};valid=[]
    for name in ('nordland',):
        try:
            ds=build(name)
            for p in ds.paths:
                if not p.is_file() or p.stat().st_size==0:raise FileNotFoundError(str(p))
            for i in np.linspace(0,len(ds)-1,min(32,len(ds)),dtype=int):
                with Image.open(ds.paths[i]) as image:
                    image.convert('RGB').load()
            inventory[name]=dict(valid=True,images=len(ds),references=ds.num_references,queries=ds.num_queries,
                protocol=ds.protocol,checks='All indexed paths/unique IDs/counts/nonzero sizes;32sample image decodes. Every image decoded again during actual evaluation. No byte-integrity/hash claim.',hashes=False)
            valid.append(name)
        except Exception as e:inventory[name]=dict(valid=False,skipped=True,reason=str(e),hashes=False)
    (out/'benchmark_inventory.json').write_text(json.dumps(inventory,indent=2))
    return valid
