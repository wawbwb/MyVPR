import os,sys,json,time
from pathlib import Path
ROOT=Path(os.environ.get('MYVPR_ROOT',Path(__file__).resolve().parents[2])).resolve()
OUT=Path(os.environ.get('MYVPR_RUN_DIR',ROOT/'logs/chapter4_final')).resolve()
OUT.relative_to(ROOT/'logs')
OUT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(ROOT))
sys.dont_write_bytecode=True
os.chdir(OUT)
for name,value in {'PYTHONDONTWRITEBYTECODE':'1','CUDA_VISIBLE_DEVICES':'0','XDG_CACHE_HOME':str(OUT/'cache'),'TORCH_HOME':str(OUT/'cache/torch'),'TORCH_EXTENSIONS_DIR':str(OUT/'cache/torch_extensions'),'TRITON_CACHE_DIR':str(OUT/'cache/triton'),'CUDA_CACHE_PATH':str(OUT/'cache/cuda'),'MPLCONFIGDIR':str(OUT/'cache/matplotlib'),'TMPDIR':str(OUT/'tmp'),'CUBLAS_WORKSPACE_CONFIG':':4096:8'}.items():os.environ[name]=value
(OUT/'tmp').mkdir(exist_ok=True)
WRITE_PATHS=set()
def permitted(path):
 if isinstance(path,int):return
 p=Path(os.fsdecode(path)).resolve()
 if str(p)=='/dev/null':return
 if not p.is_relative_to(OUT):raise PermissionError('Diagnostic write outside its output directory: '+str(p))
 WRITE_PATHS.add(str(p))
def audit(event,args):
 if event=='open':
  path,mode,flags=args
  if (isinstance(mode,str) and any(k in mode for k in ('w','a','x','+'))) or flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC):permitted(path)
 elif event in ('os.mkdir','os.remove','os.rmdir'):permitted(args[0])
 elif event in ('os.rename','os.link','os.symlink'):
  if event!='os.symlink':permitted(args[0])
  permitted(args[1])
sys.addaudithook(audit)
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset,DataLoader
BASE=ROOT/'logs/salad_official_repro_server2_20261201';SRC=Path(os.environ.get('SALAD_SOURCE',BASE/'source')).resolve();META_SOURCE=ROOT/'.cache/torch/hub/facebookresearch_dinov2_main'
META_WEIGHT=ROOT/'.cache/torch/hub/checkpoints/dinov2_vitb14_pretrain.pth';AUTHOR_WEIGHT=ROOT/'.cache/torch/hub/checkpoints/dino_salad_author_v1.ckpt'
sys.path.insert(0,str(SRC));sys.path.insert(0,str(META_SOURCE))
from dinov2.hub.backbones import dinov2_vitb14
from models.aggregators.salad import get_matching_probs
from vpr_model import VPRModel
torch.set_default_dtype(torch.float32);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True;torch.set_float32_matmul_precision('highest')
def write_json(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2));tmp.replace(path)
def status(phase,**kw):
 value=dict(phase=phase,time=time.strftime('%Y-%m-%d %H:%M:%S'),**kw);write_json(OUT/'status.json',value);print(value,flush=True)
TRANSFORM=T.Compose([T.Resize((322,322),interpolation=T.InterpolationMode.BILINEAR),T.ToTensor(),T.Normalize([.485,.456,.406],[.229,.224,.225])])
class Images(Dataset):
 def __init__(self,paths):self.paths=paths
 def __len__(self):return len(self.paths)
 def __getitem__(self,i):
  with Image.open(self.paths[i]) as im:
   if im.mode!='RGB':raise ValueError('Unexpected non-RGB input: '+self.paths[i])
   x=TRANSFORM(im)
  return x,i
def loader(paths):return DataLoader(Images(paths),batch_size=32,shuffle=False,num_workers=8,pin_memory=True,prefetch_factor=2)
def sets():
 root=ROOT/'datasets';meta=SRC/'datasets';result={}
 for name,folder,prefix,base in [('pitts30k-test','Pittsburgh','pitts30k_test',root/'pitts30k-test'),('msls-val','msls_val','msls_val',root/'msls-val'),('nordland-salad','Nordland','Nordland',root/'nordland')]:
  db=np.load(meta/folder/(prefix+'_dbImages.npy'));q=np.load(meta/folder/(prefix+'_qImages.npy'))
  if name=='msls-val':q=q[np.load(meta/folder/'msls_val_qIdx.npy')];gt=np.load(meta/folder/'msls_val_pIdx.npy',allow_pickle=True)
  else:gt=np.load(meta/folder/(prefix+'_gt.npy'),allow_pickle=True)
  def resolve(s):
   s=str(s)
   if name=='msls-val' and s.startswith('train_val/'):s=s[len('train_val/'):]
   return str((base/s).resolve())
  refs=[resolve(s) for s in db];queries=[resolve(s) for s in q];gt=[np.asarray(v,dtype=np.int64).reshape(-1) for v in gt]
  assert len(queries)=={'pitts30k-test':6816,'msls-val':740,'nordland-salad':2760}[name]
  assert len(gt)==len(queries) and all(len(v)>0 and v.min()>=0 and v.max()<len(refs) for v in gt)
  if name=='nordland-salad':assert len(refs)==27592 and all(np.array_equal(np.sort(v),np.arange(max(0,i*10-1),min(27592,i*10+2))) for i,v in enumerate(gt))
  result[name]=dict(refs=refs,queries=queries,gt=gt)
 return result
def meta_model():
 model=dinov2_vitb14(pretrained=False);model.load_state_dict(torch.load(META_WEIGHT,map_location='cpu'),strict=True);return model.float().requires_grad_(False).eval().cuda()
def salad_model(which):
 original=torch.hub.load
 def local(repo,*a,**kw):
  if repo!='facebookresearch/dinov2':raise RuntimeError('Network/hub access is disabled')
  return dinov2_vitb14(pretrained=False)
 torch.hub.load=local
 try:model=VPRModel(backbone_arch='dinov2_vitb14',backbone_config=dict(num_trainable_blocks=4,return_token=True,norm_layer=True),agg_arch='SALAD',agg_config=dict(num_channels=768,num_clusters=64,cluster_dim=128,token_dim=256))
 finally:torch.hub.load=original
 if which is None:return model.float().requires_grad_(False).eval().cuda()
 if which=='retrain':path=(SRC/json.loads((BASE/'trained_checkpoints.json').read_text())['last']).resolve()
 elif which=='author':path=AUTHOR_WEIGHT
 else:raise ValueError(which)
 record=torch.load(path,map_location='cpu');model.load_state_dict(record.get('state_dict',record),strict=True);return model.float().requires_grad_(False).eval().cuda()
def immutable_snapshot():
 roots=[BASE,META_SOURCE];items={}
 for root in roots:
  for p in root.rglob('*'):
   if p.is_file():s=p.stat();items[str(p)]=[s.st_size,s.st_mtime_ns]
 for p in (META_WEIGHT,AUTHOR_WEIGHT):s=p.stat();items[str(p)]=[s.st_size,s.st_mtime_ns]
 return items
