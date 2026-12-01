"""FP32, unit-patch PCA128 fit; no whitening or pretrained downloads."""
import numpy as np
import torch
from torch.nn import functional as F

def select_training_places(train_place_ids):
 """Exactly v2:1000distinct places from the sorted training-only split,seed42."""
 return np.random.default_rng(42).choice(np.asarray(train_place_ids),1000,replace=False).tolist()

@torch.inference_mode()
def fit_pca128(patch_batches):
 """Consume FP32 frozen-backbone224px patch batches[B,256,768] for1000images.
 Input images must be the training-only manifest,one image per selected place.
 No image I/O, model loading or network requests are performed here.
 """
 count=0;images=0;total=torch.zeros(768,dtype=torch.float32);cross=torch.zeros(768,768,dtype=torch.float32)
 for patch in patch_batches:
  if patch.ndim!=3 or patch.shape[1:]!=(256,768):raise ValueError('Expected[B,256,768]')
  x=F.normalize(patch.float(),dim=-1).flatten(0,1).cpu();images+=len(patch);count+=len(x);total+=x.sum(0);cross+=x.T@x
 if images!=1000 or count!=256000:raise ValueError('PCA requires1000images and256000patches')
 mean=total/count;cov=(cross-count*mean[:,None]*mean[None,:])/(count-1);cov=(cov+cov.T)*.5
 values,vectors=torch.linalg.eigh(cov);order=values.argsort(descending=True);w=vectors[:,order[:128]].T.contiguous();w*=w.gather(1,w.abs().argmax(1,keepdim=True)).sign()
 return dict(mean=mean,components=w,eigenvalues=values[order[:128]],explained_variance_fraction=float(values[order[:128]].sum()/values.clamp_min(0).sum()),patches=count,images=images,fit_dtype='float32',unit_patch_inputs=True,training_place_only=True)
