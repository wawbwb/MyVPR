from eval_common import *
import faiss
faiss.omp_set_num_threads(8)
def predict_all(model,datasets):
 dest=OUT/'preds';dest.mkdir(exist_ok=True);cache=OUT/'cache';cache.mkdir(exist_ok=True)
 for name,ds in datasets.items():
  target=dest/(name+'.npz')
  if target.exists():continue
  paths=ds['refs']+ds['queries'];nref=len(ds['refs']);qnum=len(ds['queries']);temp=cache/(name+'_full_descriptors.npy')
  desc=np.lib.format.open_memmap(temp,mode='w+',dtype=np.float32,shape=(len(paths),8448));status('fp32_inference',dataset=name,images=len(paths))
  with torch.inference_mode():
   for b,(images,ids) in enumerate(loader(paths)):
    assert not torch.is_autocast_enabled();value=model(images.cuda(non_blocking=True));assert value.dtype==torch.float32 and torch.isfinite(value).all();desc[ids.numpy()]=value.cpu().numpy()
    if b%100==0:status('fp32_inference',dataset=name,completed=min((b+1)*32,len(paths)),images=len(paths))
  desc.flush();status('exact_top20_search',dataset=name);index=faiss.IndexFlatL2(8448);index.add(np.asarray(desc[:nref]));distance,pred=index.search(np.asarray(desc[nref:]),20)
  first=np.full(qnum,-1,dtype=np.int16)
  for i,row in enumerate(pred):
   match=np.flatnonzero(np.isin(row,ds['gt'][i]))
   if len(match):first[i]=int(match[0])+1
  offsets=np.r_[0,np.cumsum([len(v) for v in ds['gt']])].astype(np.int64)
  data=dict(top20_indices=pred,top20_squared_l2=distance,query_indices=np.arange(qnum),first_gt_rank_within_top20=first,gt_offsets=offsets,gt_indices=np.concatenate(ds['gt']))
  for k in (1,5,10,20):data['hit_at_'+str(k)]=(first>0)&(first<=k)
  np.savez_compressed(target,**data);write_json(dest/(name+'_manifest.json'),dict(weight='FP16-trained epoch 4 final checkpoint',inference='322x322 FP32, TF32 disabled',nref=nref,nquery=qnum,reference_paths=ds['refs'],query_paths=ds['queries'],rank_minus_one='GT not found in top20',ranks_one_based=True))
  del index,desc;temp.unlink();status('predictions_saved',dataset=name,recall={str(k):float(data['hit_at_'+str(k)].mean()) for k in (1,5,10,20)})
