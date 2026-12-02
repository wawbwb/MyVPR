"""Render the three sets of Chapter 4 paper figures.

Start from the local MyVPR research checkout, or set MYVPR_ROOT.
This launcher needs the matching local dataset and experiment artifacts.
GPU evaluation uses the aligned Pillow build on PYTHONPATH.
Set MYVPR_FIGURES_OUT to a fresh output directory and run prepare_figure_cases first.
"""
from pathlib import Path
import os,sys,json,time,threading,fcntl,argparse,gc
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
repo=Path(os.environ.get('MYVPR_ROOT', Path.cwd())).resolve();src=repo/'logs/chapter4_innov2_rerank_v2';out=Path(os.environ.get('MYVPR_FIGURES_OUT',repo/'logs/chapter4_paper_figures')).resolve()
sys.path.insert(0,str(src/'code'));sys.path.insert(0,str(repo))
from common import add_arguments,setup,FrozenBase,write
from heads import Head,coords,distances
sys.path.insert(0,str(repo/'logs/chapter4_innov2_rerank_v2_fpca/code'))
from fpca_runner import Monitor
args=add_arguments(argparse.ArgumentParser()).parse_args([v.replace('/home/wt/workspace/OpenVPRLab',str(repo),1) if isinstance(v,str) and v.startswith('/home/wt/workspace/OpenVPRLab') else v for v in json.loads((src/'launch_args.json').read_text())]);args.out=str(out)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':11,'pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':300})
groups={'fig1_transport_prior':{'pitts-test':[11,3409],'msls-val':[352,602],'nordland-salad':[28,1418]},
 'fig2_mnn_geo_matches':{'pitts-test':[11,4838],'nordland-salad':[28,1418]},
 'fig3_retrieval_cases':{'pitts-test':[11,4838],'msls-val':[352,602],'nordland-salad':[28,1418]}}
allcases=json.loads((out/'candidate_cases.json').read_text());cases={ds:{v['query_idx']:v for v in values} for ds,values in allcases.items()}
selected={}
for group,sets in groups.items():
 (out/group).mkdir(exist_ok=True)
 for ds,qs in sets.items():
  for q in qs:
   c=cases[ds][q];assert 2<=c['first_positive_coarse_rank']<=5 and c['coarse_ids'][0] not in c['GT'] and c['rerank_ids'][0] in c['GT'];selected[(ds,q)]=c
write(out/'selected_cases.json',dict(groups=groups,cases=[dict(dataset=ds,**c) for (ds,q),c in selected.items()],
 selection='Qualitative examples selected from official-GT repairs with first positive coarse rank2to5; sky/road/vehicles and cross-season views; not a random or population-representative sample'))

def image(path):
 with Image.open(path) as im:return np.asarray(im.convert('RGB').resize((322,322),Image.Resampling.BILINEAR))
def save(fig,group,ds,q):
 target=out/group/(ds+'_q'+str(q));fig.savefig(str(target)+'.png',dpi=300,bbox_inches='tight',facecolor='white');fig.savefig(str(target)+'.pdf',dpi=300,bbox_inches='tight',facecolor='white');plt.close(fig)
def border(ax,color):
 ax.add_patch(Rectangle((0,0),1,1,transform=ax.transAxes,fill=False,edgecolor=color,linewidth=3,clip_on=False))
def stage_score(c,i):return c['stage2_scores_original_order'][c['coarse_ids'].index(i)]

@torch.inference_mode()
def infer():
 setup(args);lock=open(args.lock_file,'a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 monitor=Monitor(args);thread=threading.Thread(target=monitor.run,daemon=True);thread.start();tick=time.time()
 try:
  base=FrozenBase(args).cuda();pca=torch.load(src/'pca_128.pt',map_location='cpu',weights_only=True)
  head=Head('v2_r3_pca_res_transport_geo',pca,'geo_local_flow').cuda();head.load_state_dict(torch.load(src/'v2_r3_pca_res_transport_geo/final.pt',map_location='cpu',weights_only=True));head.requires_grad_(False).eval()
  paths=set()
  for (ds,q),c in selected.items():
   paths.add(c['query_path'])
   for i in set(c['coarse_ids'][:3]+c['rerank_ids'][:3]):paths.add(c['candidate_paths'][str(i)])
  paths=sorted(paths);bank={};captured={};original=base.official.get_matching_probs
  def record(*a,**kw):
   logp=original(*a,**kw);captured['foreground']=(1.-logp.exp()[:,-1].float()).clamp_min(0.).cpu().numpy();return logp
  base.official.get_matching_probs=record
  from torchvision import transforms as T
  transform=T.Compose([T.Resize((322,322),interpolation=T.InterpolationMode.BILINEAR),T.ToTensor(),T.Normalize((.485,.456,.406),(.229,.224,.225))])
  for start in range(0,len(paths),4):
   tensors=[]
   for path in paths[start:start+4]:
    with Image.open(path) as im:tensors.append(transform(im.convert('RGB')))
   _,f,w=base.extract(torch.stack(tensors).cuda(),amp=False)
   # Exactly preserve v2 unit-patch FP16 cache and priorFP16 rounding.
   f16=F.normalize(f.float(),dim=-1).cpu().numpy().astype(np.float16);w16=w.cpu().numpy().astype(np.float16)
   e=head.embed(torch.from_numpy(f16).cuda()).cpu()
   for j,path in enumerate(paths[start:start+4]):bank[path]=dict(embed=e[j],prior=torch.from_numpy(w16[j]).float(),foreground=captured['foreground'][j].reshape(23,23))
   print('EXTRACT',min(start+4,len(paths)),len(paths),flush=True)
   del f,w,e,tensors;gc.collect()
  monitor.save();print('NVML',monitor.peak/2**20,flush=True)
  diagnostics={};line_records=[]
  def correspondence(c,dbid):
   q=bank[c['query_path']];r=bank[c['candidate_paths'][str(dbid)]];qe=q['embed'].cuda()[None];re=r['embed'].cuda()[None]
   s=(qe@re.transpose(1,2))[0];logits=s/head.log_tau.exp().clamp(.02,.5);m=logits.softmax(-1)*logits.softmax(-2)
   v=m*s.relu()*torch.sqrt((q['prior'].cuda()[:,None]*r['prior'].cuda()[None,:]).clamp_min(0.));conf=v.sum(-1)
   xy=coords((23,23),s.device);delta=(m@xy)/(m.sum(-1,keepdim=True)+1e-6)-xy
   l=torch.exp(-distances(xy)/(2*head.geometry.log_sigma_pos.exp().clamp(.08,.60).square()))*(1-torch.eye(529,device=s.device))
   k=torch.exp(-distances(delta)/(2*head.geometry.log_sigma_disp.exp().clamp(.05,.50).square()))
   g=((l*k)@conf)/(l@conf+1e-6);fullscore=float((conf*g).mean())
   assert abs(fullscore-stage_score(c,dbid))<1e-5,(fullscore,stage_score(c,dbid))
   best=s.argmax(1);reverse=s.argmax(0);ix=torch.arange(529,device=s.device);mutual=ix[reverse[best]==ix]
   order=torch.argsort((conf*g)[mutual],descending=True);ix=mutual[order[:24]];jx=best[ix]
   result=dict(query_patch=ix.cpu().tolist(),reference_patch=jx.cpu().tolist(),geometry_consistency=g[ix].cpu().tolist(),
    contribution=(conf*g)[ix].cpu().tolist(),MNN_count=len(mutual),displayed=len(ix),computed_score=fullscore,archived_score=stage_score(c,dbid))
   return result
  for group,sets in groups.items():
   for ds,qs in sets.items():
    for q in qs:
     c=cases[ds][q];query=image(c['query_path'])
     if group=='fig1_transport_prior':
      fig,axes=plt.subplots(1,2,figsize=(7.0,3.5),layout='constrained')
      for ax in axes:ax.axis('off')
      axes[0].imshow(query);axes[0].set_title('Query input')
      axes[1].imshow(query);heat=bank[c['query_path']]['foreground'];overlay=axes[1].imshow(heat,extent=(-.5,321.5,321.5,-.5),cmap='turbo',vmin=0,vmax=1,alpha=.55,interpolation='bilinear')
      axes[1].set_title('Transport foreground prior')
      fig.colorbar(overlay,ax=axes[1],fraction=.046,pad=.03,label=r'$1-P_{\mathrm{dust}}$')
      fig.suptitle(f'{ds} | Query {q}',fontsize=12);save(fig,group,ds,q)
     elif group=='fig2_mnn_geo_matches':
      fig,axes=plt.subplots(2,1,figsize=(9.0,8.2),layout='constrained')
      for row,(dbid,label,color) in enumerate([(c['coarse_ids'][0],'Coarse Top-1: incorrect','#d62728'),(c['rerank_ids'][0],'Stage-2 Top-1: correct','#149447')]):
       d=correspondence(c,dbid);line_records.append(dict(dataset=ds,query_idx=q,database_idx=dbid,**d))
       ref=image(c['candidate_paths'][str(dbid)]);gap=32;canvas=np.full((322,676,3),255,np.uint8);canvas[:,:322]=query;canvas[:,354:]=ref
       ax=axes[row];ax.imshow(canvas);ax.axis('off');ax.set_title(f"{label} | Stage-2 score {d['archived_score']:.5f}",pad=7)
       ax.add_patch(Rectangle((353,-.5),323,323,fill=False,edgecolor=color,linewidth=3))
       ax.text(161,308,'Query',ha='center',color='white',bbox=dict(facecolor='black',alpha=.7,pad=2),fontsize=9)
       ax.text(515,308,'Database',ha='center',color='white',bbox=dict(facecolor='black',alpha=.7,pad=2),fontsize=9)
       segments=[]
       for i,j in zip(d['query_patch'],d['reference_patch']):segments.append([[(i%23+.5)*14,(i//23+.5)*14],[354+(j%23+.5)*14,(j//23+.5)*14]])
       lines=LineCollection(segments,cmap='viridis',norm=Normalize(0,1),linewidths=1.05,alpha=.88);lines.set_array(np.asarray(d['geometry_consistency']));ax.add_collection(lines)
       ax.text(.01,.02,f"Shown {d['displayed']} / {d['MNN_count']} MNN pairs",transform=ax.transAxes,fontsize=8,bbox=dict(facecolor='white',alpha=.85,pad=2))
      fig.colorbar(lines,ax=axes,location='right',shrink=.55,pad=.02,label='Local-flow consistency')
      fig.suptitle(f'{ds} | Query {q} | Pure Stage-2 repair',fontsize=13);save(fig,group,ds,q)
     else:
      fig=plt.figure(figsize=(10.8,5.8),layout='constrained');grid=fig.add_gridspec(2,4,width_ratios=[1.05,1,1,1])
      ax=fig.add_subplot(grid[:,0]);ax.imshow(query);ax.axis('off');ax.set_title('Query')
      for row,(ids,label) in enumerate([(c['coarse_ids'][:3],'Coarse'),(c['rerank_ids'][:3],'Stage-2')]):
       for col,i in enumerate(ids):
        ax=fig.add_subplot(grid[row,col+1]);ax.imshow(image(c['candidate_paths'][str(i)]));ax.axis('off');correct=i in c['GT'];border(ax,'#149447' if correct else '#d62728')
        score=c['coarse_scores'][c['coarse_ids'].index(i)] if row==0 else stage_score(c,i)
        ax.set_title(f'{label} #{col+1}\n'+(f'cos={score:.4f}' if row==0 else f's={score:.5f}'),fontsize=10)
      fig.suptitle(f"{ds} | Query {q} | First GT: coarse rank {c['first_positive_coarse_rank']} → rerank 1",fontsize=12);save(fig,group,ds,q)
     print('SAVED',group,ds,q,flush=True)
  write(out/'matching_diagnostics.json',line_records)
  manifest=['# Chapter4 paper figures','', 'All figures use archived v2 original R3 final weights and pure Stage2 predictions. No training, score combination, threshold selection, geometry candidateB, data download or hash verification.','',
   'Model input322×322 FP32; eval+inference_mode;autocast/TF32 disabled. FrozenDINOv2+SALAD read-only. Nordland uses official winter27592 database, summer2760 queries,±1frame GT. Every selected case is a coarseTop1 error repaired by originalR3; first coarse positive is rank2–5.','',
   'Cases were deliberately chosen as qualitative illustrations after visually inspecting candidate thumbnails, not a random sample or a population-level effectiveness test. Transport prior is an OT-derived assignment signal, not a supervised semantic/dynamic-object mask.','',
   'PNG300DPI and PDF pairs. PDF preserves text,frames,match lines andcolorbar labels as vector objects; source photographs and heatmaps are embedded raster images. All panels display the same bilinear322×322 input geometry.','',
   'Matching display: mutual argmax of128d patch cosine; show at most24 MNN pairs ordered by full-model c_i*g_i contribution.24is a display limit only, never part of inference/training. Color is local-flow consistency g_i. Full score sums all529patch contributions, not only displayed links. No RANSAC or other estimator is introduced.','',
   f'Process NVML peak {monitor.peak/2**20:.1f}MiB (<4608); {len(paths)}uniqueimages forwarded once, batch4; no features or weights added to git.','',
   '| Group | Dataset | Query | First GT coarse rank | Coarse Top1 ID | Rerank Top1 ID | Coarse cosine | Rerank score |','|---|---|---:|---:|---:|---:|---:|---:|']
  for group,sets in groups.items():
   for ds,qs in sets.items():
    for q in qs:
     c=cases[ds][q];manifest.append(f"|{group}|{ds}|{q}|{c['first_positive_coarse_rank']}|{c['coarse_ids'][0]}|{c['rerank_ids'][0]}|{c['coarse_scores'][0]:.8f}|{stage_score(c,c['rerank_ids'][0]):.8f}|")
  manifest+=['','## Exact paths and candidate scores','']
  for (ds,q),c in selected.items():
   manifest +=[f'### {ds} query {q}','',f'- Query: `{c["query_path"]}`',
    '| Database ID | Coarse rank | Rerank rank | Coarse cosine | Stage2 score | Official GT | Path |','|---:|---:|---:|---:|---:|---|---|']
   for i in dict.fromkeys(c['coarse_ids'][:3]+c['rerank_ids'][:3]):
    k=c['coarse_ids'].index(i);manifest.append(f"|{i}|{k+1}|{c['rerank_ids'].index(i)+1}|{c['coarse_scores'][k]:.8f}|{stage_score(c,i):.8f}|{i in c['GT']}|`{c['candidate_paths'][str(i)]}`|")
   manifest.append('')
  (out/'figures_manifest.md').write_text('\n'.join(manifest)+'\n',encoding='utf-8')
  write(out/'complete.json',dict(groups=groups,figures=16,png=16,pdf=16,seconds=time.time()-tick,NVML_peak_MiB=monitor.peak/2**20,training=False,hash_checks=0))
 finally:monitor.stop=True;thread.join(timeout=2);monitor.save()
 print('FIGURES_COMPLETE',flush=True)

if __name__=='__main__':infer()
