"""Read archived predictions and prepare Chapter 4 figure candidates.

Start from the local MyVPR research checkout, or set MYVPR_ROOT.
This launcher needs the matching local dataset and experiment artifacts.
GPU evaluation uses the aligned Pillow build on PYTHONPATH.
Set MYVPR_FIGURES_OUT to a fresh output directory and run prepare_figure_cases first.
"""
import os
from pathlib import Path
import sys,json,argparse
import numpy as np
from PIL import Image,ImageDraw
repo=Path(os.environ.get('MYVPR_ROOT', Path.cwd())).resolve();src=repo/'logs/chapter4_innov2_rerank_v2';out=Path(os.environ.get('MYVPR_FIGURES_OUT',repo/'logs/chapter4_paper_figures')).resolve()
out.mkdir(parents=True,exist_ok=False);(out/'previews').mkdir()
sys.path.insert(0,str(src/'code'));sys.path.insert(0,str(repo))
from common import benchmark,add_arguments
args=add_arguments(argparse.ArgumentParser()).parse_args([v.replace('/home/wt/workspace/OpenVPRLab',str(repo),1) if isinstance(v,str) and v.startswith('/home/wt/workspace/OpenVPRLab') else v for v in json.loads((src/'launch_args.json').read_text())])
allcases={}
for ds in ['pitts-test','msls-val','nordland-salad']:
 d=benchmark(args,ds);paths=d.paths if ds=='nordland-salad' else [d.dataset_path/str(v) for v in d.image_paths]
 a=np.load(src/'evaluation'/ds/'coarse.npz');b=np.load(src/'evaluation'/ds/'v2_r3_pca_res_transport_geo_pure.npz');s=np.load(src/'evaluation'/ds/'scores/v2_r3_pca_res_transport_geo.npz')['scores']
 repaired=np.flatnonzero(~a['hits'][:,0]&b['hits'][:,0]);close=[]
 for q in repaired:
  ranks=np.flatnonzero(np.isin(a['top20'][q],d.ground_truth[q]))
  if not len(ranks) or ranks[0]>4:continue
  close.append(dict(query_idx=int(q),first_positive_coarse_rank=int(ranks[0]+1),query_path=str(paths[d.num_references+q]),
    coarse_ids=a['top20'][q].tolist(),rerank_ids=b['top20'][q].tolist(),coarse_scores=a['coarse_scores'][q].tolist(),stage2_scores_original_order=s[q].tolist(),
    candidate_paths={str(i):str(paths[i]) for i in a['top20'][q]},GT=list(map(int,d.ground_truth[q]))))
 # Select an evenly spaced candidate preview without introducing score-based tuning.
 chosen=np.linspace(0,len(close)-1,min(12,len(close)),dtype=int);board=Image.new('RGB',(1200,300*((len(chosen)+2)//3)),'white');draw=ImageDraw.Draw(board)
 for j,k in enumerate(chosen):
  c=close[k];x=(j%3)*400;y=(j//3)*300
  with Image.open(c['query_path']) as im:board.paste(im.convert('RGB').resize((396,260)),(x,y))
  draw.text((x+4,y+264),f"q={c['query_idx']}  positive coarse rank={c['first_positive_coarse_rank']}",fill='black')
 board.save(out/'previews'/(ds+'_candidates.png'))
 allcases[ds]=close
(out/'candidate_cases.json').write_text(json.dumps(allcases,indent=2)+'\n')
print({k:len(v) for k,v in allcases.items()})
