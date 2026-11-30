"""Transfer the two remaining archived single-layer heads to predicted B."""
import os
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader,Subset

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import chapter3_c_retrieval_student_controls as old
s=old.s

@torch.inference_mode()
def main():
    os.chdir(ROOT)
    assert os.environ['CUDA_VISIBLE_DEVICES']==s.budget.GPU and torch.cuda.mem_get_info()[0]>2500*1024**2
    torch.cuda.set_per_process_memory_fraction(.11)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    model=s.intervention.build(s.rules.settings(True),torch.device('cuda')).eval()
    cap=old.d.prev.LayerCapture(model.visual.backbone,(8,10,12))
    proj=torch.linalg.qr(torch.randn(768,96,generator=torch.Generator().manual_seed(2381))).Q.cuda()
    weights=torch.load(old.OUT/'heads.pt',weights_only=True,map_location='cpu')
    heads={}
    for seed in (43,44):
        name=f'mid_{seed}'
        h=nn.Sequential(nn.Conv2d(192,32,1),nn.GELU(),nn.Conv2d(32,32,3,padding=1,groups=32),nn.GELU(),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(32,12288,bias=False))
        h.load_state_dict({k[len(name)+1:]:v for k,v in weights.items() if k.startswith(name+'.')})
        heads[name]=h.cuda().eval()
    out=Path('logs/chapter3_c_mid_archived_transfer_v1')
    out.mkdir(exist_ok=True)
    report={}
    for ds in s.retrieval.benchmark_datasets(322):
        tag=ds.dataset_name+'_322'
        folder=Path('logs/chapter3_region_predictor_cuda_v1')/tag
        assert s.read(folder/'contract.json')['benchmark']==s.retrieval.metadata(ds)
        v=np.empty((len(ds),12288),np.float32)
        assert s.retrieval.load_shards(folder/'predicted',len(ds),v)==len(ds)
        g=ds.num_references
        db=torch.from_numpy(v[:g]).cuda()
        hits={k:[] for k in ('base',*heads)}
        for imgs,ids in DataLoader(Subset(ds,range(g,len(ds))),batch_size=4,num_workers=4):
            x,_=old.encode(imgs.cuda(),cap,model,proj)
            base=torch.from_numpy(v[ids.numpy()]).cuda()
            for k in hits:
                z=base if k=='base' else F.normalize(base+heads[k](old.head_input(x,k)))
                top=(z@db.T).topk(10).indices.cpu().numpy()
                hits[k].extend([[np.isin(row[:j],ds.ground_truth[int(i)-g]).any() for j in (1,10)] for row,i in zip(top,ids)])
        hits={k:np.array(h) for k,h in hits.items()}
        assert hits['base'][:,0].tolist()==s.read(folder/'predicted.json')['outcomes']
        report[tag]={k:dict(correct=h.sum(0).tolist(),fixed=(h&~hits['base']).sum(0).tolist(),lost=(~h&hits['base']).sum(0).tolist()) for k,h in hits.items()}
        np.savez_compressed(out/f'{tag}.npz',**hits)
        s.write(out/'summary.json',report)
        print(tag,report[tag],flush=True)
        del db,v
    cap.close()

if __name__=='__main__':
    main()
