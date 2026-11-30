"""Fixed BoQ subsets, own-AB diagnostics and preregistered regime gates."""
from pathlib import Path
import numpy as np
import torch
from scripts.clean_joint_v2_mining import read_maps
from scripts.train_light_abc_v3 import all_galleries, summaries
from scripts.train_light_abc_vpr import read,write,paired
from src.models.light_abc_vpr import frozen_readout


def safety(margin, reference):
    safe = reference > 0
    return dict(rate=float(((reference[safe]-margin[safe])>.008).mean()),
                damaged=int(((reference[safe]-margin[safe])>.008).sum()),count=int(safe.sum()))


@torch.no_grad()
def evaluate(agg,banks,models,directory,prefixes):
    directory.mkdir(parents=True,exist_ok=True)
    grids={}
    for grid in (23,20):
        path=directory/f"grid{grid}.json"
        if path.exists():
            grids[str(grid)]=read(path)
            continue
        raws={}; cosines={}
        for name,model in {"boq":None,**models}.items():
            values=np.empty((16896,12288),np.float32)
            own=np.empty_like(values) if name.endswith("abc") else None
            cos=[]
            for begin in range(0,16896,16):
                maps=read_maps(banks[grid],slice(begin,begin+16))
                if model is None:
                    z=frozen_readout(agg,maps[-1])
                elif own is not None:
                    out=model(maps,agg,True);z=out["z_abc"]
                    own[begin:begin+16]=out["z_ab"].cpu().numpy()
                    if begin>=16384:cos.extend((1-(z*out["z_ab"]).sum(1)).cpu().tolist())
                else:z=model(maps,agg)
                values[begin:begin+16]=z.cpu().numpy()
            raws[name]=all_galleries(values,banks[grid][1])
            if own is not None:
                raws[name+"_own_ab"]=all_galleries(own,banks[grid][1])
                cosines[name]=float(np.mean(cos))
            print("GSV",grid,name,flush=True)
        metrics={}
        for prefix in prefixes:
            a,ab=raws[prefix+"_a"],raws[prefix+"_ab"]
            for name in [prefix+"_a",prefix+"_ab",prefix+"_abc",prefix+"_abc_own_ab"]:
                raw=raws[name]
                m=summaries(raw,raws["boq"],a,ab)
                own=raws[prefix+"_abc_own_ab"]
                m["safety_vs_own_ab"]=safety(raw["margin"],own["margin"])
                error=(~raws["boq"]["hits"][:,0])|(~ab["hits"][:,0])
                m["error_margin_gain"]=float((raw["margin"]-ab["margin"])[error].mean())
                m["error_count"]=int(error.sum())
                m["flips_vs_ab"]=paired(ab["hits"][:,0],raw["hits"][:,0])
                m["flips_vs_own_ab"]=paired(own["hits"][:,0],raw["hits"][:,0])
                if name in cosines:m["own_ab_cosine_distance"]=cosines[name]
                metrics[name]=m
        first=raws[prefixes[0]+"_a"]
        metrics["boq"]=summaries(raws["boq"],raws["boq"],first)
        np.savez_compressed(directory/f"grid{grid}.npz",
            **{n+"_"+k:v for n,r in raws.items() for k,v in r.items()})
        write(path,metrics);grids[str(grid)]=metrics
    write(directory/"gsv.json",grids)
    return grids


def public_summary(values, query_ids, gallery_ids, truth, path):
    from scripts.train_light_abc_vpr import summarize
    summarize(values,query_ids,gallery_ids,truth,path)
    result=read(path)
    with np.load(path.with_suffix(".npz")) as data:
        for suffix in ("","_ema"):
            for seed in (42,43,44):
                final=f"abc{seed}{suffix}"
                own=final+"_own_ab"
                result["paired"][own+"->"+final]=paired(data[own+"_hits"][:,0],data[final+"_hits"][:,0])
    write(path,result)


@torch.no_grad()
def public_evaluate(visual,models,directory):
    gate=read(directory.parent/"pilot_bc/gate.json")
    assert gate["passed"] or read(directory.parent/"execution_override.json")["continue_formal_regardless_of_gates"]


    assert read(directory/"complete.json")["step"]==1536
    from src.models.light_abc_vpr import frozen_readout
    from torchvision import transforms
    from torch.utils.data import DataLoader
    from src.dataloaders.valid.pittsburgh import PittsburghDataset
    from src.dataloaders.valid.mapillary_sls import MapillarySLSDataset
    from src.slgd_layer_protocol import LayerCapture
    capture = LayerCapture(visual.backbone, (8, 10, 12))
    try:
        for size in (322, 280):
            transform = transforms.Compose([transforms.ToTensor(), transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
                                            transforms.Normalize((.485, .456, .406), (.229, .224, .225))])
            for name, folder, expected in (('pitts-val', 'pitts30k-val', 7608), ('pitts-test', 'pitts30k-test', 6816), ('msls-val', 'msls-val', 740)):
                path = directory/'evaluation'/f'{name}_{size}.json'
                if path.exists(): continue
                dataset = (MapillarySLSDataset if name == 'msls-val' else PittsburghDataset)(Path('datasets')/folder, transform)
                assert dataset.num_queries == expected
                values = {k: np.empty((len(dataset), 12288), np.float32) for k in ('boq', *models)}
                for index, (images, ids) in enumerate(DataLoader(dataset, batch_size=8, num_workers=4)):
                    layers, _ = capture(images.cuda())
                    values['boq'][ids.numpy()] = frozen_readout(visual.aggregator, layers[12]).cpu().numpy()
                    for arm, model in models.items(): values[arm][ids.numpy()] = model(layers, visual.aggregator).cpu().numpy()
                    if index % 200 == 0: print(f'Eval {name}/{size}: {index*8}/{len(dataset)}', flush=True)
                path.parent.mkdir(parents=True, exist_ok=True)
                public_summary(values, np.arange(dataset.num_references, len(dataset)), np.arange(dataset.num_references), dataset.ground_truth, path)
                del values
                print(f'Evaluation complete: {name}/{size}', flush=True)
    finally:
        capture.close()



@torch.no_grad()
def evaluate_a(agg,banks,models,directory):
    directory.mkdir(parents=True,exist_ok=True)
    grids={}
    for grid in (23,20):
        path=directory/f"grid{grid}.json"
        if path.exists():
            grids[str(grid)]=read(path)
            continue
        raws={}
        for name,model in {"boq":None,**models}.items():
            values=np.empty((16896,12288),np.float32)
            for begin in range(0,16896,16):
                maps=read_maps(banks[grid],slice(begin,begin+16))
                z=frozen_readout(agg,maps[-1]) if model is None else model(maps,agg)
                values[begin:begin+16]=z.cpu().numpy()
            raws[name]=all_galleries(values,banks[grid][1])
            print("A GSV",grid,name,flush=True)
        metrics={n:summaries(raw,raws["boq"],raw) for n,raw in raws.items()}
        write(path,metrics);grids[str(grid)]=metrics
        np.savez_compressed(directory/f"grid{grid}.npz",**{n+"_"+k:v for n,r in raws.items() for k,v in r.items()})
    write(directory/"gsv.json",grids)
    return grids