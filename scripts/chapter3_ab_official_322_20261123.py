"""Recheck Innovation 1 under the DINOv2-BoQ 322px evaluation protocol."""
import fcntl
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
from scripts import chapter3_ab_280_sweep_20261123 as sweep
from src.dataloaders.valid.pittsburgh import PittsburghDataset

OUT = ROOT/'logs/chapter3_ab_official_322_20261123'
SELECTION = ROOT/'logs/chapter3_ab_280_pitts_test_20261123/summary.json'
SIZE = 322
BATCH = 12
MICROBATCH = 4
NAMES = ('official', 'a_original', 'ab_original', 'a_tuned', 'ab_tuned')
prior = sweep.prior


def datasets():
    msls, _ = sweep.benchmark_datasets(SIZE)
    pitts = PittsburghDataset(Path('datasets/pitts30k-test'), msls.input_transform)
    return msls, pitts


def residuals(last, raw, scores, indices):
    patch_lengths = raw.norm(dim=1, keepdim=True).cpu()
    uniform, predicted, _ = prior.predictor.multipliers(
        last[:, :1], patch_lengths, scores.cpu(), indices)
    cap_input = last*(1-4e-6)
    for prefix, scale in (('original',1.), ('tuned',.25)):
        # Keep the established allocator and per-patch cap. Its target is
        # .8 times the input residual norm, i.e. .8 or .2 of the raw norm.
        scaled = raw*scale
        target = (.8*scale)*raw.flatten(1).norm(dim=1)
        for name, weights in [('a',uniform),('ab',predicted)]:
            delta = prior.pilot.allocate(cap_input, scaled, weights.to(last.device))
            actual = delta.flatten(1).norm(dim=1)
            yield f'{name}_{prefix}', delta, target, actual


@torch.inference_mode()
def probe(model, head, data):
    for ds in data:
        ids = [0, 1]
        images = torch.stack([ds[i][0] for i in ids])
        last, raw, scores = sweep.model_inputs(model, head, images.cuda())
        np.testing.assert_allclose(model.readout(last.contiguous()).cpu().numpy(),
                                   model.visual(images.cuda()).cpu().numpy(),
                                   atol=2e-6, rtol=1e-4)
        expected = prior.encode(model, head, images, ids)
        for key, delta, target, actual in residuals(last, raw, scores, ids):
            torch.testing.assert_close(actual,target,atol=1e-6,rtol=1e-4)
            if key.endswith('_original'):
                desc = model.readout((last+delta).contiguous()).cpu().numpy()
                np.testing.assert_allclose(desc,expected[key.startswith('ab_')],
                                           atol=2e-6,rtol=1e-4)
        print('PROBE_PASS',ds.dataset_name,flush=True)


@torch.inference_mode()
def evaluate(model, head, ds):
    tag = f'{ds.dataset_name}_{SIZE}'
    arrays = {key:np.empty((len(ds),12288),np.float32) for key in NAMES}
    cursor = 0
    max_budget_error, max_cap_excess = 0., 0.
    loader = DataLoader(ds,batch_size=BATCH,num_workers=4,pin_memory=True)
    for step,(images,indices) in enumerate(loader):
        if indices.tolist() != list(range(cursor,cursor+len(images))):
            raise ValueError('Unexpected gallery or query order')
        for offset in range(0,len(images),MICROBATCH):
            pixels = images[offset:offset+MICROBATCH].cuda(non_blocking=True)
            start = cursor+offset
            ids = list(range(start,start+len(pixels)))
            last,raw,scores = sweep.model_inputs(model,head,pixels)
            cap = prior.pilot.POLICY['patch_cap']*last.norm(dim=1)
            descs = {'official':model.readout(last.contiguous())}
            for key,delta,target,actual in residuals(last,raw,scores,ids):
                max_budget_error = max(max_budget_error,float(
                    ((actual-target).abs()/target.clamp_min(1e-12)).amax()))
                max_cap_excess = max(max_cap_excess,float((delta.norm(dim=1)-cap).amax()))
                descs[key] = model.readout((last+delta).contiguous())
            if max_budget_error > 1e-4 or max_cap_excess > 1e-6:
                raise ValueError('Residual budget or per-patch cap breached')
            for key,desc in descs.items():
                if not bool(torch.isfinite(desc).all()) or float((desc.norm(dim=1)-1).abs().amax()) > 1e-4:
                    raise ValueError('Invalid descriptor')
                arrays[key][start:start+len(pixels)] = desc.cpu().numpy()
        cursor += len(images)
        if step%128 == 0 or cursor == len(ds):
            sweep.write(OUT/'progress.json',dict(phase='encoding',dataset=tag,images=cursor,total=len(ds)))
            print('ENCODE',tag,cursor,len(ds),flush=True)
    sweep.write(OUT/'progress.json',dict(phase='full_gallery_search',dataset=tag))
    results = {}
    for key in NAMES:
        results[key] = sweep.retrieve(arrays.pop(key),ds)
        print('EVAL',tag,key,results[key]['correct'],flush=True)
    rows = {}
    for key,row in results.items():
        rows[key] = {field:row[field] for field in ('queries','correct','recall_k','recall')}
        for ref in ('official','ab_original','a_original','a_tuned'):
            rows[key][f'vs_{ref}'] = sweep.paired(results[ref]['outcomes'],row['outcomes'])
    audit = {}
    if ds.dataset_name == 'msls-val':
        previous = sweep.read(sweep.OFFICIAL/f'{tag}.json')
        prior_ab = sweep.read(sweep.HISTORY/tag/'predicted.json')
        for key,old in [('official',previous),('ab_original',prior_ab)]:
            audit[key] = dict(archived_correct=old['correct'],
                              current_vs_archived=sweep.paired(old['outcomes'],results[key]['outcomes']))
    temp = OUT/f'{tag}_r1.tmp.npz'
    np.savez_compressed(temp,**{key:np.asarray(row['outcomes'],bool) for key,row in results.items()})
    temp.replace(OUT/f'{tag}_r1.npz')
    report = dict(results=rows,msls_archive_check=audit,max_budget_relative_error=max_budget_error,
                  max_patch_cap_excess=max_cap_excess)
    sweep.write(OUT/f'{tag}.json',report)
    return report


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != prior.pilot.GPU:
        raise ValueError('Expected the project GPU UUID')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    with Path('logs/query_relation_screen_v1.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if torch.cuda.mem_get_info()[0] < 5*1024**3:
            raise RuntimeError('Insufficient GPU headroom')
        memory = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(4*1024**3/memory)
        confirmed = sweep.read(SELECTION)
        source = sweep.read(sweep.OUT/'summary.json')['contract']
        policy = prior.pilot.POLICY
        b_policy = prior.predictor.soft
        if (confirmed['contract']['parameters']['selected'] != [.2,.2,4]
                or confirmed['contract']['parameters']['ab_original'] != [.8,.2,4]
                or policy['budget_fraction'] != .8 or b_policy.EXTRA_ENERGY_FRACTION != .2
                or b_policy.TOP_K != 4):
            raise ValueError('Unexpected fixed or historical configuration')
        if sweep.sha(sweep.A_SOURCE/'last.pt') != source['a'] or sweep.sha(sweep.B_SOURCE/'head.pt') != source['b']:
            raise ValueError('A/B checkpoint differs from previous experiments')
        data = datasets()
        metadata = {ds.dataset_name:prior.predictor.retrieval.metadata(ds) for ds in data}
        if metadata['msls-val'] != source['benchmark']['msls-val']:
            raise ValueError('MSLS population mismatch')
        if metadata['pitts30k-test'] != confirmed['contract']['dataset']:
            raise ValueError('Pitts30k-test population mismatch')
        contract = dict(evaluation_size=SIZE,
            preprocessing='ToTensor then bicubic antialias Resize then ImageNet Normalize',
            dataset=metadata,
            train_size_from_a_checkpoint=sweep.read(sweep.A_SOURCE/'contract.json')['policy']['train_size'],
            parameters=dict(a_original=[.8,0.,4],ab_original=[.8,.2,4],a_tuned=[.2,0.,4],ab_tuned=[.2,.2,4]),
            official_checkpoint_sha256=confirmed['contract']['official_checkpoint_sha256'],
            a=source['a'],b=source['b'],preceding_280_summary_sha256=sweep.sha(SELECTION),
            script_sha256=sweep.sha(Path(__file__)),torch=str(torch.__version__),precision='FP32')
        sweep.open_contract(OUT,contract,True)
        model = sweep.build(sweep.settings(True),torch.device('cuda'))
        head = prior.predictor.load_head().cuda().eval()
        probe(model,head,data)
        reports = {}
        for ds in data:
            tag = f'{ds.dataset_name}_{SIZE}'
            path = OUT/f'{tag}.json'
            reports[tag] = sweep.read(path) if path.exists() else evaluate(model,head,ds)
        sweep.write(OUT/'summary.json',dict(contract=contract,reports=reports))
        sweep.write(OUT/'progress.json',dict(phase='complete'))
        print('COMPLETE', {tag:{key:row['correct'] for key,row in value['results'].items()}
                          for tag,value in reports.items()},flush=True)


if __name__ == '__main__':
    main()
