"""Evaluate one frozen 280x280 validation candidate on Pitts30k-test."""
import fcntl
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms as T

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
from scripts import chapter3_ab_280_sweep_20261123 as sweep
from src.dataloaders.valid.pittsburgh import PittsburghDataset

OUT = ROOT / 'logs/chapter3_ab_280_pitts_test_20261123'


@torch.inference_mode()
def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != sweep.prior.pilot.GPU:
        raise ValueError('Expected the project GPU UUID')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    ds = PittsburghDataset(Path('datasets/pitts30k-test'), T.Compose([
        T.ToTensor(), T.Resize((280, 280), interpolation=T.InterpolationMode.BICUBIC, antialias=True),
        T.Normalize([.485, .456, .406], [.229, .224, .225])]))
    with Path('logs/query_relation_screen_v1.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        refined_path = Path('logs/chapter3_ab_280_refine_20261123/summary.json')
        first_path = sweep.OUT/'summary.json'
        first = sweep.read(first_path)
        refined = sweep.read(refined_path)
        keys = ('msls-val_280', 'pitts30k-val_280')
        if refined['dual_gain']:
            report_path, row, candidates = refined_path, refined, refined['dual_gain']
        else:
            report_path, row = first_path, first
            candidates = [
                sweep.name(c) for c in sweep.CANDIDATES
                if first['reports'][keys[0]]['results'][sweep.name(c)]['vs_official']['net'] >= 0
                and first['reports'][keys[1]]['results'][sweep.name(c)]['vs_official']['net'] > 0
            ]
        if not candidates:
            raise ValueError('No candidate passed the fixed validation transfer rule')

        def priority(key):
            scores = [row['reports'][ds]['results'][key]['vs_official']['delta_pp'] for ds in keys]
            return min(scores), sum(scores)

        candidate = max(candidates, key=priority)
        parameters = row['reports'][keys[0]]['results'][candidate]['parameters']
        chosen = (parameters['a_budget_fraction'], parameters['b_extra_energy'], parameters['b_top_regions'])
        matched = (chosen[0], 0., chosen[2])
        configs = {'ab_original': sweep.CONTROL, 'selected': chosen}
        if matched != chosen:
            configs['a_matched'] = matched
        if torch.cuda.mem_get_info()[0] < 5*1024**3:
            raise RuntimeError('Insufficient GPU headroom')
        memory = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(4*1024**3 / memory)
        contract = dict(validation_summary_sha256=sweep.sha(report_path), candidate=candidate,
                        selection='Prefer dual validation gain, else MSLS nondegradation plus Pitts-val gain',
                        parameters={key:list(c) for key,c in configs.items()}, resolution=280,
                        dataset=sweep.prior.predictor.retrieval.metadata(ds),
                        script_sha256=sweep.sha(Path(__file__)),
                        source_sha256=sweep.sha(Path(sweep.__file__)),
                        official_checkpoint_sha256=sweep.read(sweep.OFFICIAL/'contract.json')['checkpoint_sha256'],
                        official='New full-gallery reference generated from the published checkpoint at 280')
        sweep.open_contract(OUT, contract, True)
        if (OUT/'summary.json').exists():
            print(sweep.read(OUT/'summary.json'), flush=True)
            return
        if sweep.sha(sweep.A_SOURCE/'last.pt') != row['contract']['a']:
            raise ValueError('A checkpoint checksum differs from validation')
        if sweep.sha(sweep.B_SOURCE/'head.pt') != row['contract']['b']:
            raise ValueError('B checkpoint checksum differs from validation')
        model = sweep.build(sweep.settings(True), torch.device('cuda'))
        head = sweep.prior.predictor.load_head().cuda()
        arrays = {key: np.empty((len(ds), 12288), np.float32) for key in ('official', *configs)}
        cursor = 0
        for step, (images, indices) in enumerate(DataLoader(ds, batch_size=sweep.BATCH, num_workers=4, pin_memory=True)):
            if indices.tolist() != list(range(cursor, cursor+len(images))):
                raise ValueError('Unexpected gallery or query order')
            for offset in range(0, len(images), sweep.MICROBATCH):
                pixels = images[offset:offset+sweep.MICROBATCH].cuda(non_blocking=True)
                last, residual, scores = sweep.model_inputs(model, head, pixels)
                values = {'official': model.readout(last.contiguous())}
                delta, target, cap = sweep.residuals(last, residual, scores, tuple(configs.values()))
                torch.testing.assert_close(delta.flatten(2).norm(dim=-1), target, atol=1e-6, rtol=1e-4)
                if bool((delta.norm(dim=2) > cap + 1e-6).any()):
                    raise ValueError('Patch cap exceeded')
                for key, update in zip(configs, delta):
                    values[key] = model.readout((last+update).contiguous())
                for key, value in values.items():
                    if not bool(torch.isfinite(value).all()) or float((value.norm(dim=1)-1).abs().max()) > 1e-4:
                        raise ValueError('Invalid descriptor')
                    arrays[key][cursor+offset:cursor+offset+len(last)] = value.cpu().numpy()
            cursor += len(images)
            if step % 256 == 0 or cursor == len(ds):
                sweep.write(OUT/'progress.json', dict(phase='encoding', images=cursor, total=len(ds)))
                print('ENCODE',cursor,len(ds),flush=True)
        results = {key: sweep.retrieve(arrays.pop(key), ds) for key in tuple(arrays)}
        rows = {}
        for key,value in results.items():
            rows[key] = {field:value[field] for field in ('correct','queries','recall_k','recall')}
            rows[key]['vs_official'] = sweep.paired(results['official']['outcomes'],value['outcomes'])
            rows[key]['vs_ab_original'] = sweep.paired(results['ab_original']['outcomes'],value['outcomes'])
            if 'a_matched' in results:
                rows[key]['vs_a_matched'] = sweep.paired(results['a_matched']['outcomes'],value['outcomes'])
        temporary = OUT/'pitts30k-test_280_r1.tmp.npz'
        np.savez_compressed(temporary, **{key:np.asarray(value['outcomes'],bool) for key,value in results.items()})
        temporary.replace(OUT/'pitts30k-test_280_r1.npz')
        sweep.write(OUT/'summary.json',dict(contract=contract,results=rows))
        sweep.write(OUT/'progress.json',dict(phase='complete'))
        print('COMPLETE',rows,flush=True)


if __name__ == '__main__':
    main()
