"""Resume the fitted predictor's full-gallery evaluation on a shared CUDA GPU."""

import fcntl
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from scripts import chapter3_region_predictor as predictor
from scripts import chapter3_region_budget_pilot as pilot
from scripts import chapter3_region_margin_intervention as intervention
from scripts import chapter3_warm_residual_rules as rules
from scripts.slgd_mid_screen import open_contract
from scripts.train_slgd import code_hash, read, seal, sha, verify, write
from src.official_layer_selection import selected_features

SOURCE = predictor.OUT
OUT = Path('logs/chapter3_region_predictor_cuda_v1')
MIB = 1024**2
PROCESS_LIMIT_MIB = 3072
START_FREE_MIB = 5120
RUNTIME_FREE_MIB = 1536
MICROBATCH = 2


def free_mib():
    output = subprocess.check_output(['nvidia-smi', '-i', pilot.GPU,
        '--query-gpu=pci.bus_id,memory.free,temperature.gpu', '--format=csv,noheader,nounits'],
        text=True).strip().split(',')
    bus, free, temperature = map(str.strip, output)
    if bus.lower() != '00000000:02:00.0':
        raise ValueError('Unexpected physical GPU')
    return int(free), int(temperature)


@torch.inference_mode()
def encode(model, head, images, indices):
    if torch.cuda.mem_get_info()[0] < RUNTIME_FREE_MIB * MIB:
        raise RuntimeError('Shared GPU free memory fell below the runtime reserve')
    output = []
    for offset in range(0, len(images), MICROBATCH):
        batch = images[offset:offset+MICROBATCH].cuda()
        ids = indices[offset:offset+len(batch)]
        layers = selected_features(model, batch)
        last = layers[-1]
        _, _, residual = model.neck(layers)
        scores = head(predictor.regional_features(last)).squeeze(-1)
        # The allocation helper uses only the last feature shape and each
        # patch's squared residual norm. Keep its original CPU permutation.
        patch_lengths = residual.norm(dim=1, keepdim=True).cpu()
        controls = predictor.multipliers(last[:,:1], patch_lengths, scores.cpu(), ids)
        target = pilot.POLICY['budget_fraction'] * residual.flatten(1).norm(dim=1)
        descriptors = []
        for control in controls:
            delta = pilot.allocate(last * (1 - 4e-6), residual, control.cuda())
            error = ((delta.flatten(1).norm(dim=1) - target).abs()
                     / target.clamp_min(1e-12)).max()
            cap_error = (delta.norm(dim=1) - pilot.POLICY['patch_cap'] * last.norm(dim=1)).max()
            if not bool(torch.isfinite(delta).all()) or error > 1e-4 or cap_error > 1e-6:
                raise ValueError(f'CUDA equal-budget check failed: {error}, {cap_error}')
            descriptors.append(model.readout((last + delta).contiguous()).cpu().numpy())
        output.append(descriptors)
    return [np.concatenate(arm) for arm in zip(*output)]


def main():
    os.chdir(ROOT)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != pilot.GPU:
        raise ValueError('Expose only the verified shared GPU UUID')
    free, temp = free_mib()
    if free < START_FREE_MIB:
        print(f'NOT STARTED: {free} MiB available, {START_FREE_MIB} MiB required', flush=True)
        return
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    with Path('logs/query_relation_screen_v1.lock').open('a') as shared, OUT.with_suffix('.lock').open('a') as lock:
        fcntl.flock(shared, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        free, temp = free_mib()
        if free < START_FREE_MIB:
            print(f'NOT STARTED: {free} MiB available after locking', flush=True)
            return
        if torch.cuda.device_count() != 1:
            raise ValueError('Expected one CUDA device')
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(PROCESS_LIMIT_MIB * MIB / total, 0)
        print(f'GPU preflight: free={free} MiB, temperature={temp} C, '
              f'allocator cap={PROCESS_LIMIT_MIB} MiB', flush=True)
        head_sha = sha(SOURCE/'head.pt')
        if head_sha != read(SOURCE/'training_summary.json')['checkpoint_sha256']:
            raise ValueError('Fitted head checksum differs')
        source_contract = read(SOURCE/'contract.json')
        if source_contract['a1'] != sha(pilot.ARM/'completed.json'):
            raise ValueError('A1 provenance differs')
        verify(pilot.ARM)
        head = predictor.load_head().cuda().eval()
        args = rules.settings(True)
        model = intervention.build(args, torch.device('cuda'))
        for size in predictor.SIZES:
            dataset = predictor.retrieval.benchmark_datasets(size)[0]
            probe = torch.stack([dataset[i][0] for i in range(MICROBATCH)])
            for desc in encode(model, head, probe, list(range(MICROBATCH))):
                predictor.retrieval.validate_array(desc, len(probe))
        peak = torch.cuda.max_memory_reserved() // MIB
        runtime_free = torch.cuda.mem_get_info()[0] // MIB
        if runtime_free < RUNTIME_FREE_MIB:
            print(f'NOT STARTED: only {runtime_free} MiB free after the probe', flush=True)
            return
        print(f'CUDA probe passed: batch={MICROBATCH}, reserved peak={peak} MiB, '
              f'free after probe={runtime_free} MiB', flush=True)
        open_contract(OUT, dict(cpu_source=sha(SOURCE/'contract.json'), a1=source_contract['a1'],
            head=head_sha, gpu=pilot.GPU, device='cuda', microbatch=MICROBATCH,
            code=code_hash(Path(__file__)), predictor_code=code_hash(Path(predictor.__file__))), True)
        if (OUT/'completed.json').exists():
            verify(OUT)
            return
        # Preserve CPU shards and keep descriptor encoding backend constant
        # across each entire gallery and its three arms.
        if not (OUT/'head.pt').exists():
            temporary = OUT/'head.pt.tmp'
            temporary.write_bytes((SOURCE/'head.pt').read_bytes())
            temporary.replace(OUT/'head.pt')
        if sha(OUT/'head.pt') != head_sha:
            raise ValueError('CUDA copy of the fitted head differs')
        predictor.OUT = OUT
        predictor.encode_batch = encode
        write(OUT/'progress.json', dict(phase='cuda_probe_complete', peak_reserved_mib=peak,
                                        free_mib=runtime_free))
        comparison = {}
        for size in predictor.SIZES:
            for dataset in predictor.retrieval.benchmark_datasets(size):
                tag = f'{dataset.dataset_name}_{size}'
                comparison[tag] = predictor.run_benchmark(model, head, dataset, size)
        write(OUT/'comparison.json', comparison)
        write(OUT/'progress.json', dict(phase='complete'))
        seal(OUT)


if __name__ == '__main__':
    main()
