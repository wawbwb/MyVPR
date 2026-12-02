import gc
import sys

from eval_common import OUT, F, np, torch, sets, loader, Images, write_json, status
from frontends import ARMS, FRONTS, load_front, extract, archived
from train_stage3 import new_head

GRID = (23, 23)
N_PATCH = GRID[0] * GRID[1]
EVAL_BATCH = 32
QUERY_BATCH = 8


def load_head(arm):
    head = new_head(arm)
    file = 'p0_fixed.pt' if arm.startswith('P0') else 'epoch2_final.pt'
    state = torch.load(OUT / arm / file, map_location='cpu', weights_only=True)
    head.load_state_dict(state, strict=True)
    return head.eval().requires_grad_(False)


def project(head, raw, fixed_pca):
    if fixed_pca:
        return F.normalize(head.main(F.normalize(raw.float(), dim=-1)), dim=-1)
    return head.embed(raw)


@torch.inference_mode()
def cache_front(model, name, dataset, split, candidate_ids):
    used_refs = np.arange(len(split['refs'])) if dataset == 'pitts30k-test' else np.unique(candidate_ids)
    paths = [split['refs'][i] for i in used_refs] + split['queries']
    nref = len(used_refs)
    mapped = np.searchsorted(used_refs, candidate_ids)
    assert np.array_equal(used_refs[mapped], candidate_ids)
    raw = torch.empty((len(paths), N_PATCH, 768), dtype=torch.float16)
    prior = torch.empty((len(paths), N_PATCH), dtype=torch.float32)
    coarse = torch.empty((nref, 8448), dtype=torch.float32) if dataset == 'pitts30k-test' else None
    for batch, (images, ids) in enumerate(loader(paths)):
        need_coarse = coarse is not None and int(ids[0]) < nref
        patches, weights, descriptor = extract(model, images.cuda(non_blocking=True), name, coarse=need_coarse)
        assert torch.isfinite(patches).all() and torch.isfinite(weights).all()
        raw[ids], prior[ids] = patches.cpu(), weights.cpu()
        if need_coarse:
            mask = ids < nref
            coarse[ids[mask]] = descriptor.cpu()[mask]
        if batch % 125 == 0:
            status('evaluation_feature_cache', frontend=name, dataset=dataset,
                   processed=min((batch+1)*EVAL_BATCH, len(paths)), images=len(paths))
    return raw, prior, coarse, mapped, nref


@torch.inference_mode()
def rerank(head, arm, dataset, data, raw, prior, mapped, nref):
    compressed = torch.empty((len(raw), N_PATCH, 128), dtype=torch.float32)
    fixed = arm.startswith('P0')
    for j in range(0, len(raw), EVAL_BATCH):
        part = raw[j:j+EVAL_BATCH].cuda()
        compressed[j:j+len(part)] = project(head, part, fixed).cpu()
    candidates = data['top20_indices']
    scores = np.empty_like(candidates, dtype=np.float32)
    for j in range(0, len(candidates), QUERY_BATCH):
        ix = torch.from_numpy(mapped[j:j+QUERY_BATCH].reshape(-1))
        n = len(ix) // 20
        q_slice = slice(nref+j, nref+j+n)
        q = compressed[q_slice].cuda().repeat_interleave(20, dim=0)
        wq = prior[q_slice].cuda().repeat_interleave(20, dim=0)
        r = compressed[ix].cuda()
        wr = prior[ix].cuda()
        score = head.score(q, r, wq, wr, GRID).reshape(n, 20)
        assert torch.isfinite(score).all()
        scores[j:j+n] = score.cpu().numpy()
    order = np.argsort(-scores, axis=1, kind='stable')
    ranking = np.take_along_axis(candidates, order, axis=1)
    ranked_scores = np.take_along_axis(scores, order, axis=1)
    first = np.full(len(candidates), -1, dtype=np.int16)
    for j, row in enumerate(ranking):
        labels = data['gt_indices'][data['gt_offsets'][j]:data['gt_offsets'][j+1]]
        match = np.flatnonzero(np.isin(row, labels))
        if match.size:
            first[j] = int(match[0])+1
    assert np.array_equal((first > 0), data['hit_at_20'])
    payload = dict(top20_indices=ranking, top20_scores=ranked_scores, candidate_indices=candidates,
                   candidate_scores=scores, query_indices=data['query_indices'], gt_offsets=data['gt_offsets'],
                   gt_indices=data['gt_indices'], first_gt_rank_within_top20=first)
    for k in (1,5,10,20):
        payload[f'hit_at_{k}'] = (first > 0) & (first <= k)
    dest = OUT / arm / 'preds'
    dest.mkdir(exist_ok=True)
    np.savez_compressed(dest / f'{dataset}.npz', **payload)
    status('rerank_saved', arm=arm, dataset=dataset,
           counts={str(k):int(payload[f'hit_at_{k}'].sum()) for k in (1,5,10)})


@torch.inference_mode()
def measure(model, name, arms, raw, prior, globals_cpu, archive, query):
    nref = len(globals_cpu)
    raw_gpu, prior_gpu, gallery = raw[:nref].cuda(), prior[:nref].cuda(), globals_cpu.cuda()
    gallery_norm = gallery.square().sum(1)
    image = query[None].cuda()
    for arm in arms:
        head = load_head(arm)

        def online(events=None):
            if events is not None:
                events[0].record()
            qraw, qprior, coarse = extract(model, image, name, coarse=True)
            dist = gallery_norm + coarse.square().sum() - 2 * (gallery @ coarse.flatten())
            ids = dist.topk(20, largest=False, sorted=True).indices
            if events is not None:
                events[1].record()
            encoded = project(head, torch.cat((qraw, raw_gpu[ids])), arm.startswith('P0'))
            score = head.score(encoded[:1].expand(20,-1,-1), encoded[1:],
                               qprior.expand(20,-1), prior_gpu[ids], GRID)
            perm = torch.argsort(score, descending=True, stable=True)
            if events is not None:
                events[2].record()
            return ids, ids[perm]

        for _ in range(50):
            ids, reranked = online()
        overlap = len(np.intersect1d(ids.cpu().numpy(), archive['top20_indices'][0]))
        torch.cuda.synchronize()
        event_groups = [[torch.cuda.Event(enable_timing=True) for _ in range(3)] for _ in range(200)]
        for events in event_groups:
            online(events)
        torch.cuda.synchronize()
        stats = dict(warmups=50, samples=200, archived_top20_overlap=overlap,
                     fixed_pitts_query_index=0, gallery_references=nref,
                     protocol='GPU-resident input and gallery, exact GPU L2, archived candidates for recalls')
        for label, a, b in (('stage1',0,1),('stage2',1,2),('total',0,2)):
            vals = [ev[a].elapsed_time(ev[b]) for ev in event_groups]
            stats[label] = dict(median_ms=float(np.median(vals)), p95_ms=float(np.percentile(vals,95)))
        write_json(OUT / arm / 'latency.json', stats)


def main(name, selected=()):
    assert name in FRONTS
    torch.set_num_threads(8)
    model = load_front(name)
    dataset_list = sets()
    arms = [arm for arm, (front, kind) in ARMS.items()
            if front == name and (arm in selected if selected else
                   (OUT / arm / ('p0_fixed.pt' if arm.startswith('P0') else 'epoch2_final.pt')).is_file())]
    if not arms or set(selected) - set(arms):
        raise ValueError('Select trained arms that use the requested frontend')
    with torch.autocast('cuda', enabled=False):
        for dataset, ds in dataset_list.items():
            data = archived(name, dataset, ds)
            raw, prior, coarse, mapped, nref = cache_front(model, name, dataset, ds, data['top20_indices'])
            for arm in arms:
                status('pure_rerank', arm=arm, dataset=dataset)
                head = load_head(arm)
                rerank(head, arm, dataset, data, raw, prior, mapped, nref)
                del head
            if coarse is not None:
                query = Images(ds['queries'][:1])[0][0]
                measure(model, name, arms, raw, prior, coarse, data, query)
            del raw, prior, coarse, mapped
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
