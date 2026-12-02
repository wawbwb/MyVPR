import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
from eval_common import OUT, ROOT, SRC, F, Image, T, np, torch, write_json, status, DataLoader, Dataset
from frontends import FRONTS, ARMS, load_front, extract
from src.stage2_rerank import (
    RerankHead, fit_pca128, select_training_places, make_optimizer, learning_rate,
    mine, chunk_loss, TRAINING_PROTOCOL,
)
import pytorch_lightning as pl
from src.stage2_rerank.residual_flow import make_refine_head
from src.stage2_rerank.scale_flow import make_scale_head

ASSETS = Path(os.environ["MYVPR_STAGE2_ASSETS"]).resolve() if "MYVPR_STAGE2_ASSETS" in os.environ else OUT

GSV = ROOT / 'datasets/gsv_cities'
SEED = TRAINING_PROTOCOL['seed']
PLACES_PER_BATCH = TRAINING_PROTOCOL['places_per_batch_max']
VIEWS = TRAINING_PROTOCOL['views']
CHUNK = TRAINING_PROTOCOL['feature_chunk']
ANCHORS = TRAINING_PROTOCOL['anchor_chunk']
old_cwd = os.getcwd()
os.chdir(SRC)
try:
    from dataloaders.GSVCitiesDataset import GSVCitiesDataset
    from dataloaders.GSVCitiesDataloader import TRAIN_CITIES
finally:
    os.chdir(old_cwd)

resize = T.Resize((224, 224), interpolation=T.InterpolationMode.BILINEAR)
tensor = T.ToTensor()
normalization = T.Normalize([.485, .456, .406], [.229, .224, .225])
CLEAN = T.Compose([resize, tensor, normalization])
TRAIN = T.Compose([resize, T.RandAugment(num_ops=3, interpolation=T.InterpolationMode.BILINEAR),
                   tensor, normalization])


class PcaImages(Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            return CLEAN(image.convert('RGB'))


class PlaceImages(Dataset):
    def __init__(self, views):
        self.views = views

    def __len__(self):
        return len(self.views)

    def __getitem__(self, place):
        values = []
        for path in self.views[str(place)]:
            values.append(TRAIN(GSVCitiesDataset.image_loader(path)))
        return torch.stack(values), torch.full((VIEWS,), place, dtype=torch.long)


def make_batches(places, rng):
    batches = []
    cities = sorted({place // 100000 for place in places})
    for city in cities:
        ids = rng.permutation([p for p in places if p // 100000 == city]).tolist()
        chunks = [ids[i:i+PLACES_PER_BATCH] for i in range(0, len(ids), PLACES_PER_BATCH)]
        if len(chunks[-1]) == 1:
            chunks[-1].append(chunks[-2].pop())
        batches.extend(chunks)
    return [batches[i] for i in rng.permutation(len(batches))]


def schedule():
    places = {}
    for index, city in enumerate(TRAIN_CITIES):
        table = pd.read_csv(GSV / 'Dataframes' / f'{city}.csv')
        table['place_id'] += index * 100000
        table = table.sort_values(['year', 'month', 'lat', 'panoid'], ascending=False)
        for place, rows in table.set_index('place_id').groupby(level=0, sort=True):
            if len(rows) >= VIEWS:
                paths = [str(GSV / 'Images' / city / GSVCitiesDataset.get_img_name(row))
                         for _, row in rows.iterrows()]
                places[int(place)] = paths
    ids = sorted(places)
    assert len(ids) == 62514
    pca_ids = select_training_places(ids)
    pca_paths = [places[place][0] for place in pca_ids]
    assert len(set(pca_paths)) == 1000 and all(os.path.isfile(p) for p in pca_paths)
    write_json(OUT / 'pca_samples.json', dict(seed=SEED, place_ids=pca_ids, image_paths=pca_paths))
    steps = 0
    for epoch in range(2):
        rng = np.random.default_rng(SEED + epoch)
        batches = make_batches(ids, rng)
        assert sorted(p for batch in batches for p in batch) == ids
        assert all(2 <= len(b) <= PLACES_PER_BATCH and len({p // 100000 for p in b}) == 1 for b in batches)
        views = {str(p): [places[p][i] for i in rng.choice(len(places[p]), VIEWS, replace=False)] for p in ids}
        write_json(OUT / f'schedule_epoch{epoch+1}.json',
                   dict(batches=batches, views=views, augmentation_seed=SEED+epoch))
        steps += len(batches)
    write_json(OUT / 'training_protocol.json', dict(places=len(ids), total_steps=steps, epochs=2,
                feature_dtype='bfloat16', head_dtype='float32', width=224, seed=SEED,
                same_city_batches=True, max_places_per_batch=PLACES_PER_BATCH, views_per_place=VIEWS))
    print('Full GSV schedule', len(ids), 'places,', steps, 'updates per trained arm', flush=True)


def fit(front_name):
    dest = OUT / front_name
    dest.mkdir(exist_ok=True)
    pl.seed_everything(SEED, workers=True)
    model = load_front(front_name)
    manifest = json.loads((OUT/'pca_samples.json').read_text())
    data = DataLoader(PcaImages(manifest['image_paths']), batch_size=CHUNK, shuffle=False,
                      num_workers=8, pin_memory=True)

    def patches():
        with torch.inference_mode(), torch.autocast('cuda', enabled=False):
            for images in data:
                features, _ = model.backbone(images.cuda(non_blocking=True))
                yield features.flatten(2).transpose(1, 2).float()

    torch.set_num_threads(8)
    pca = fit_pca128(patches())
    assert pca['components'].shape == (128,768) and torch.isfinite(pca['components']).all()
    torch.save(pca, dest / 'pca_128.pt')
    print(front_name, 'PCA explained variance', pca['explained_variance_fraction'], flush=True)


def new_head(arm):
    front_name, kind = ARMS[arm]
    pca = torch.load(ASSETS / front_name / 'pca_128.pt', map_location='cpu', weights_only=True)
    if arm == 'R3_scale_flow':
        head = make_scale_head(pca)
    elif arm in ('R3_res_flow', 'R3_res_scale_flow', 'R3_res_scale_flow_base'):
        head = make_refine_head(arm.removesuffix('_base'), pca)
    else:
        head = RerankHead(kind, pca, 'geo_local_flow' if kind == 'r3' else None)
    return head.float().cuda()


def train(arm):
    front_name, kind = ARMS[arm]
    dest = OUT / arm
    dest.mkdir(exist_ok=True)
    assert not (dest / 'epoch2_final.pt').exists()
    pl.seed_everything(SEED, workers=True)
    front = load_front(front_name)
    # The frozen model constructor may consume RNG. Reset it for every head.
    pl.seed_everything(SEED, workers=True)
    head = new_head(arm)
    if kind == 'r3':
        assert head.report()['parameters'] == 329732
    if arm.startswith('P0'):
        torch.save(head.state_dict(), dest / 'p0_fixed.pt')
        write_json(dest / 'train_summary.json', dict(head.report(), steps=0, epochs=0,
                   minutes=0.0, peak_allocated_MiB=0, peak_reserved_MiB=0))
        return
    optimizer = make_optimizer(head)
    protocol = json.loads((ASSETS / 'training_protocol.json').read_text())
    total = protocol['total_steps']
    step = 0
    rows = []
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    head.train()
    for epoch in range(1, 3):
        plan = json.loads((ASSETS / f'schedule_epoch{epoch}.json').read_text())
        generator = torch.Generator().manual_seed(plan['augmentation_seed'])
        loader = DataLoader(PlaceImages(plan['views']), batch_sampler=plan['batches'],
                            num_workers=10, pin_memory=True, generator=generator)
        epoch_loss = 0.
        for places, labels in loader:
            images = places.flatten(0, 1).cuda(non_blocking=True)
            labels = labels.flatten().cuda(non_blocking=True)
            n = len(labels)
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                triples = [extract(front, c, front_name, coarse=True) for c in images.split(CHUNK)]
            raw, prior, coarse = [torch.cat(list(group)) for group in zip(*triples)]
            del triples, images
            with torch.no_grad(), torch.autocast('cuda', enabled=False):
                partners = mine(coarse, labels)
            optimizer.zero_grad(set_to_none=True)
            lr = learning_rate(step+1, total)
            for group in optimizer.param_groups:
                group['lr'] = lr
            value = torch.zeros((), device='cuda')
            with torch.autocast('cuda', enabled=False):
                for anchors in torch.arange(n, device='cuda').split(ANCHORS):
                    loss, _ = chunk_loss(head, raw, prior, partners, anchors, n, grid=(16,16))
                    loss.backward()
                    value += loss.detach()
                grad = torch.nn.utils.clip_grad_norm_(head.parameters(), TRAINING_PROTOCOL['grad_clip'],
                                                      error_if_nonfinite=True)
                optimizer.step()
                head.constrain()
            step += 1
            batch_loss = float(value)
            assert np.isfinite(batch_loss)
            epoch_loss += batch_loss
            if step == 1 or step % 50 == 0:
                status('training', arm=arm, epoch=epoch, step=step, total=total,
                       loss=batch_loss, lr=lr)
        rows.append(dict(epoch=epoch, step=step, loss=epoch_loss/len(loader)))
        write_json(dest / 'epoch_metrics.json', rows)
    assert step == total
    torch.cuda.synchronize()
    stats = dict(head.report(), steps=step, epochs=2, minutes=(time.monotonic()-start)/60,
                 peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
                 peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20)
    path = dest / 'epoch2_final.tmp'
    torch.save(head.state_dict(), path)
    path.replace(dest / 'epoch2_final.pt')
    write_json(dest / 'train_summary.json', stats)


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'schedule':
        schedule()
    elif mode == 'pca':
        fit(sys.argv[2])
    elif mode == 'train':
        train(sys.argv[2])
    else:
        raise ValueError(mode)
