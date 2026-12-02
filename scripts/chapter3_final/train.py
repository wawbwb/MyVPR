import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(os.environ.get('MYVPR_ROOT', Path(__file__).resolve().parents[2])).resolve()
OUT = Path(os.environ.get('MYVPR_RUN_DIR', ROOT/'logs/chapter3_final')).resolve()
OUT.relative_to(ROOT/'logs')
OUT.mkdir(parents=True, exist_ok=True)
SRC = Path(os.environ.get('SALAD_SOURCE', ROOT/'logs/salad_official_repro_server2_20261201/source')).resolve()
TORCH_CACHE = ROOT/'.cache/torch'
sys.path.insert(0,str(ROOT))
os.environ['TORCH_HOME'] = str(TORCH_CACHE)


def writable(path):
    if not isinstance(path, int):
        path = Path(os.fsdecode(path)).resolve()
        if path != Path('/dev/null') and not path.is_relative_to(OUT):
            raise PermissionError(f'Write outside experiment: {path}')


def audit(event, args):
    if event == 'open':
        name, mode, flags = args
        if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC):
            writable(name)
    elif event in ('os.mkdir', 'os.remove', 'os.rmdir'):
        writable(args[0])
    elif event == 'os.rename':
        writable(args[0])
        writable(args[1])


sys.addaudithook(audit)
sys.path.insert(0, str(SRC))
os.chdir(SRC)
import pytorch_lightning as pl
import torch

from dataloaders.GSVCitiesDataloader import GSVCitiesDataModule
from vpr_model import VPRModel
from mechanisms import ADDED, ARMS, arm_loss, configure_arm, scdn_layers


def dump(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False))
    temp.replace(path)


def params():
    return dict(backbone_arch='dinov2_vitb14',
                backbone_config=dict(num_trainable_blocks=4, return_token=True, norm_layer=True),
                agg_arch='SALAD',
                agg_config=dict(num_channels=768, num_clusters=64, cluster_dim=128, token_dim=256),
                lr=6e-5, optimizer='adamw', weight_decay=9.5e-9, momentum=0.9,
                lr_sched='linear', lr_sched_args=dict(start_factor=1, end_factor=0.2, total_iters=4000),
                loss_name='MultiSimilarityLoss', miner_name='MultiSimilarityMiner',
                miner_margin=0.1, faiss_gpu=False)


class Experiment(VPRModel):
    metrics = ('L_MS', 'R_CD')

    def __init__(self, arm, dest):
        super().__init__(**params())
        self.arm = arm
        self.dest = dest
        dino = self.backbone.model
        dino.requires_grad_(False)
        dino.blocks[-4:].requires_grad_(True)
        dino.norm.requires_grad_(True)
        configure_arm(self, arm)
        self.epoch_metrics = []
        self.step0 = {'added_parameters': ADDED[arm]}

    def set_telemetry(self, active):
        for layer in scdn_layers(self):
            layer.collect = active

    def clear_telemetry(self):
        for layer in scdn_layers(self):
            layer.telemetry = None

    def check_322(self):
        self.eval()
        self.set_telemetry(True)
        try:
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
                desc = self(torch.zeros(1, 3, 322, 322, device=self.device))
                assert desc.shape == (1, 8448) and torch.isfinite(desc).all()
                self.step0['autocast_322_forward_finite'] = True
        finally:
            self.set_telemetry(False)
            self.clear_telemetry()
            self.train()

    def on_train_start(self):
        self.check_322()
        torch.cuda.reset_peak_memory_stats()
        self.started = time.monotonic()

    def on_train_epoch_start(self):
        self.metric_total = torch.zeros(2, dtype=torch.float64, device=self.device)
        self.metric_batches = 0

    def batch_loss(self, batch, first):
        places, labels = batch
        images, labels = places.flatten(0, 1), labels.flatten()
        if first:
            self.set_telemetry(True)
        try:
            loss, values, checks = arm_loss(self, self.arm, images, labels, check=first)
        finally:
            if first:
                self.set_telemetry(False)
                self.clear_telemetry()
        assert torch.isfinite(values).all()
        if first:
            assert torch.isfinite(loss) and images.shape == (240, 3, 224, 224)
            self.step0.update(zip(self.metrics, values.tolist()))
            self.step0.update(checks, total_loss=float(loss.detach()), actual_batch_images=240,
                              autocast_224_forward_finite=True)
        return loss, values

    def training_step(self, batch, batch_idx):
        loss, values = self.batch_loss(batch, self.global_step == 0)
        self.metric_total += values
        self.metric_batches += 1
        self.log('loss', loss, logger=True)
        return {'loss': loss}

    def check_backward(self):
        grads = [p.grad.detach() for p in self.parameters() if p.grad is not None]
        assert grads
        maxima = torch.stack(torch._foreach_norm(grads, float('inf')))
        assert torch.isfinite(maxima).all() and maxima.max() > 0
        self.step0['backward_finite'] = True

    def on_after_backward(self):
        if self.global_step == 0:
            self.check_backward()
            dump(self.dest / 'step0.json', self.step0)
            print('STEP0', self.step0, flush=True)

    def on_train_epoch_end(self):
        super().on_train_epoch_end()
        row = dict(zip(self.metrics, (self.metric_total / self.metric_batches).tolist()))
        row.update(epoch=self.current_epoch + 1, batches=self.metric_batches)
        self.epoch_metrics.append(row)
        dump(self.dest / 'bcd_epoch_metrics.json', self.epoch_metrics)
        print('BCD_EPOCH', row, flush=True)


def preflight(model, dm, dest):
    model.cuda().train()
    model.check_322()
    batch = tuple(value.cuda(non_blocking=True) for value in next(iter(dm.train_dataloader())))
    with torch.autocast('cuda', dtype=torch.float16):
        loss, _ = model.batch_loss(batch, first=True)
    torch.cuda.amp.GradScaler().scale(loss).backward()
    model.check_backward()
    record = dict(model.step0, optimizer_steps=0)
    dump(dest / 'preflight.json', record)
    print('PREFLIGHT', record, flush=True)


def main():
    arm = sys.argv[1]
    assert arm in ARMS
    dest = OUT / arm
    dest.mkdir(parents=True, exist_ok=True)
    assert not (dest / 'epoch4_final.pt').exists()
    assert (TORCH_CACHE / 'hub/checkpoints/dinov2_vitb14_pretrain.pth').is_file()
    original_hub = torch.hub.load

    def cached_hub(repo, *args, **kwargs):
        if repo != 'facebookresearch/dinov2':
            raise ValueError(repo)
        return original_hub(str(TORCH_CACHE / 'hub/facebookresearch_dinov2_main'),
                            *args, source='local', **kwargs)
    torch.hub.load = cached_hub
    def cached_weight(url, **kwargs):
        if not url.endswith("/dinov2_vitb14_pretrain.pth"):
            raise ValueError(url)
        return torch.load(TORCH_CACHE / "hub/checkpoints/dinov2_vitb14_pretrain.pth", map_location="cpu")
    torch.hub.load_state_dict_from_url = cached_weight

    pl.seed_everything(42, workers=True)
    dm = GSVCitiesDataModule(batch_size=60, img_per_place=4, min_img_per_place=4,
                            shuffle_all=False, random_sample_from_each_place=True,
                            image_size=(224, 224), num_workers=10, show_data_stats=True,
                            val_set_names=[])
    model = Experiment(arm, dest)
    if "--preflight" in sys.argv[2:]:
        return preflight(model, dm, dest)
    trainer = pl.Trainer(accelerator='gpu', devices=1, num_nodes=1, precision='16-mixed',
                         max_epochs=4, num_sanity_val_steps=0, limit_val_batches=0,
                         default_root_dir=str(dest), enable_checkpointing=False,
                         reload_dataloaders_every_n_epochs=1, log_every_n_steps=20)
    trainer.fit(model=model, datamodule=dm)
    assert trainer.current_epoch == 4 and trainer.global_step == 4168
    torch.cuda.synchronize()
    stats = dict(epochs=trainer.current_epoch, steps=trainer.global_step,
                 train_minutes=(time.monotonic()-model.started)/60,
                 peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
                 peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,
                 inference_added_parameters=ADDED[arm])
    tmp = dest / 'epoch4_final.tmp'
    torch.save(model.state_dict(), tmp)
    tmp.replace(dest / 'epoch4_final.pt')
    dump(dest / 'train_summary.json', stats)


if __name__ == '__main__':
    main()
