"""Train an RLinf OpenPI policy on ESI's indexed windows."""
import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
from shutil import copyfile
import sys
from types import MethodType

from data_processing.openpi_loader.dataset import IndexedDataset, TransformedDataset, policy_image
from data_processing.openpi_loader.loader import ProcessRowSampler
from data_processing.sampling.sampler import HierarchicalSampler
from data_processing.subtasks.io import digest, read, write
from data_processing.training_index.build import checksum


def model_config(checkpoint, embodiment):
    from rpent.robots.components.pi05_vla_server import PI05_EMBODIMENTS, build_model_cfg

    return build_model_cfg(str(checkpoint), PI05_EMBODIMENTS[embodiment])


def norm_path(config):
    assets = config.data.assets
    return Path(assets.assets_dir or config.assets_dirs) / (assets.asset_id or config.data.repo_id) / 'norm_stats.json'


def inspect_checkpoint(checkpoint, embodiment):
    from rlinf.models.embodiment.openpi.checkpoint import resolve_full_weights, resolve_model_safetensors
    from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config

    path = Path(checkpoint).expanduser().resolve()
    model = model_config(path, embodiment)
    config = get_openpi_config(model.openpi.config_name, model_path=str(path))
    norm = norm_path(config)
    weights = resolve_full_weights(path) or resolve_model_safetensors(path)
    if weights is None:
        raise FileNotFoundError(f'No RLinf checkpoint at {path}')
    weights_hash = checksum(weights)
    if weights.name.endswith('.safetensors.index.json'):
        shards = set(read(weights)['weight_map'].values())
        weights_hash = digest(dict(index=weights_hash, shards={name: checksum(weights.parent/name) for name in shards}))
    fingerprint = digest({'weights': weights_hash, 'norm_stats': checksum(norm)})
    return dict(checkpoint=str(path), norm_stats=str(norm), checkpoint_sha256=fingerprint,
                config=config.name, embodiment=embodiment, action_horizon=config.model.action_horizon,
                action_dim=model.action_dim)


def read_sample(observation, state, actions, _instruction, _path, *, cameras):
    images = {camera['sample_key']: policy_image(observation[f"cameras/{camera['name']}/rgb"], camera)
              for camera in cameras.values()}
    return dict(images, state=state, actions=actions)


def collate(samples):
    from torch.utils.data import default_collate

    batch = default_collate(samples)
    actions, mask = batch.pop('actions'), batch.pop('action_loss_mask')
    batch.pop('sample_id')
    return dict(observation=batch, actions=actions, action_loss_mask=mask)


def masked_sft_forward(model, data):
    observation = model._observation_to_device(data['observation'])
    actions = model._actions_to_device(data['actions'])
    loss = model.compute_loss(observation, actions, train=True).mean(dim=-1)
    mask = data['action_loss_mask'].to(loss.device)
    return (loss.masked_fill(~mask, 0).sum(dim=-1) / mask.sum(dim=-1)).mean()


def mixed_precision_grad_norm(params, norm_type, zero, device):
    import torch

    # Keep only the per-gradient FP32 norms, so sharded gradients stay in their original dtype.
    norms = [torch.linalg.vector_norm(param.grad.detach(), norm_type, dtype=torch.float32)
             for param in params if param.grad is not None]
    return torch.linalg.vector_norm(torch.stack(norms), norm_type).to(device) if norms else zero


def run(config):
    import torch
    from omegaconf import OmegaConf
    from torchdata.stateful_dataloader import StatefulDataLoader
    from rlinf.config import validate_cfg
    from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config
    from rlinf.runners.sft_runner import SFTRunner
    from rlinf.scheduler import Cluster
    from rlinf.utils.placement import HybridComponentPlacement
    from rlinf.workers.sft.fsdp_vla_sft_worker import FSDPVlaSftWorker

    class IndexedSftWorker(FSDPVlaSftWorker):
        def build_dataloader(self, data_paths, eval_dataset=False):
            model, data = self.cfg.actor.model, self.cfg.data
            dataset = IndexedDataset(data_paths, cache_episodes=data.cache_episodes,
                instruction_mode=data.instruction_mode, action_dim=model.action_dim, state_dim=None,
                read_sample=read_sample)
            openpi = get_openpi_config(model.openpi.config_name, model_path=model.model_path,
                                       data_kwargs=model.openpi_data)
            if dataset.horizon != openpi.model.action_horizon:
                raise ValueError('ESI training horizon differs from the loaded OpenPI model')
            transforms = openpi.data.create(openpi.assets_dirs, openpi.model)
            sampling = HierarchicalSampler(data_paths, OmegaConf.to_container(data.sampling))
            draws = ProcessRowSampler(sampling, self.cfg.runner.max_steps * self.global_batch_size,
                self.global_batch_size, self.micro_batch_size * self._world_size, self._world_size, self._rank)
            loader = StatefulDataLoader(TransformedDataset(dataset, transforms), sampler=draws,
                batch_size=self.micro_batch_size, drop_last=True, num_workers=data.num_workers,
                multiprocessing_context='spawn' if data.num_workers else None, collate_fn=collate)
            return loader, transforms

        def model_provider_func(self):
            torch.manual_seed(self.cfg.actor.seed)
            if self._world_size > 1:
                from rlinf.hybrid_engines.fsdp.strategy import fsdp

                fsdp.get_grad_norm_for_mixed_precision = mixed_precision_grad_norm
            model = super().model_provider_func()
            # Keep RLinf's wrapped forward, optimizer, and checkpoint writer.
            model.sft_forward = MethodType(masked_sft_forward, model)
            return model

    training, opt = config['training'], config['optimizer']
    devices = config['parallelism']['num_devices']
    output = Path(config['output']).resolve()
    steps = training['num_steps']
    embodiment = config['embodiment']
    model = model_config(config['base_checkpoint'], embodiment)
    model.openpi.task = 'sft'
    model.precision = 'bf16'
    model.openpi_data = {'norm_stats_path': config['norm_stats']}
    cfg = validate_cfg(OmegaConf.create({
        'cluster': dict(num_nodes=1, component_placement={'actor': f'0-{devices - 1}'}),
        'runner': dict(task_type='sft', max_epochs=-1, max_steps=steps, val_check_interval=-1,
                       save_interval=steps, logger=dict(log_path=str(output.parent),
                                                       experiment_name=output.name, logger_backends=[])),
        'actor': dict(group_name=f'esi-{output.parent.name}', training_backend='fsdp',
            model=model, seed=training['seed'], micro_batch_size=training['micro_batch_size'] // devices,
            global_batch_size=training['batch_size'],
            optim=dict(lr=opt['learning_rate'], adam_beta1=opt['b1'], adam_beta2=opt['b2'],
                       adam_eps=opt['eps'], weight_decay=opt['weight_decay'], clip_grad=opt['clip_gradient_norm'],
                       lr_scheduler='openpi_cosine', lr_warmup_steps=min(steps-1, opt['warmup_steps']),
                       total_training_steps=steps, min_lr=opt['end_learning_rate']),
            fsdp_config=dict(strategy='fsdp', sharding_strategy='full_shard' if devices > 1 else 'no_shard',
                             use_orig_params=True, gradient_checkpointing=devices == 1, mixed_precision={})),
        'data': dict(train_data_paths=config['index_root'],
                     sampling=config['sampling'], num_workers=training['num_workers'],
                     cache_episodes=training['cache_episodes'], instruction_mode=config['conditioning']['mode']),
    }))
    cluster = Cluster(cluster_cfg=cfg.cluster)
    placement = HybridComponentPlacement(cfg, cluster).get_strategy('actor')
    actor = IndexedSftWorker.create_group(cfg).launch(cluster, name=cfg.actor.group_name,
                                                     placement_strategy=placement)
    runner = SFTRunner(cfg=cfg, actor=actor)
    runner.init_workers()
    runner.run()

    checkpoint = output/'checkpoints'/f'global_step_{runner.global_step}'
    norm = norm_path(get_openpi_config(model.openpi.config_name, model_path=str(checkpoint)))
    norm.parent.mkdir(parents=True, exist_ok=True)
    copyfile(config['norm_stats'], norm)
    write(output/'result.json', dict(status='completed', step=runner.global_step,
                                      **inspect_checkpoint(checkpoint, embodiment)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    inspect = commands.add_parser('inspect')
    inspect.add_argument('--checkpoint', required=True)
    inspect.add_argument('--embodiment', required=True)
    train = commands.add_parser('run')
    train.add_argument('--config', required=True)
    args = parser.parse_args()
    if args.command == 'inspect':
        with redirect_stdout(sys.stderr):
            policy = inspect_checkpoint(args.checkpoint, args.embodiment)
        print(json.dumps(policy))
    else:
        run(read(args.config))


if __name__ == '__main__':
    # Ray's spawned loader workers resolve callbacks by their importable module.
    from data_processing.training.rlinf import main

    main()
