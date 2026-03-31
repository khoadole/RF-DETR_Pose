from __future__ import annotations

import math
from typing import Dict, Iterable, List, Tuple

import torch


def _weighted_total_loss(losses: Dict[str, torch.Tensor], weight_dict: Dict[str, float]) -> torch.Tensor:
    total = torch.zeros((), device=next(iter(losses.values())).device)
    for k, v in losses.items():
        if k in weight_dict:
            total = total + v * weight_dict[k]
    return total


def train_one_epoch(
    model,
    criterion,
    data_loader,
    optimizer,
    device,
    epoch,
    max_norm: float = 0.1,
    scaler=None,
):
    model.train()
    criterion.train()

    stats: Dict[str, float] = {}
    device_type = "cuda" if str(device).startswith("cuda") else "cpu"

    for it, (samples, targets) in enumerate(data_loader):
        samples = samples.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        use_amp = scaler is not None and device_type == "cuda"
        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            outputs = model(samples)
            losses = criterion(outputs, targets)
            loss = _weighted_total_loss(losses, criterion.weight_dict)

        optimizer.zero_grad(set_to_none=True)
        if scaler is not None and device_type == "cuda":
            scaler.scale(loss).backward()
            if max_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if max_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            optimizer.step()

        stats = {k: float(v.detach().item()) for k, v in losses.items() if k in criterion.weight_dict}
        stats["loss_total"] = float(loss.detach().item())
        stats["lr"] = float(optimizer.param_groups[0]["lr"])

        print(
            f"Epoch {epoch:03d} | Iter {it + 1:04d}/{len(data_loader):04d} | "
            f"loss={stats['loss_total']:.4f} | "
            f"loss_ce={stats.get('loss_ce', 0.0):.4f} | "
            f"loss_kpts={stats.get('loss_keypoints', 0.0):.4f} | "
            f"lr={stats['lr']:.2e}"
        )

    return stats


def build_optimizer(model, lr: float = 1e-4, weight_decay: float = 1e-4):
    backbone_params = [p for n, p in model.named_parameters() if "backbone" in n and p.requires_grad]
    head_params = [p for n, p in model.named_parameters() if "backbone" not in n and p.requires_grad]
    return torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": lr * 0.1},
            {"params": head_params, "lr": lr},
        ],
        weight_decay=weight_decay,
    )


def build_lr_scheduler(optimizer, num_epochs: int, warmup_epochs: int = 5):
    def lr_lambda(epoch: int):
        if epoch < warmup_epochs:
            return float(epoch) / float(max(1, warmup_epochs))
        progress = float(epoch - warmup_epochs) / float(max(1, num_epochs - warmup_epochs))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
