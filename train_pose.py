import argparse
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from src.rfdetr.datasets.pose_dataset import COCOPoseDataset, collate_fn
from src.rfdetr.engine.train_pose import build_lr_scheduler, build_optimizer, train_one_epoch
from src.rfdetr.models.backbone import build_backbone
from src.rfdetr.models.dual_query_rfdetrpose import DualQueryRFDETRPose
from src.rfdetr.models.pose_criterion import DualQueryCriterion, PoseHungarianMatcher


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num_queries", type=int, default=300)
    parser.add_argument("--num_classes", type=int, default=1300)
    parser.add_argument("--output_dir", default="outputs/")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--amp", action="store_true", help="Mixed precision training")
    return parser.parse_args()


def build_model_and_criterion(args):
    projector_scale = ["P3", "P4", "P5"]

    backbone = build_backbone(
        encoder="dinov2_windowed_small",
        vit_encoder_num_layers=12,
        pretrained_encoder=None,
        window_block_indexes=None,
        drop_path=0.0,
        out_channels=256,
        out_feature_indexes=[3, 6, 9, 12],
        projector_scale=projector_scale,
        use_cls_token=False,
        hidden_dim=256,
        position_embedding="sine",
        freeze_encoder=False,
        layer_norm=False,
        target_shape=(640, 640),
        rms_norm=False,
        backbone_lora=False,
        force_no_pretrain=True,
        gradient_checkpointing=False,
        load_dinov2_weights=False,
        patch_size=16,
        num_windows=2,
        positional_encoding_size=40,
    )

    model = DualQueryRFDETRPose(
        backbone=backbone,
        num_classes=args.num_classes,
        num_queries=args.num_queries,
        num_feature_levels=len(projector_scale),
    ).to(args.device)

    matcher = PoseHungarianMatcher(cost_class=2.0, cost_bbox=5.0, cost_giou=2.0, cost_keypoint=5.0)
    weight_dict = {
        "loss_ce": 2.0,
        "loss_bbox": 5.0,
        "loss_giou": 2.0,
        "loss_keypoints": 5.0,
        "loss_lqe": 1.0,
    }

    aux_weight_dict = {}
    for i in range(5):
        aux_weight_dict.update({f"{k}_{i}": v for k, v in weight_dict.items()})
    aux_weight_dict.update({f"{k}_enc": v for k, v in weight_dict.items() if k in ["loss_ce", "loss_bbox"]})
    weight_dict.update(aux_weight_dict)

    criterion = DualQueryCriterion(
        num_classes=args.num_classes,
        matcher=matcher,
        weight_dict=weight_dict,
    ).to(args.device)

    return model, criterion


def main():
    args = get_args()
    os.makedirs(args.output_dir, exist_ok=True)

    model, criterion = build_model_and_criterion(args)
    optimizer = build_optimizer(model, lr=args.lr)
    scheduler = build_lr_scheduler(optimizer, args.epochs)

    use_cuda_amp = args.amp and str(args.device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda") if use_cuda_amp else None

    train_dataset = COCOPoseDataset(
        img_dir=os.path.join(args.data_dir, "train2017"),
        ann_file=os.path.join(args.data_dir, "annotations", "person_keypoints_train2017.json"),
    )
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    start_epoch = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=args.device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        print(f"Resumed from epoch {start_epoch}")

    for epoch in range(start_epoch, args.epochs):
        stats = train_one_epoch(
            model,
            criterion,
            train_loader,
            optimizer,
            args.device,
            epoch,
            scaler=scaler,
        )
        scheduler.step()

        ckpt_path = os.path.join(args.output_dir, f"checkpoint_epoch{epoch:03d}.pth")
        torch.save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "stats": stats,
            },
            ckpt_path,
        )

        print(
            f"Epoch {epoch:03d} | "
            f"loss={stats['loss_total']:.4f} | "
            f"loss_ce={stats.get('loss_ce', 0):.4f} | "
            f"loss_kpts={stats.get('loss_keypoints', 0):.4f} | "
            f"lr={stats['lr']:.2e}"
        )


if __name__ == "__main__":
    main()
