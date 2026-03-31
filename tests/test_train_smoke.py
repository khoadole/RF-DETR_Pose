import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rfdetr.engine.train_pose import build_optimizer
from rfdetr.models.backbone import build_backbone
from rfdetr.models.dual_query_rfdetrpose import DualQueryRFDETRPose
from rfdetr.models.pose_criterion import DualQueryCriterion, PoseHungarianMatcher
from rfdetr.utilities.tensors import nested_tensor_from_tensor_list


def build_model_and_criterion():
    args = SimpleNamespace(
        num_classes=1300,
        num_queries=300,
    )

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
        num_feature_levels=3,
    )

    matcher = PoseHungarianMatcher(
        cost_class=2.0,
        cost_bbox=5.0,
        cost_giou=2.0,
        cost_keypoint=5.0,
    )
    weight_dict = {
        "loss_ce": 2.0,
        "loss_bbox": 5.0,
        "loss_giou": 2.0,
        "loss_keypoints": 5.0,
        "loss_lqe": 1.0,
    }
    for i in range(5):
        for k, v in list(weight_dict.items()):
            if "_" in k:
                continue
            weight_dict[f"{k}_{i}"] = v
    weight_dict["loss_ce_enc"] = weight_dict["loss_ce"]
    weight_dict["loss_bbox_enc"] = weight_dict["loss_bbox"]

    criterion = DualQueryCriterion(
        num_classes=args.num_classes,
        matcher=matcher,
        weight_dict=weight_dict,
    )

    return model, criterion


def test_train_smoke():
    model, criterion = build_model_and_criterion()

    def dummy_loader():
        for _ in range(3):
            imgs = [torch.rand(3, 640, 640) for _ in range(2)]
            samples = nested_tensor_from_tensor_list(imgs)
            targets = [
                {
                    "labels": torch.randint(0, 1300, (3,)),
                    "boxes": torch.rand(3, 4).clamp(0.1, 0.9),
                    "keypoints": torch.cat(
                        [
                            torch.rand(3, 17, 2),
                            torch.randint(0, 3, (3, 17, 1)).float(),
                        ],
                        dim=-1,
                    ),
                }
                for _ in range(2)
            ]
            yield samples, targets

    optimizer = build_optimizer(model, lr=1e-4)
    model.train()
    criterion.train()

    for i, (samples, targets) in enumerate(dummy_loader()):
        outputs = model(samples)
        losses = criterion(outputs, targets)
        loss = sum(losses[k] * criterion.weight_dict[k] for k in losses if k in criterion.weight_dict)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
        optimizer.step()

        print(
            f"Iteration {i+1}/3 | loss={loss.item():.4f} | "
            f"loss_kpts={losses['loss_keypoints'].item():.4f}"
        )
        assert torch.isfinite(loss), f"Loss is not finite at iter {i+1}"

    print("\nTRAINING SMOKE TEST PASSED — sẵn sàng train real data")


if __name__ == "__main__":
    test_train_smoke()
