import sys
import types
from pathlib import Path
from types import SimpleNamespace

import torch
import transformers
from torch import nn

if not hasattr(transformers, "BackboneConfigMixin") or not hasattr(transformers, "BackboneMixin"):
    from transformers.utils.backbone_utils import BackboneConfigMixin, BackboneMixin

    transformers.BackboneConfigMixin = BackboneConfigMixin
    transformers.BackboneMixin = BackboneMixin

stub_mod = types.ModuleType("rfdetr.models.backbone.dinov2_with_windowed_attn")


class WindowedDinov2WithRegistersConfig:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class WindowedDinov2WithRegistersBackbone(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        hidden_size = int(getattr(config, "hidden_size", 384))
        self.proj = nn.Conv2d(3, hidden_size, kernel_size=1)

    @classmethod
    def from_pretrained(cls, *args, config=None, **kwargs):
        return cls(config)

    def forward(self, x):
        bsz, _, h, w = x.shape
        patch = int(getattr(self.config, "patch_size", 16))
        out_h = max(h // patch, 1)
        out_w = max(w // patch, 1)
        feat = nn.functional.interpolate(self.proj(x), size=(out_h, out_w), mode="bilinear", align_corners=False)
        num_feats = len(getattr(self.config, "out_features", ["stage0", "stage1", "stage2", "stage3"]))
        return (tuple(feat for _ in range(num_feats)),)


stub_mod.WindowedDinov2WithRegistersConfig = WindowedDinov2WithRegistersConfig
stub_mod.WindowedDinov2WithRegistersBackbone = WindowedDinov2WithRegistersBackbone
sys.modules["rfdetr.models.backbone.dinov2_with_windowed_attn"] = stub_mod

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rfdetr.models.dual_query_rfdetrpose import build_dual_query_rfdetrpose
from rfdetr.models.pose_criterion import DualQueryCriterion, PoseHungarianMatcher
from rfdetr.utilities.tensors import nested_tensor_from_tensor_list


def _build_args():
    return SimpleNamespace(
        encoder="dinov2_windowed_small",
        vit_encoder_num_layers=12,
        pretrained_encoder=None,
        window_block_indexes=None,
        drop_path=0.0,
        hidden_dim=256,
        out_feature_indexes=[3, 6, 9, 12],
        projector_scale=["P3", "P4", "P5"],
        use_cls_token=False,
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
        num_classes=1300,
        num_queries=300,
        num_keypoints=17,
        num_decoder_layers=6,
        decoder_ffn_dim=1024,
        decoder_nhead=8,
        decoder_npoints=4,
        decoder_dropout=0.1,
        detach_references=True,
    )


def _base_weight_key(key, weight_dict):
    if key in weight_dict:
        return key
    if key.endswith("_enc"):
        cand = key[:-4]
        return cand if cand in weight_dict else None
    stem, tail = key.rsplit("_", 1) if "_" in key else (key, "")
    if tail.isdigit() and stem in weight_dict:
        return stem
    return None


def test_criterion():
    args = _build_args()
    model = build_dual_query_rfdetrpose(args)
    model.eval()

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
    criterion = DualQueryCriterion(
        num_classes=1300,
        matcher=matcher,
        weight_dict=weight_dict,
        focal_alpha=0.25,
    )

    bsz, channels, height, width = 2, 3, 640, 640
    imgs = [torch.rand(channels, height, width) for _ in range(bsz)]
    samples = nested_tensor_from_tensor_list(imgs)

    targets = []
    for _ in range(bsz):
        num_gt = 3
        targets.append(
            {
                "labels": torch.randint(0, 1300, (num_gt,)),
                "boxes": torch.rand(num_gt, 4),
                "keypoints": torch.cat(
                    [
                        torch.rand(num_gt, 17, 2),
                        torch.randint(0, 3, (num_gt, 17, 1)).float(),
                    ],
                    dim=-1,
                ),
            }
        )

    with torch.no_grad():
        outputs = model(samples)

    losses = criterion(outputs, targets)

    expected_keys = [
        "loss_ce",
        "loss_bbox",
        "loss_giou",
        "loss_keypoints",
        "loss_lqe",
        "loss_ce_0",
        "loss_bbox_0",
        "loss_keypoints_0",
        "loss_ce_enc",
        "loss_bbox_enc",
    ]

    for key in expected_keys:
        val = losses.get(key)
        assert val is not None, f"MISSING: {key}"
        assert torch.isfinite(val), f"NOT FINITE: {key} = {val}"
        print(f"{key}: {val.item():.4f}")

    total = 0.0
    for k, v in losses.items():
        base = _base_weight_key(k, weight_dict)
        if base is not None:
            total = total + v * weight_dict[base]

    print(f"\nTotal weighted loss: {float(total):.4f}")
    print("ALL CRITERION CHECKS PASSED")


if __name__ == "__main__":
    test_criterion()
