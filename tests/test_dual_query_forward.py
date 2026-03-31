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

from src.rfdetr.models.dual_query_rfdetrpose import build_dual_query_rfdetrpose
from src.rfdetr.utilities.tensors import nested_tensor_from_tensor_list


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


def test_forward():
    args = _build_args()
    model = build_dual_query_rfdetrpose(args)

    model.eval()
    bsz, channels, height, width = 2, 3, 640, 640
    imgs = [torch.rand(channels, height, width) for _ in range(bsz)]
    samples = nested_tensor_from_tensor_list(imgs)

    with torch.no_grad():
        out = model(samples)

    checks = [
        ("pred_logits shape", tuple(out["pred_logits"].shape), (bsz, 300, 1300)),
        ("pred_boxes shape", tuple(out["pred_boxes"].shape), (bsz, 300, 4)),
        ("pred_keypoints shape", tuple(out["pred_keypoints"].shape), (bsz, 300, 17, 2)),
        ("pred_lqe shape", tuple(out["pred_lqe"].shape), (bsz, 300, 1)),
        ("aux_outputs len", len(out["aux_outputs"]), 5),
        ("enc pred_keypoints shape", tuple(out["enc_outputs"]["pred_keypoints"].shape), (bsz, 300, 17, 2)),
        (
            "pred_boxes in [0,1]",
            bool(out["pred_boxes"].min() >= 0 and out["pred_boxes"].max() <= 1),
            True,
        ),
        (
            "pred_kpts in [0,1]",
            bool(out["pred_keypoints"].min() >= 0 and out["pred_keypoints"].max() <= 1),
            True,
        ),
    ]

    all_pass = True
    for name, got, expected in checks:
        ok = got == expected
        print(f"{'PASS' if ok else '❌ FAIL'} | {name}: got {got}, expected {expected}")
        if not ok:
            all_pass = False

    if all_pass:
        print("\nALL CHECKS PASSED — model sẵn sàng cho bước Loss/Criterion")
    else:
        raise AssertionError("Smoke test FAILED — xem chi tiết ở trên")


if __name__ == "__main__":
    test_forward()
