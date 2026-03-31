"""
COCO Keypoints Dataset for RF-DETR-Pose.

Drop this file into:  src/rfdetr/datasets/coco_pose.py

Then in src/rfdetr/datasets/__init__.py add:
    from rfdetr.datasets.coco_pose import build_coco_pose, coco_pose_collate_fn

Expected target format per image:
    labels    : (N,)       int64   – all 0  (person)
    boxes     : (N, 4)     float32 – cxcywh normalised [0, 1]
    keypoints : (N, 17, 3) float32 – [x, y, v] xy normalised [0, 1], v ∈ {0, 1, 2}
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter
from pycocotools.coco import COCO
from torch.utils.data import DataLoader, Dataset

from src.rfdetr.utilities.tensors import nested_tensor_from_tensor_list

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

# COCO 17-keypoint flip pairs: (left_idx, right_idx) — 0-indexed
COCO_FLIP_PAIRS: List[Tuple[int, int]] = [
    (1, 2),    # left_eye   ↔ right_eye
    (3, 4),    # left_ear   ↔ right_ear
    (5, 6),    # left_shoulder ↔ right_shoulder
    (7, 8),    # left_elbow ↔ right_elbow
    (9, 10),   # left_wrist ↔ right_wrist
    (11, 12),  # left_hip   ↔ right_hip
    (13, 14),  # left_knee  ↔ right_knee
    (15, 16),  # left_ankle ↔ right_ankle
]

# ImageNet normalisation
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


# ─────────────────────────────────────────────────────────────────────────────
# Low-level helpers
# ─────────────────────────────────────────────────────────────────────────────

def _to_tensor_and_normalise(img: Image.Image) -> torch.Tensor:
    """PIL → float32 CHW tensor, ImageNet-normalised."""
    arr = np.asarray(img, dtype=np.float32) / 255.0          # HWC [0,1]
    arr = (arr - np.array(IMAGENET_MEAN)) / np.array(IMAGENET_STD)
    return torch.from_numpy(arr).permute(2, 0, 1).float()    # CHW


def _resize_image_and_targets(
    img: Image.Image,
    boxes_xyxy: np.ndarray,    # (N, 4) absolute xyxy
    kpts: np.ndarray,          # (N, 17, 3)  absolute xy + visibility
    target_size: Tuple[int, int],  # (H, W)
) -> Tuple[Image.Image, np.ndarray, np.ndarray]:
    """Resize PIL image + annotations to target_size without letterboxing."""
    orig_w, orig_h = img.size          # PIL: (width, height)
    tgt_h, tgt_w = target_size

    img = img.resize((tgt_w, tgt_h), Image.BILINEAR)

    scale_x = tgt_w / orig_w
    scale_y = tgt_h / orig_h

    if len(boxes_xyxy):
        boxes_xyxy = boxes_xyxy.copy()
        boxes_xyxy[:, [0, 2]] *= scale_x
        boxes_xyxy[:, [1, 3]] *= scale_y

    if len(kpts):
        kpts = kpts.copy()
        kpts[:, :, 0] *= scale_x
        kpts[:, :, 1] *= scale_y

    return img, boxes_xyxy, kpts


def _hflip_image_and_targets(
    img: Image.Image,
    boxes_xyxy: np.ndarray,   # (N, 4) absolute xyxy
    kpts: np.ndarray,          # (N, 17, 3) absolute xy + visibility
    flip_pairs: List[Tuple[int, int]],
) -> Tuple[Image.Image, np.ndarray, np.ndarray]:
    """Horizontal flip with correct left↔right keypoint swap."""
    w, _ = img.size
    img = img.transpose(Image.FLIP_LEFT_RIGHT)

    if len(boxes_xyxy):
        boxes_xyxy = boxes_xyxy.copy()
        x1 = boxes_xyxy[:, 0].copy()
        x2 = boxes_xyxy[:, 2].copy()
        boxes_xyxy[:, 0] = w - x2
        boxes_xyxy[:, 2] = w - x1

    if len(kpts):
        kpts = kpts.copy()
        kpts[:, :, 0] = w - kpts[:, :, 0]   # flip x
        for left, right in flip_pairs:
            kpts[:, [left, right], :] = kpts[:, [right, left], :]

    return img, boxes_xyxy, kpts


def _xyxy_to_cxcywh_norm(boxes: np.ndarray, img_w: int, img_h: int) -> np.ndarray:
    """Absolute xyxy → cxcywh normalised [0, 1]."""
    cx = (boxes[:, 0] + boxes[:, 2]) / 2 / img_w
    cy = (boxes[:, 1] + boxes[:, 3]) / 2 / img_h
    bw = (boxes[:, 2] - boxes[:, 0]) / img_w
    bh = (boxes[:, 3] - boxes[:, 1]) / img_h
    return np.stack([cx, cy, bw, bh], axis=1)


# ─────────────────────────────────────────────────────────────────────────────
# Transform pipelines
# ─────────────────────────────────────────────────────────────────────────────

class PoseTransformTrain:
    """Augmentation pipeline for training."""

    def __init__(
        self,
        target_size: Tuple[int, int] = (640, 640),
        hflip_prob: float = 0.5,
        color_jitter: bool = True,
    ):
        self.target_size = target_size
        self.hflip_prob = hflip_prob
        self.color_jitter = color_jitter

    def __call__(
        self,
        img: Image.Image,
        boxes_xyxy: np.ndarray,
        kpts: np.ndarray,
    ) -> Tuple[torch.Tensor, np.ndarray, np.ndarray]:

        # 1. Random horizontal flip
        if random.random() < self.hflip_prob:
            img, boxes_xyxy, kpts = _hflip_image_and_targets(
                img, boxes_xyxy, kpts, COCO_FLIP_PAIRS
            )

        # 2. Resize to fixed target size
        img, boxes_xyxy, kpts = _resize_image_and_targets(
            img, boxes_xyxy, kpts, self.target_size
        )

        # 3. Colour jitter (image only)
        if self.color_jitter:
            from torchvision.transforms import ColorJitter
            jitter = ColorJitter(
                brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1
            )
            img = jitter(img)

        # 4. Random Gaussian blur (5 % chance)
        if random.random() < 0.05:
            img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.1, 2.0)))

        img_tensor = _to_tensor_and_normalise(img)
        return img_tensor, boxes_xyxy, kpts


class PoseTransformVal:
    """Deterministic pipeline for validation / test."""

    def __init__(self, target_size: Tuple[int, int] = (640, 640)):
        self.target_size = target_size

    def __call__(
        self,
        img: Image.Image,
        boxes_xyxy: np.ndarray,
        kpts: np.ndarray,
    ) -> Tuple[torch.Tensor, np.ndarray, np.ndarray]:

        img, boxes_xyxy, kpts = _resize_image_and_targets(
            img, boxes_xyxy, kpts, self.target_size
        )
        img_tensor = _to_tensor_and_normalise(img)
        return img_tensor, boxes_xyxy, kpts


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────

class CocoPoseDataset(Dataset):
    """
    COCO Keypoints dataset.

    Parameters
    ----------
    img_dir : str | Path
        Directory that contains the JPEG images
        (e.g. ``data/COCO2017/train2017``).
    ann_file : str | Path
        Path to the COCO keypoints JSON annotation file
        (e.g. ``data/COCO2017/annotations/person_keypoints_train2017.json``).
    transforms : callable, optional
        A callable ``(img, boxes_xyxy, kpts) → (tensor, boxes_xyxy, kpts)``.
        Defaults to :class:`PoseTransformVal`.
    target_size : tuple of int
        ``(H, W)`` passed to the default transforms when ``transforms`` is
        ``None``.
    min_keypoints_visible : int
        Minimum number of *visible* (v > 0) keypoints an instance must have
        to be kept.  Instances below this threshold are dropped per image.
    person_class_id : int
        Class label assigned to every person instance.  Use ``0`` when
        ``num_classes = 1``; keep the Objects365 person index (also ``0``) when
        loading RF-DETR pretrained weights with ``num_classes = 1300``.
    """

    COCO_PERSON_CAT_ID = 1   # category_id for "person" in COCO annotations

    def __init__(
        self,
        img_dir: str | Path,
        ann_file: str | Path,
        transforms: Optional[Callable] = None,
        target_size: Tuple[int, int] = (640, 640),
        min_keypoints_visible: int = 1,
        person_class_id: int = 0,
    ):
        self.img_dir = Path(img_dir)
        self.target_size = target_size
        self.transforms = transforms or PoseTransformVal(target_size)
        self.min_keypoints_visible = min_keypoints_visible
        self.person_class_id = person_class_id

        self.coco = COCO(str(ann_file))

        # Keep only images that contain at least one valid person annotation
        self.img_ids = self._filter_image_ids()
        print(
            f"[CocoPoseDataset] Loaded {len(self.img_ids)} images from {ann_file}"
        )

    # ── filtering ────────────────────────────────────────────────────────────

    def _filter_image_ids(self) -> List[int]:
        """Return image ids that have ≥1 non-crowd person with ≥1 visible kpt."""
        cat_ids = self.coco.getCatIds(catNms=["person"])
        all_img_ids = self.coco.getImgIds(catIds=cat_ids)

        valid_ids = []
        for img_id in all_img_ids:
            anns = self.coco.loadAnns(self.coco.getAnnIds(imgIds=img_id, catIds=cat_ids))
            for ann in anns:
                if ann.get("iscrowd", 0):
                    continue
                kpts = np.array(ann.get("keypoints", []), dtype=np.float32)
                if len(kpts) != 51:   # 17 × 3
                    continue
                vis = kpts[2::3]      # every 3rd element
                if (vis > 0).sum() >= self.min_keypoints_visible:
                    valid_ids.append(img_id)
                    break             # at least one good instance → keep image

        return valid_ids

    # ── internal annotation loading ───────────────────────────────────────────

    def _load_annotations(self, img_id: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return raw boxes (xyxy absolute) and keypoints (N, 17, 3) for
        all valid person instances in this image.
        """
        cat_ids = self.coco.getCatIds(catNms=["person"])
        anns = self.coco.loadAnns(
            self.coco.getAnnIds(imgIds=img_id, catIds=cat_ids)
        )

        boxes_list, kpts_list = [], []

        for ann in anns:
            if ann.get("iscrowd", 0):
                continue

            kpts_flat = np.array(ann.get("keypoints", []), dtype=np.float32)
            if len(kpts_flat) != 51:
                continue

            vis = kpts_flat[2::3]
            if (vis > 0).sum() < self.min_keypoints_visible:
                continue

            # Box: COCO xywh → xyxy
            x, y, w, h = ann["bbox"]
            x1, y1 = max(x, 0.0), max(y, 0.0)
            x2, y2 = x1 + w, y1 + h
            if x2 <= x1 or y2 <= y1:
                continue

            boxes_list.append([x1, y1, x2, y2])
            kpts_list.append(kpts_flat.reshape(17, 3))   # (17, 3)

        if not boxes_list:
            return np.zeros((0, 4), dtype=np.float32), np.zeros((0, 17, 3), dtype=np.float32)

        return (
            np.array(boxes_list,  dtype=np.float32),   # (N, 4)
            np.array(kpts_list,   dtype=np.float32),   # (N, 17, 3)
        )

    # ── Dataset interface ────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.img_ids)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        img_id = self.img_ids[idx]
        img_info = self.coco.loadImgs(img_id)[0]
        img_path = self.img_dir / img_info["file_name"]

        img = Image.open(img_path).convert("RGB")
        orig_w, orig_h = img.size

        boxes_xyxy, kpts = self._load_annotations(img_id)

        # Apply transforms (resize / augment / normalise)
        img_tensor, boxes_xyxy, kpts = self.transforms(img, boxes_xyxy, kpts)

        # Get final image size AFTER transform
        tgt_h, tgt_w = self.target_size

        # Convert boxes → cxcywh normalised
        if len(boxes_xyxy):
            # Clamp to image bounds after resize
            boxes_xyxy[:, [0, 2]] = boxes_xyxy[:, [0, 2]].clip(0, tgt_w)
            boxes_xyxy[:, [1, 3]] = boxes_xyxy[:, [1, 3]].clip(0, tgt_h)
            boxes_norm = _xyxy_to_cxcywh_norm(boxes_xyxy, tgt_w, tgt_h)
        else:
            boxes_norm = np.zeros((0, 4), dtype=np.float32)

        # Normalise keypoint coordinates to [0, 1]
        if len(kpts):
            kpts_norm = kpts.copy()
            kpts_norm[:, :, 0] = kpts_norm[:, :, 0].clip(0, tgt_w) / tgt_w
            kpts_norm[:, :, 1] = kpts_norm[:, :, 1].clip(0, tgt_h) / tgt_h
            # Visibility flag v stays as-is: {0, 1, 2}
            # For instances where a kpt was flipped to x<0 or x>1, zero the vis
            out_of_bounds = (
                (kpts_norm[:, :, 0] <= 0) | (kpts_norm[:, :, 0] >= 1) |
                (kpts_norm[:, :, 1] <= 0) | (kpts_norm[:, :, 1] >= 1)
            )
            kpts_norm[:, :, 2][out_of_bounds] = 0.0
        else:
            kpts_norm = np.zeros((0, 17, 3), dtype=np.float32)

        n = len(boxes_norm)
        target = {
            "labels":    torch.zeros(n, dtype=torch.int64) + self.person_class_id,
            "boxes":     torch.from_numpy(boxes_norm).float(),
            "keypoints": torch.from_numpy(kpts_norm).float(),
            "image_id":  torch.tensor(img_id, dtype=torch.int64),
            "orig_size": torch.tensor([orig_h, orig_w], dtype=torch.int64),
        }

        return img_tensor, target


# ─────────────────────────────────────────────────────────────────────────────
# Collate function
# ─────────────────────────────────────────────────────────────────────────────

def coco_pose_collate_fn(batch):
    """
    Collate a list of (img_tensor, target) into (NestedTensor, list[target]).
    Compatible with ``train_one_epoch`` in engine/train_pose.py.
    """
    imgs, targets = zip(*batch)
    nested = nested_tensor_from_tensor_list(list(imgs))
    return nested, list(targets)


# ─────────────────────────────────────────────────────────────────────────────
# Builder
# ─────────────────────────────────────────────────────────────────────────────

def build_coco_pose(
    data_root: str | Path = "data/COCO2017",
    split: str = "train",
    target_size: Tuple[int, int] = (640, 640),
    min_keypoints_visible: int = 1,
    person_class_id: int = 0,
) -> CocoPoseDataset:
    """
    Convenience factory.

    Parameters
    ----------
    data_root : str | Path
        Root folder that contains ``train2017/``, ``val2017/``, and
        ``annotations/``.
    split : 'train' | 'val' | 'test'
        Which split to load.
    target_size : (H, W)
        Resize target for all images.
    min_keypoints_visible : int
        Drop instances with fewer visible keypoints.
    person_class_id : int
        Label index for the person class.

    Returns
    -------
    CocoPoseDataset
    """
    data_root = Path(data_root)

    split_map = {
        "train": ("train2017",  "annotations/person_keypoints_train2017.json"),
        "val":   ("val2017",    "annotations/person_keypoints_val2017.json"),
        "test":  ("test2017",   "annotations/image_info_test-dev2017.json"),
    }
    if split not in split_map:
        raise ValueError(f"split must be one of {list(split_map)}, got '{split}'")

    img_folder, ann_rel = split_map[split]
    img_dir  = data_root / img_folder
    ann_file = data_root / ann_rel

    is_train = split == "train"
    transforms = (
        PoseTransformTrain(target_size=target_size)
        if is_train
        else PoseTransformVal(target_size=target_size)
    )

    return CocoPoseDataset(
        img_dir=img_dir,
        ann_file=ann_file,
        transforms=transforms,
        target_size=target_size,
        min_keypoints_visible=min_keypoints_visible,
        person_class_id=person_class_id,
    )


def build_coco_pose_loader(
    data_root: str | Path = "data/COCO2017",
    split: str = "train",
    target_size: Tuple[int, int] = (640, 640),
    batch_size: int = 8,
    num_workers: int = 4,
    pin_memory: bool = True,
    min_keypoints_visible: int = 1,
    person_class_id: int = 0,
) -> DataLoader:
    """Build a ready-to-use DataLoader for the given split."""
    dataset = build_coco_pose(
        data_root=data_root,
        split=split,
        target_size=target_size,
        min_keypoints_visible=min_keypoints_visible,
        person_class_id=person_class_id,
    )
    shuffle = split == "train"
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=coco_pose_collate_fn,
        drop_last=shuffle,
    )