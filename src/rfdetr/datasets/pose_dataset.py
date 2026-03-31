from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from PIL import Image
from pycocotools.coco import COCO
from torch.utils.data import Dataset
from torchvision.transforms.functional import pil_to_tensor

from src.rfdetr.utilities.tensors import nested_tensor_from_tensor_list


class COCOPoseDataset(Dataset):
    def __init__(self, img_dir: str, ann_file: str, transforms=None):
        self.img_dir = Path(img_dir)
        self.coco = COCO(ann_file)
        self.transforms = transforms

        person_cat_ids = [cid for cid, cat in self.coco.cats.items() if cat.get("name") == "person"]
        if person_cat_ids:
            self.person_cat_id = person_cat_ids[0]
        else:
            self.person_cat_id = 1

        image_ids = self.coco.getImgIds(catIds=[self.person_cat_id])
        valid_ids: List[int] = []
        for image_id in image_ids:
            ann_ids = self.coco.getAnnIds(imgIds=[image_id], catIds=[self.person_cat_id], iscrowd=False)
            anns = self.coco.loadAnns(ann_ids)
            keep = False
            for ann in anns:
                kpts = ann.get("keypoints", None)
                if not kpts or len(kpts) != 51:
                    continue
                vis = kpts[2::3]
                if sum(v > 0 for v in vis) > 0:
                    keep = True
                    break
            if keep:
                valid_ids.append(image_id)
        self.ids = valid_ids

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int):
        image_id = self.ids[idx]
        img_info = self.coco.loadImgs([image_id])[0]
        image_path = self.img_dir / img_info["file_name"]
        image = Image.open(image_path).convert("RGB")

        orig_w, orig_h = image.size
        ann_ids = self.coco.getAnnIds(imgIds=[image_id], catIds=[self.person_cat_id], iscrowd=False)
        anns = self.coco.loadAnns(ann_ids)

        labels = []
        boxes = []
        keypoints = []

        for ann in anns:
            bbox = ann.get("bbox", None)
            kpts_flat = ann.get("keypoints", None)
            if bbox is None or kpts_flat is None or len(kpts_flat) != 51:
                continue

            x, y, w, h = bbox
            if w <= 1e-6 or h <= 1e-6:
                continue

            cx = (x + 0.5 * w) / orig_w
            cy = (y + 0.5 * h) / orig_h
            bw = w / orig_w
            bh = h / orig_h

            kp = torch.tensor(kpts_flat, dtype=torch.float32).view(17, 3)
            kp[:, 0] = kp[:, 0] / orig_w
            kp[:, 1] = kp[:, 1] / orig_h
            kp[:, 0:2] = kp[:, 0:2].clamp(0.0, 1.0)

            labels.append(0)
            boxes.append([cx, cy, bw, bh])
            keypoints.append(kp)

        if len(labels) == 0:
            target = {
                "image_id": torch.tensor(image_id, dtype=torch.int64),
                "labels": torch.zeros((0,), dtype=torch.int64),
                "boxes": torch.zeros((0, 4), dtype=torch.float32),
                "keypoints": torch.zeros((0, 17, 3), dtype=torch.float32),
                "orig_size": torch.tensor([orig_h, orig_w], dtype=torch.int64),
                "size": torch.tensor([orig_h, orig_w], dtype=torch.int64),
            }
        else:
            target = {
                "image_id": torch.tensor(image_id, dtype=torch.int64),
                "labels": torch.tensor(labels, dtype=torch.int64),
                "boxes": torch.tensor(boxes, dtype=torch.float32).clamp(0.0, 1.0),
                "keypoints": torch.stack(keypoints, dim=0),
                "orig_size": torch.tensor([orig_h, orig_w], dtype=torch.int64),
                "size": torch.tensor([orig_h, orig_w], dtype=torch.int64),
            }

        if self.transforms is not None:
            image, target = self.transforms(image, target)

        if isinstance(image, Image.Image):
            image = pil_to_tensor(image).float() / 255.0

        target["size"] = torch.tensor([image.shape[-2], image.shape[-1]], dtype=torch.int64)
        return image, target


def collate_fn(batch: List[Tuple[Any, Dict[str, torch.Tensor]]]):
    images, targets = list(zip(*batch))
    samples = nested_tensor_from_tensor_list(list(images))
    return samples, list(targets)
