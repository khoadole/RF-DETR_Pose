import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import nn

from src.rfdetr.models.criterion import sigmoid_focal_loss
from rfdetr.models.matcher import HungarianMatcher
from rfdetr.utilities import box_ops


class PoseHungarianMatcher(HungarianMatcher):
    def __init__(self, cost_class, cost_bbox, cost_giou, cost_keypoint=5.0, focal_alpha=0.25):
        super().__init__(
            cost_class=cost_class,
            cost_bbox=cost_bbox,
            cost_giou=cost_giou,
            focal_alpha=focal_alpha,
        )
        self.cost_keypoint = cost_keypoint

    @torch.no_grad()
    def forward(self, outputs, targets, group_detr=1):
        bs, num_queries = outputs["pred_logits"].shape[:2]

        flat_logits = outputs["pred_logits"].flatten(0, 1)
        out_prob = flat_logits.sigmoid()
        out_bbox = outputs["pred_boxes"].flatten(0, 1)
        out_kpts = outputs.get("pred_keypoints", None)

        tgt_ids = torch.cat([v["labels"] for v in targets])
        tgt_bbox = torch.cat([v["boxes"] for v in targets])

        alpha = self.focal_alpha
        gamma = 2.0
        neg_cost_class = (1 - alpha) * (out_prob**gamma) * (-F.logsigmoid(-flat_logits))
        pos_cost_class = alpha * ((1 - out_prob) ** gamma) * (-F.logsigmoid(flat_logits))
        cost_class = pos_cost_class[:, tgt_ids] - neg_cost_class[:, tgt_ids]

        cost_bbox = torch.cdist(out_bbox, tgt_bbox, p=1)
        cost_giou = -box_ops.generalized_box_iou(
            box_ops.box_cxcywh_to_xyxy(out_bbox),
            box_ops.box_cxcywh_to_xyxy(tgt_bbox),
        )

        C = self.cost_class * cost_class + self.cost_bbox * cost_bbox + self.cost_giou * cost_giou

        if out_kpts is not None:
            out_kpts = out_kpts.flatten(0, 1)
            if out_kpts.shape[0] != out_bbox.shape[0]:
                out_kpts = None

        if out_kpts is not None:
            tgt_kpts_full = torch.cat([v["keypoints"] for v in targets], dim=0)
            tgt_kpts = tgt_kpts_full[..., :2]
            vis = (tgt_kpts_full[..., 2] > 0).float()

            pred_expand = out_kpts[:, None, :, :]
            tgt_expand = tgt_kpts[None, :, :, :]
            vis_expand = vis[None, :, :]

            l1 = (pred_expand - tgt_expand).abs().sum(dim=-1)
            denom = vis_expand.sum(dim=-1).clamp(min=1.0)
            cost_kpt = (l1 * vis_expand).sum(dim=-1) / denom
            C = C + self.cost_keypoint * cost_kpt

        C = C.view(bs, num_queries, -1).float().cpu()

        finite_mask = torch.isfinite(C)
        if not finite_mask.all():
            C = self._sanitize_cost_matrix(C)

        sizes = [len(v["boxes"]) for v in targets]
        indices = []
        g_num_queries = num_queries // group_detr
        C_list = C.split(g_num_queries, dim=1)
        for g_i in range(group_detr):
            C_g = C_list[g_i]
            indices_g = [linear_sum_assignment(c[i]) for i, c in enumerate(C_g.split(sizes, -1))]
            if g_i == 0:
                indices = indices_g
            else:
                indices = [
                    (
                        torch.cat(
                            [
                                torch.as_tensor(indice1[0], dtype=torch.int64),
                                torch.as_tensor(indice2[0], dtype=torch.int64) + g_num_queries * g_i,
                            ]
                        ).cpu().numpy(),
                        torch.cat(
                            [
                                torch.as_tensor(indice1[1], dtype=torch.int64),
                                torch.as_tensor(indice2[1], dtype=torch.int64),
                            ]
                        ).cpu().numpy(),
                    )
                    for indice1, indice2 in zip(indices, indices_g)
                ]

        return [(torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64)) for i, j in indices]


class DualQueryCriterion(nn.Module):
    def __init__(self, num_classes, matcher, weight_dict, focal_alpha=0.25):
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.focal_alpha = focal_alpha

    def _get_src_permutation_idx(self, indices):
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def _matched_targets(self, targets, indices, key):
        chunks = [t[key][j] for t, (_, j) in zip(targets, indices)]
        if len(chunks) == 0:
            return None
        return torch.cat(chunks, dim=0)

    def _num_boxes(self, targets, outputs):
        num_boxes = sum(len(t["labels"]) for t in targets)
        if num_boxes <= 0:
            return torch.tensor(1.0, device=outputs["pred_logits"].device)
        return torch.tensor(float(num_boxes), device=outputs["pred_logits"].device)

    def loss_labels(self, outputs, targets, indices):
        src_logits = outputs["pred_logits"]
        idx = self._get_src_permutation_idx(indices)

        target_classes = torch.full(
            src_logits.shape[:2],
            self.num_classes,
            dtype=torch.int64,
            device=src_logits.device,
        )

        if idx[0].numel() > 0:
            target_classes_o = torch.cat([t["labels"][j] for t, (_, j) in zip(targets, indices)])
            target_classes[idx] = target_classes_o

        target_classes_onehot = torch.zeros(
            (src_logits.shape[0], src_logits.shape[1], src_logits.shape[2] + 1),
            dtype=src_logits.dtype,
            device=src_logits.device,
        )
        target_classes_onehot.scatter_(2, target_classes.unsqueeze(-1), 1)
        target_classes_onehot = target_classes_onehot[:, :, :-1]

        num_boxes = self._num_boxes(targets, outputs)
        loss_ce = sigmoid_focal_loss(
            src_logits,
            target_classes_onehot,
            num_boxes,
            alpha=self.focal_alpha,
            gamma=2,
        ) * src_logits.shape[1]
        return {"loss_ce": loss_ce}

    def loss_boxes(self, outputs, targets, indices):
        idx = self._get_src_permutation_idx(indices)
        if idx[0].numel() == 0:
            z = outputs["pred_boxes"].sum() * 0.0
            return {"loss_bbox": z, "loss_giou": z}

        src_boxes = outputs["pred_boxes"][idx]
        target_boxes = torch.cat([t["boxes"][i] for t, (_, i) in zip(targets, indices)], dim=0)

        num_boxes = self._num_boxes(targets, outputs)
        loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction="none").sum() / num_boxes

        loss_giou = 1 - torch.diag(
            box_ops.generalized_box_iou(
                box_ops.box_cxcywh_to_xyxy(src_boxes),
                box_ops.box_cxcywh_to_xyxy(target_boxes),
            )
        )
        loss_giou = loss_giou.sum() / num_boxes

        return {"loss_bbox": loss_bbox, "loss_giou": loss_giou}

    def loss_keypoints(self, outputs, targets, indices):
        if "pred_keypoints" not in outputs:
            z = outputs["pred_logits"].sum() * 0.0
            return {"loss_keypoints": z}

        src_idx = self._get_src_permutation_idx(indices)
        if src_idx[0].numel() == 0:
            z = outputs["pred_keypoints"].sum() * 0.0
            return {"loss_keypoints": z}

        src_kpts = outputs["pred_keypoints"][src_idx]
        tgt_kpts_full = torch.cat([t["keypoints"][i] for t, (_, i) in zip(targets, indices)], dim=0)
        tgt_kpts = tgt_kpts_full[..., :2]
        vis_mask = (tgt_kpts_full[..., 2] > 0).float()

        loss = F.l1_loss(src_kpts, tgt_kpts, reduction="none")
        loss = (loss.mean(dim=-1) * vis_mask).sum() / vis_mask.sum().clamp(min=1.0)
        return {"loss_keypoints": loss}

    def loss_lqe(self, outputs, targets, indices):
        if "pred_lqe" not in outputs or "pred_keypoints" not in outputs:
            z = outputs["pred_logits"].sum() * 0.0
            return {"loss_lqe": z}

        src_idx = self._get_src_permutation_idx(indices)
        if src_idx[0].numel() == 0:
            z = outputs["pred_lqe"].sum() * 0.0
            return {"loss_lqe": z}

        pred_kpts = outputs["pred_keypoints"][src_idx]
        pred_lqe = outputs["pred_lqe"][src_idx].squeeze(-1)

        tgt_kpts_full = torch.cat([t["keypoints"][i] for t, (_, i) in zip(targets, indices)], dim=0)
        tgt_kpts = tgt_kpts_full[..., :2]
        vis_mask = (tgt_kpts_full[..., 2] > 0).float()

        dist = (pred_kpts - tgt_kpts).pow(2).sum(dim=-1)
        denom = vis_mask.sum(dim=-1).clamp(min=1.0)
        mean_dist = (dist * vis_mask).sum(dim=-1) / denom
        oks_proxy = torch.exp(-mean_dist * 4.0)

        loss = F.mse_loss(pred_lqe.sigmoid(), oks_proxy.detach(), reduction="mean")
        return {"loss_lqe": loss}

    def forward(self, outputs, targets):
        outputs_without_aux = {k: v for k, v in outputs.items() if k not in ["aux_outputs", "enc_outputs"]}
        indices = self.matcher(outputs_without_aux, targets)

        losses = {}
        losses.update(self.loss_labels(outputs_without_aux, targets, indices))
        losses.update(self.loss_boxes(outputs_without_aux, targets, indices))
        losses.update(self.loss_keypoints(outputs_without_aux, targets, indices))
        losses.update(self.loss_lqe(outputs_without_aux, targets, indices))

        if "aux_outputs" in outputs:
            for i, aux_out in enumerate(outputs["aux_outputs"]):
                aux_indices = self.matcher(aux_out, targets)
                l_dict = {}
                l_dict.update(self.loss_labels(aux_out, targets, aux_indices))
                l_dict.update(self.loss_boxes(aux_out, targets, aux_indices))
                l_dict.update(self.loss_keypoints(aux_out, targets, aux_indices))
                losses.update({f"{k}_{i}": v for k, v in l_dict.items()})

        if "enc_outputs" in outputs:
            enc_out = outputs["enc_outputs"]
            enc_indices = self.matcher(enc_out, targets)
            l_dict = {}
            l_dict.update(self.loss_labels(enc_out, targets, enc_indices))
            l_dict.update(self.loss_boxes(enc_out, targets, enc_indices))
            losses.update({f"{k}_enc": v for k, v in l_dict.items()})

        return losses
