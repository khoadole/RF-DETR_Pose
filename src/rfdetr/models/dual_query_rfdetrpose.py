import math

import torch
from torch import nn

from rfdetr.models.backbone import build_backbone
from src.rfdetr.models.hybrid_decoder import KeypointHeadFDR, PoseLQE, RFDETRPoseDecoder
from src.rfdetr.models.math import MLP
from rfdetr.models.transformer import gen_encoder_output_proposals
from src.rfdetr.utilities.tensors import NestedTensor, nested_tensor_from_tensor_list


class DualQueryRFDETRPose(nn.Module):
    def __init__(
        self,
        backbone,
        num_classes=1300,
        num_queries=300,
        num_keypoints=17,
        hidden_dim=256,
        num_decoder_layers=6,
        num_feature_levels=3,
        decoder_ffn_dim=1024,
        decoder_nhead=8,
        decoder_npoints=4,
        decoder_dropout=0.1,
        detach_references=True,
    ):
        super().__init__()
        self.backbone = backbone
        self.num_classes = num_classes
        self.num_queries = num_queries
        self.num_keypoints = num_keypoints
        self.hidden_dim = hidden_dim
        self.num_feature_levels = num_feature_levels
        self.detach_references = detach_references

        self.input_proj = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LazyConv2d(hidden_dim, kernel_size=1),
                    nn.GroupNorm(32, hidden_dim),
                )
                for _ in range(num_feature_levels)
            ]
        )

        # Lightweight encoder substitute: project flattened backbone memory before stage-1 top-k.
        self.enc_output = nn.Linear(hidden_dim, hidden_dim)
        self.enc_output_norm = nn.LayerNorm(hidden_dim)

        self.enc_out_class_embed = nn.Linear(hidden_dim, num_classes)
        self.enc_out_bbox_embed = MLP(hidden_dim, hidden_dim, 4, 3)
        self.enc_pose_embed = MLP(hidden_dim, hidden_dim, num_keypoints * 2, 3)

        self.keypoint_embed = nn.Embedding(num_keypoints, hidden_dim)
        self.instance_embed = nn.Embedding(1, hidden_dim)
        self.pre_pose_embed = MLP(hidden_dim, hidden_dim, 2, 3)

        self.decoder = RFDETRPoseDecoder(
            num_layers=num_decoder_layers,
            d_model=hidden_dim,
            d_ffn=decoder_ffn_dim,
            n_levels=num_feature_levels,
            n_heads=decoder_nhead,
            n_points=decoder_npoints,
            dropout=decoder_dropout,
        )

        self.class_embed = nn.Linear(hidden_dim, num_classes)
        self.bbox_embed = MLP(hidden_dim, hidden_dim, 4, 3)

        self.keypoint_heads = nn.ModuleList([KeypointHeadFDR(hidden_dim) for _ in range(num_decoder_layers)])
        self.lqe_heads = nn.ModuleList([PoseLQE(hidden_dim) for _ in range(num_decoder_layers)])

        self._reset_parameters()

    def _reset_parameters(self):
        prior_prob = 0.01
        bias_value = -math.log((1 - prior_prob) / prior_prob)
        nn.init.constant_(self.class_embed.bias, bias_value)
        nn.init.constant_(self.enc_out_class_embed.bias, bias_value)

        for head in [self.bbox_embed, self.enc_out_bbox_embed]:
            nn.init.constant_(head.layers[-1].weight, 0)
            nn.init.constant_(head.layers[-1].bias, 0)

        for head in [self.enc_pose_embed, self.pre_pose_embed]:
            nn.init.constant_(head.layers[-1].weight, 0)
            nn.init.constant_(head.layers[-1].bias, 0)

    @staticmethod
    def _flatten_memory_with_pos(srcs, masks, poss):
        memory = []
        memory_mask = []
        memory_pos = []
        spatial_shapes = []

        for src, mask, pos in zip(srcs, masks, poss):
            bsz, channels, h, w = src.shape
            memory.append(src.flatten(2).transpose(1, 2))
            spatial_shapes.append((h, w))

            if mask is not None:
                memory_mask.append(mask.flatten(1))

            if pos is None:
                memory_pos.append(torch.zeros_like(src).flatten(2).transpose(1, 2))
            else:
                memory_pos.append(pos.flatten(2).transpose(1, 2))

        memory = torch.cat(memory, dim=1)
        memory_padding_mask = torch.cat(memory_mask, dim=1) if memory_mask else None
        memory_pos = torch.cat(memory_pos, dim=1)

        spatial_shapes = torch.as_tensor(spatial_shapes, dtype=torch.long, device=memory.device)
        level_start_index = torch.cat((spatial_shapes.new_zeros((1,)), spatial_shapes.prod(1).cumsum(0)[:-1]))

        return memory, memory_padding_mask, memory_pos, spatial_shapes, level_start_index

    def forward(self, samples: NestedTensor, targets=None):
        if isinstance(samples, (list, torch.Tensor)):
            samples = nested_tensor_from_tensor_list(samples)

        features, poss = self.backbone(samples)

        if len(features) != self.num_feature_levels:
            raise ValueError(
                f"Expected {self.num_feature_levels} feature levels from backbone, got {len(features)}"
            )

        srcs = []
        masks = []
        for i, feat in enumerate(features):
            src, mask = feat.decompose()
            srcs.append(self.input_proj[i](src))
            masks.append(mask)

        memory, mem_mask, mem_pos, spatial_shapes, level_start_index = self._flatten_memory_with_pos(srcs, masks, poss)

        output_memory, output_proposals = gen_encoder_output_proposals(
            memory,
            mem_mask,
            spatial_shapes.tolist(),
            unsigmoid=True,
        )
        output_memory = self.enc_output_norm(self.enc_output(output_memory + mem_pos))

        enc_cls_scores = self.enc_out_class_embed(output_memory)
        enc_bbox_preds = (self.enc_out_bbox_embed(output_memory) + output_proposals).sigmoid()

        topk = min(self.num_queries, output_memory.shape[1])
        topk_indices = torch.topk(enc_cls_scores.max(dim=-1).values, k=topk, dim=1).indices
        idx_expand_feat = topk_indices.unsqueeze(-1).expand(-1, -1, self.hidden_dim)
        idx_expand_box = topk_indices.unsqueeze(-1).expand(-1, -1, 4)

        top_k_feat = torch.gather(output_memory, 1, idx_expand_feat)
        top_k_boxes = torch.gather(enc_bbox_preds, 1, idx_expand_box)

        bsz, num_q, _ = top_k_feat.shape
        enc_kpt_coords = self.enc_pose_embed(top_k_feat).view(bsz, num_q, self.num_keypoints, 2).sigmoid()

        inst_q = top_k_feat
        pose_q = (
            inst_q.unsqueeze(2)
            + self.keypoint_embed.weight.view(1, 1, self.num_keypoints, self.hidden_dim)
            + self.instance_embed.weight.view(1, 1, 1, self.hidden_dim)
        )

        ref_delta = self.pre_pose_embed(inst_q).sigmoid().unsqueeze(2)
        ref_kpts = (ref_delta + enc_kpt_coords).clamp(0, 1)
        if self.detach_references:
            ref_kpts = ref_kpts.detach()

        dec_out_pose = self.decoder(
            pose_q,
            ref_kpts,
            memory=memory,
            memory_padding_mask=mem_mask,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
        )

        h_inst = dec_out_pose.mean(dim=3)
        pred_logits = self.class_embed(h_inst)
        pred_boxes = self.bbox_embed(h_inst).sigmoid()

        pred_keypoints = torch.stack(
            [self.keypoint_heads[i](dec_out_pose[i]) for i in range(dec_out_pose.shape[0])],
            dim=0,
        )
        pred_lqe = torch.stack(
            [self.lqe_heads[i](dec_out_pose[i]) for i in range(dec_out_pose.shape[0])],
            dim=0,
        )

        return {
            "pred_logits": pred_logits[-1],
            "pred_boxes": pred_boxes[-1],
            "pred_keypoints": pred_keypoints[-1],
            "pred_lqe": pred_lqe[-1],
            "aux_outputs": [
                {
                    "pred_logits": pred_logits[i],
                    "pred_boxes": pred_boxes[i],
                    "pred_keypoints": pred_keypoints[i],
                    "pred_lqe": pred_lqe[i],
                }
                for i in range(dec_out_pose.shape[0] - 1)
            ],
            "enc_outputs": {
                "pred_logits": enc_cls_scores,
                "pred_boxes": enc_bbox_preds,
                "pred_keypoints": enc_kpt_coords,
                "topk_indices": topk_indices,
                "topk_boxes": top_k_boxes,
            },
        }


def build_dual_query_rfdetrpose(args):
    backbone = build_backbone(
        encoder=args.encoder,
        vit_encoder_num_layers=args.vit_encoder_num_layers,
        pretrained_encoder=args.pretrained_encoder,
        window_block_indexes=args.window_block_indexes,
        drop_path=args.drop_path,
        out_channels=args.hidden_dim,
        out_feature_indexes=args.out_feature_indexes,
        projector_scale=args.projector_scale,
        use_cls_token=args.use_cls_token,
        hidden_dim=args.hidden_dim,
        position_embedding=args.position_embedding,
        freeze_encoder=args.freeze_encoder,
        layer_norm=args.layer_norm,
        target_shape=args.target_shape,
        rms_norm=args.rms_norm,
        backbone_lora=args.backbone_lora,
        force_no_pretrain=args.force_no_pretrain,
        gradient_checkpointing=args.gradient_checkpointing,
        load_dinov2_weights=args.load_dinov2_weights,
        patch_size=args.patch_size,
        num_windows=args.num_windows,
        positional_encoding_size=args.positional_encoding_size,
    )

    num_feature_levels = len(args.projector_scale)

    model = DualQueryRFDETRPose(
        backbone=backbone,
        num_classes=args.num_classes,
        num_queries=args.num_queries,
        num_keypoints=args.num_keypoints,
        hidden_dim=args.hidden_dim,
        num_decoder_layers=args.num_decoder_layers,
        num_feature_levels=num_feature_levels,
        decoder_ffn_dim=args.decoder_ffn_dim,
        decoder_nhead=args.decoder_nhead,
        decoder_npoints=args.decoder_npoints,
        decoder_dropout=args.decoder_dropout,
        detach_references=args.detach_references,
    )
    return model
