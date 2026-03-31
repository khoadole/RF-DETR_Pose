import copy
import math

import torch
import torch.nn.functional as F
from torch import nn

from src.rfdetr.models.math import MLP
from rfdetr.models.ops.modules import MSDeformAttn


class RFDETRPoseDecoderLayer(nn.Module):
    def __init__(self, d_model=256, d_ffn=1024, dropout=0.1, n_levels=3, n_heads=8, n_points=4):
        super().__init__()
        self.within_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.within_dropout = nn.Dropout(dropout)
        self.within_norm = nn.LayerNorm(d_model)

        self.across_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.across_dropout = nn.Dropout(dropout)
        self.across_norm = nn.LayerNorm(d_model)

        self.cross_attn = MSDeformAttn(d_model, n_levels, n_heads, n_points)
        self.cross_dropout = nn.Dropout(dropout)
        self.cross_norm = nn.LayerNorm(d_model)

        self.linear1 = nn.Linear(d_model, d_ffn)
        self.linear2 = nn.Linear(d_ffn, d_model)
        self.ffn_dropout = nn.Dropout(dropout)
        self.ffn_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        tgt_pose,
        tgt_pose_query_pos,
        tgt_pose_reference_points,
        memory,
        memory_spatial_shapes,
        level_start_index,
        memory_padding_mask=None,
    ):
        bsz, num_queries, num_kpt, d_model = tgt_pose.shape

        q = k = (tgt_pose + tgt_pose_query_pos).flatten(0, 1)
        v = tgt_pose.flatten(0, 1)
        tgt2 = self.within_attn(q, k, v, need_weights=False)[0].reshape(bsz, num_queries, num_kpt, d_model)
        tgt_pose = self.within_norm(tgt_pose + self.within_dropout(tgt2))

        pose_tokens = tgt_pose.permute(0, 2, 1, 3).flatten(0, 1)
        tgt2 = self.across_attn(pose_tokens, pose_tokens, pose_tokens, need_weights=False)[0]
        pose_tokens = self.across_norm(pose_tokens + self.across_dropout(tgt2))
        tgt_pose = pose_tokens.reshape(bsz, num_kpt, num_queries, d_model).permute(0, 2, 1, 3)

        query = (tgt_pose + tgt_pose_query_pos).reshape(bsz, num_queries * num_kpt, d_model)
        ref_pts = tgt_pose_reference_points.reshape(bsz, num_queries * num_kpt, 1, 2)
        ref_pts = ref_pts.expand(-1, -1, memory_spatial_shapes.shape[0], -1)
        cross = self.cross_attn(
            query,
            ref_pts,
            memory,
            memory_spatial_shapes,
            level_start_index,
            memory_padding_mask,
        )
        cross = cross.reshape(bsz, num_queries, num_kpt, d_model)
        tgt_pose = self.cross_norm(tgt_pose + self.cross_dropout(cross))

        ffn = self.linear2(self.ffn_dropout(F.relu(self.linear1(tgt_pose))))
        tgt_pose = self.ffn_norm(tgt_pose + self.ffn_dropout(ffn))
        return tgt_pose


class RFDETRPoseDecoder(nn.Module):
    def __init__(
        self,
        num_layers=6,
        d_model=256,
        d_ffn=1024,
        n_levels=3,
        n_heads=8,
        n_points=4,
        dropout=0.1,
    ):
        super().__init__()
        layer = RFDETRPoseDecoderLayer(
            d_model=d_model,
            d_ffn=d_ffn,
            dropout=dropout,
            n_levels=n_levels,
            n_heads=n_heads,
            n_points=n_points,
        )
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(num_layers)])
        self.num_layers = num_layers
        self.n_levels = n_levels
        self.d_model = d_model

        self.ref_point_head = MLP(d_model, d_model, d_model, 2)

        dim_t = torch.arange(d_model // 2, dtype=torch.float32)
        dim_t = 10000 ** (2 * (dim_t // 2) / (d_model // 2))
        self.register_buffer("dim_t", dim_t)
        self.scale = 2 * math.pi

    @staticmethod
    def flatten_multi_level_feats(srcs, masks):
        memory = []
        mem_mask = []
        spatial_shapes = []

        for src, mask in zip(srcs, masks):
            bsz, channels, h, w = src.shape
            memory.append(src.flatten(2).transpose(1, 2))
            spatial_shapes.append((h, w))
            if mask is not None:
                mem_mask.append(mask.flatten(1))

        memory = torch.cat(memory, dim=1)
        memory_padding_mask = torch.cat(mem_mask, dim=1) if mem_mask else None
        spatial_shapes = torch.as_tensor(spatial_shapes, dtype=torch.long, device=memory.device)
        level_start_index = torch.cat((spatial_shapes.new_zeros((1,)), spatial_shapes.prod(1).cumsum(0)[:-1]))
        return memory, memory_padding_mask, spatial_shapes, level_start_index

    def _sine_embedding(self, ref_kpts):
        x_embed = ref_kpts[..., 0:1] * self.scale
        y_embed = ref_kpts[..., 1:2] * self.scale

        pos_x = x_embed / self.dim_t
        pos_y = y_embed / self.dim_t

        pos_x = torch.stack((pos_x[..., 0::2].sin(), pos_x[..., 1::2].cos()), dim=-1).flatten(-2)
        pos_y = torch.stack((pos_y[..., 0::2].sin(), pos_y[..., 1::2].cos()), dim=-1).flatten(-2)

        return torch.cat((pos_y, pos_x), dim=-1)

    def forward(self, pose_q, ref_kpts, memory, memory_padding_mask, spatial_shapes, level_start_index):
        if spatial_shapes.shape[0] != self.n_levels:
            raise ValueError(f"Expected {self.n_levels} levels, got {spatial_shapes.shape[0]}")

        output = pose_q
        intermediate = []

        for layer in self.layers:
            pose_query_pos = self.ref_point_head(self._sine_embedding(ref_kpts))
            output = layer(
                output,
                pose_query_pos,
                ref_kpts,
                memory,
                spatial_shapes,
                level_start_index,
                memory_padding_mask,
            )
            intermediate.append(output)

        return torch.stack(intermediate)


class KeypointHeadFDR(nn.Module):
    def __init__(self, d_model=256):
        super().__init__()
        self.head = MLP(d_model, d_model, 2, 3)
        nn.init.constant_(self.head.layers[-1].weight, 0)
        nn.init.constant_(self.head.layers[-1].bias, 0)

    def forward(self, dec_out_pose):
        return self.head(dec_out_pose).sigmoid()


class PoseLQE(nn.Module):
    def __init__(self, d_model=256):
        super().__init__()
        self.reg_conf = MLP(d_model, d_model, 1, 2)
        nn.init.constant_(self.reg_conf.layers[-1].weight, 0)
        nn.init.constant_(self.reg_conf.layers[-1].bias, 0)

    def forward(self, dec_out_pose):
        instance_feat = dec_out_pose.mean(dim=2)
        return self.reg_conf(instance_feat)
