# models/modules/attention.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class VoxelPointAttentionFusion(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.voxel_proj = nn.Linear(channels, channels)
        self.point_proj = nn.Linear(channels, channels)
        self.attn = nn.Sequential(
            nn.Linear(channels * 2, channels),
            nn.ReLU(),
            nn.Linear(channels, 1),
            nn.Sigmoid()
        )

    def forward(self, point_feat, voxel_feat):
        # point_feat, voxel_feat: (B, C, N) → 先转置成 (B, N, C)
        point_feat = point_feat.transpose(1, 2)
        voxel_feat = voxel_feat.transpose(1, 2)
        p = self.point_proj(point_feat)
        v = self.voxel_proj(voxel_feat)
        fused = torch.cat([p, v], dim=-1)
        alpha = self.attn(fused)  # (B, N, 1)
        fused_feat = alpha * p + (1 - alpha) * v
        return fused_feat.transpose(1, 2)  # 转回 (B, C, N)



class VoxelPointAttentionFusion1(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(channels * 2, channels),
            nn.ReLU(inplace=True),
            nn.Linear(channels, 2)  # 输出两个通道的注意力权重
        )

    def forward(self, feat_voxel, feat_point):
        # feat_voxel, feat_point: [B, C, N]
        feat_cat = torch.cat([feat_voxel, feat_point], dim=1)  # [B, 2C, N]
        feat_cat_perm = feat_cat.permute(0, 2, 1)  # [B, N, 2C]

        attn = self.attention(feat_cat_perm)  # [B, N, 2]
        attn = F.softmax(attn, dim=-1)  # softmax over 2 channels
        attn = attn.permute(0, 2, 1)  # [B, 2, N]

        feat = attn[:, 0:1, :] * feat_voxel + attn[:, 1:2, :] * feat_point  # 加权和
        return feat
