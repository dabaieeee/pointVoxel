import torch.nn as nn

import modules.functional as F
from modules.voxelization import Voxelization
from modules.shared_mlp import SharedMLP
from modules.se import SE3d
from modules.attention_add import VoxelPointAttentionFusion, VoxelPointAttentionFusion1

import torch

__all__ = ['PVConv']


class PVConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, resolution, module_add, with_se=False, normalize=True, eps=0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.resolution = resolution

        self.module_add = module_add  # 是否添加模块

        self.voxelization = Voxelization(resolution, normalize=normalize, eps=eps)
        voxel_layers = [
            nn.Conv3d(in_channels, out_channels, kernel_size, stride=1, padding=kernel_size // 2),
            nn.BatchNorm3d(out_channels, eps=1e-4),
            nn.LeakyReLU(0.1, True),
            nn.Conv3d(out_channels, out_channels, kernel_size, stride=1, padding=kernel_size // 2),
            nn.BatchNorm3d(out_channels, eps=1e-4),
            nn.LeakyReLU(0.1, True),
         ]
        if with_se:
            voxel_layers.append(SE3d(out_channels))
        self.voxel_layers = nn.Sequential(*voxel_layers)
        self.point_features = SharedMLP(in_channels, out_channels)

        # 新加：Attention 融合模块
        self.attn_fusion = VoxelPointAttentionFusion1(channels=out_channels)


    def forward(self, inputs):
        features, coords = inputs
        voxel_features, voxel_coords = self.voxelization(features, coords)
        voxel_features = self.voxel_layers(voxel_features)
        voxel_features = F.trilinear_devoxelize(voxel_features, voxel_coords, self.resolution, self.training)
        
        point_features = self.point_features(features)
        if self.module_add :
            # 注意力：
            fused_features = self.attn_fusion(point_features, voxel_features)
        else:
            fused_features = voxel_features + point_features

        return fused_features, coords

        # voxel_features.shape=torch.Size([32, 16, 4096])
            # 32	batch size，表示一批中有 32 个点云样本（frame/scene/patch 等单位）
            # 16	feature dimension，即每个点的特征维度为 16（由 voxel branch 输出的）
            # 4096	number of points per sample，每个样本中有 4096 个点






# class PVConvVPS(nn.Module):
#     def __init__(self, in_channels, out_channels, kernel_size, resolutions, module_add, with_se=False, normalize=True, eps=0):
#         super().__init__()
#         self.in_channels = in_channels
#         self.out_channels = out_channels
#         self.kernel_size = kernel_size
#         self.resolutions = resolutions  # list of voxel resolutions
#         self.module_add = module_add

#         # 多尺度 voxel 分支
#         self.voxel_branches = nn.ModuleList()
#         for res in resolutions:
#             branch = nn.Sequential(
#                 Voxelization(res, normalize=normalize, eps=eps),
#                 nn.Conv3d(in_channels, out_channels, kernel_size=1 if min(res) <= 4 else kernel_size, padding=0 if min(res) <= 4 else kernel_size // 2),
#                 nn.BatchNorm3d(out_channels, eps=1e-4),
#                 nn.LeakyReLU(0.1, True),
#                 nn.Conv3d(out_channels, out_channels, kernel_size=1 if min(res) <= 4 else kernel_size, padding=0 if min(res) <= 4 else kernel_size // 2),
#                 nn.BatchNorm3d(out_channels, eps=1e-4),
#                 nn.LeakyReLU(0.1, True),
#                 SE3d(out_channels) if with_se else nn.Identity()
#             )
#             self.voxel_branches.append(branch)

#         # 点分支不变
#         self.point_features = SharedMLP(in_channels, out_channels)

#         # 多尺度体素输出融合
#         self.fusion_linear = nn.Sequential(
#             nn.Linear(len(resolutions) * out_channels, out_channels),
#             nn.ReLU(inplace=True)
#         )

#         # 融合 voxel+point
#         self.attn_fusion = VoxelPointAttentionFusion1(channels=out_channels)


#     def forward(self, inputs):
#         features, coords = inputs

#         multi_scale_voxel_feats = []
#         for i, (res, branch) in enumerate(zip(self.resolutions, self.voxel_branches)):
#             voxelizer = branch[0]
#             conv_layers = branch[1:]

#             # voxelize
#             voxel_feat, voxel_coords = voxelizer(features, coords)
#             voxel_feat = conv_layers(voxel_feat)

#             # devoxelize
#             voxel_feat = F.trilinear_devoxelize(voxel_feat, voxel_coords, res, self.training)
#             multi_scale_voxel_feats.append(voxel_feat)

#         # 多尺度融合（concat）
#         voxel_fused = torch.cat(multi_scale_voxel_feats, dim=1)  # [B, C*num_scales, N]
#         voxel_fused = self.fusion_linear(voxel_fused.transpose(1, 2)).transpose(1, 2)  # [B, C, N]

#         point_feat = self.point_features(features)

#         if self.module_add:
#             fused = self.attn_fusion(point_feat, voxel_fused)
#         else:
#             fused = point_feat + voxel_fused

#         return fused, coords



class PVConvMultiScale(nn.Module):
# class PVConvMultiScale(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, resolutions, module_add, with_se=False, normalize=True, eps=0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.resolutions = resolutions  # 存储多尺度分辨率列表
        self.num_scales = len(resolutions)
        self.module_add = module_add
        
        # 存储每个分支的分辨率
        self.branch_resolutions = resolutions
        
        # 多尺度体素分支
        self.voxel_branches = nn.ModuleList()
        for res in resolutions:
            # 创建体素化模块
            voxelization = Voxelization(res, normalize=normalize, eps=eps)
            
            # 创建3D卷积序列
            voxel_layers = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size, padding=kernel_size//2),
                nn.BatchNorm3d(out_channels, eps=1e-4),
                nn.LeakyReLU(0.1, True),
                nn.Conv3d(out_channels, out_channels, kernel_size, padding=kernel_size//2),
                nn.BatchNorm3d(out_channels, eps=1e-4),
                nn.LeakyReLU(0.1, True),
            )
            
            # 添加SE模块（如果需要）
            if with_se:
                voxel_layers.append(SE3d(out_channels))
            
            # 将体素化和卷积层组合为一个分支
            self.voxel_branches.append(nn.ModuleDict({
                'voxelization': voxelization,
                'conv': voxel_layers
            }))

        # 点特征分支
        self.point_features = SharedMLP(in_channels, out_channels)
        
        # 多尺度特征融合模块
        self.scale_fusion = nn.Sequential(
            nn.Conv1d(out_channels * self.num_scales, out_channels, 1),
            nn.BatchNorm1d(out_channels),
            nn.LeakyReLU(0.1, True)
        )
        
        # 注意力融合模块（如果需要）
        self.attn_fusion = VoxelPointAttentionFusion1(out_channels) if module_add else None

    def forward(self, inputs):
        features, coords = inputs
        B, C, N = features.shape
        
        # 多尺度体素特征提取
        voxel_features_list = []
        for i, branch in enumerate(self.voxel_branches):
            # 获取当前分支的分辨率（从存储的列表中获取）
            current_res = self.branch_resolutions[i]
            
            # 体素化
            voxel_feats, voxel_coords = branch['voxelization'](features, coords)
            
            # 3D卷积
            voxel_feats = branch['conv'](voxel_feats)
            
            # 反体素化 - 使用存储的分辨率
            voxel_feats = F.trilinear_devoxelize(
                voxel_feats, 
                voxel_coords, 
                current_res,  # 使用存储的分辨率值
                self.training
            )
            voxel_features_list.append(voxel_feats)
        
        # 多尺度特征拼接与融合
        fused_voxel = torch.cat(voxel_features_list, dim=1)
        fused_voxel = self.scale_fusion(fused_voxel)
        
        # 点分支特征
        point_features = self.point_features(features)
        
        # 特征融合
        if self.module_add and self.attn_fusion is not None:
            fused_features = self.attn_fusion(point_features, fused_voxel)
        else:
            fused_features = point_features + fused_voxel

        return fused_features, coords
