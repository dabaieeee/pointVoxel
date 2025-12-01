import torch
import torch.nn as nn


class VoxelPyramidModule(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.down1 = nn.Conv3d(in_channels, in_channels, kernel_size=2, stride=2)
        self.down2 = nn.Conv3d(in_channels, in_channels, kernel_size=2, stride=2)
        self.up1 = nn.ConvTranspose3d(in_channels, in_channels, kernel_size=2, stride=2)
        self.up2 = nn.ConvTranspose3d(in_channels, kernel_size=2, stride=2)

        self.fuse = nn.Sequential(
            nn.Conv3d(in_channels * 3, out_channels, kernel_size=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU()
        )

    def forward(self, x):
        x1 = x  # 原始分辨率
        x2 = self.down1(x1)  # 更粗
        x3 = self.down2(x2)  # 更粗

        x2_up = self.up1(x2)         # x2 -> x1 尺度
        x3_up = self.up2(self.up1(x3))  # x3 -> x1 尺度

        # 裁剪上采样结果以匹配 x1 尺寸（防止尺寸不一致）
        min_dim = [min(x1.size(d), x2_up.size(d), x3_up.size(d)) for d in range(2, 5)]
        x1 = x1[:, :, :min_dim[0], :min_dim[1], :min_dim[2]]
        x2_up = x2_up[:, :, :min_dim[0], :min_dim[1], :min_dim[2]]
        x3_up = x3_up[:, :, :min_dim[0], :min_dim[1], :min_dim[2]]

        x_cat = torch.cat([x1, x2_up, x3_up], dim=1)
        return self.fuse(x_cat)



class VoxelPyramidModule1(nn.Module):
    def __init__(self, in_channels, voxel_scales=(1, 2, 4)):
        super().__init__()
        self.voxel_scales = voxel_scales
        self.branches = nn.ModuleList()
        for scale in voxel_scales:
            self.branches.append(nn.Sequential(
                nn.Conv3d(in_channels, in_channels, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm3d(in_channels),
                nn.ReLU()
            ))

    def forward(self, voxel_features):
        out = []
        for scale, branch in zip(self.voxel_scales, self.branches):
            pooled = F.avg_pool3d(voxel_features, kernel_size=scale, stride=scale)
            out.append(F.interpolate(branch(pooled), size=voxel_features.shape[-3:], mode='trilinear', align_corners=False))
        return torch.cat(out, dim=1)