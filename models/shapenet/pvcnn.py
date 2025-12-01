import torch
import torch.nn as nn

from models.utils import create_pointnet_components, create_mlp_components

__all__ = ['PVCNN']


class PVCNN(nn.Module):
    blocks = ((64, 1, 32), (128, 2, 16), (512, 1, None), (2048, 1, None))

    def __init__(self, num_classes, num_shapes,
                 module_add, use_multiscale, extra_feature_channels=3,
                 width_multiplier=1, voxel_resolution_multiplier=1):
        super().__init__()
        assert extra_feature_channels >= 0
        self.in_channels = extra_feature_channels + 3
        self.num_shapes = num_shapes
        self.module_add = module_add
        self.use_multiscale = use_multiscale

        # PointNet ++ 风格的多层级特征提取器
        #   来自论文中 “PointNet branch” 
        #   体素分支
        layers, channels_point, concat_channels_point = create_pointnet_components(
            blocks=self.blocks, in_channels=self.in_channels, with_se=True, normalize=False,
            width_multiplier=width_multiplier, voxel_resolution_multiplier=voxel_resolution_multiplier
            , module_add=self.module_add, use_multiscale=self.use_multiscale
        )
        self.point_features = nn.ModuleList(layers)

        # 点云分支
        layers, _ = create_mlp_components(in_channels=(num_shapes + channels_point + concat_channels_point),
                                          out_channels=[256, 0.2, 256, 0.2, 128, num_classes],
                                          classifier=True, dim=2, width_multiplier=width_multiplier)
        # 最终对融合后的特征进行分类
            # 输出层为 num_classes，可用于语义分割
        self.classifier = nn.Sequential(*layers)

    def forward(self, inputs):
        # inputs : [B, in_channels + S, N]
            # B	               批量大小
            # N	               点数量
            # in_channels	   3D 坐标 + 额外特征
            # S	one-hot        向量（类别先验）
        features = inputs[:, :self.in_channels, :]
        one_hot_vectors = inputs[:, -self.num_shapes:, :]
        num_points = features.size(-1)

        # 坐标提取
        coords = features[:, :3, :]
        out_features_list = [one_hot_vectors]
        # PointNet branch
        for i in range(len(self.point_features)):
            features, _ = self.point_features[i]((features, coords))
            out_features_list.append(features)

        # 拼接全局最大池化特征
        out_features_list.append(features.max(dim=-1, keepdim=True).values.repeat([1, 1, num_points]))
        # 合并所有特征进行分类
        return self.classifier(torch.cat(out_features_list, dim=1))
