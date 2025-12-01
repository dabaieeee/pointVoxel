import functools

import torch.nn as nn

from modules import SharedMLP, PVConv, PointNetSAModule, PointNetAModule, PointNetFPModule, PVConvMultiScale

__all__ = ['create_mlp_components', 'create_pointnet_components',
           'create_pointnet2_sa_components', 'create_pointnet2_fp_modules']


# 依次执行 Linear → BatchNorm1d → ReLU
def _linear_bn_relu(in_channels, out_channels):
    return nn.Sequential(
        nn.Linear(in_channels, out_channels), 
        nn.BatchNorm1d(out_channels), 
        nn.ReLU(True)
        )


def create_mlp_components(in_channels, out_channels, classifier=False, dim=2, width_multiplier=1):

    # classifier: 最后一层是否是分类器（不接 ReLU）。
    # dim: 如果是 1 表示一维，如果是 2 表示 二维。
    # width_multiplier: 通道宽度缩放比例。

    r = width_multiplier

    if dim == 1:
        block = _linear_bn_relu
    else:
        block = SharedMLP
    
    # 保证是列表格式
        # 如果是空列表或 [None]，说明没有 MLP，返回一个空模块 nn.Sequential()
    if not isinstance(out_channels, (list, tuple)):
        out_channels = [out_channels]
    if len(out_channels) == 0 or (len(out_channels) == 1 and out_channels[0] is None):
        return nn.Sequential(), in_channels, in_channels

    # 灵活构建 MLP:
        # 比如：  out_channels = [128, 0.5, 256]
            # Linear(输入 → 128) + ReLU
            # Dropout(0.5)
            # Linear(128 → 256) + ReLU  
                # 如果是数字 → 做 Linear，如果小于 1 → 做 Dropout。
    layers = []    # 存放所有构建好的网络层
    for oc in out_channels[:-1]:    # 只遍历前 N-1 个
        if oc < 1:
            layers.append(nn.Dropout(oc))
        else:
            oc = int(r * oc)
            layers.append(block(in_channels, oc))
            in_channels = oc

    # classifier=True：
        # 直接添加 Linear 或 Conv1d，不加 ReLU（用于最终分类输出）

    # classifier=False：
        # 添加带 ReLU 的模块（用于普通的中间层）
    if dim == 1:
        if classifier:
            layers.append(nn.Linear(in_channels, out_channels[-1]))
        else:
            layers.append(_linear_bn_relu(in_channels, int(r * out_channels[-1])))
    else:
        if classifier:
            layers.append(nn.Conv1d(in_channels, out_channels[-1], 1))
        else:
            layers.append(SharedMLP(in_channels, int(r * out_channels[-1])))
    return layers, out_channels[-1] if classifier else int(r * out_channels[-1])


def create_pointnet_components(blocks, in_channels, module_add, use_multiscale, with_se=False, normalize=True, eps=0,
                               width_multiplier=1, voxel_resolution_multiplier=1):
    r, vr = width_multiplier, voxel_resolution_multiplier
    layers, concat_channels = [], 0
    
    for out_channels, num_blocks, voxel_resolution in blocks:
        out_channels = int(r * out_channels)
        
        # 处理不使用体素卷积的层（SharedMLP）
        if voxel_resolution is None:
            block = SharedMLP
            for _ in range(num_blocks):
                layers.append(block(in_channels, out_channels))
                in_channels = out_channels
                concat_channels += out_channels
            continue
        
        # 处理使用体素卷积的层
        for _ in range(num_blocks):
            if use_multiscale:
                # 多尺度模式 - 确保分辨率是列表形式
                if isinstance(voxel_resolution, int):
                    resolutions = [int(vr * voxel_resolution)]  # 单分辨率转为列表
                elif isinstance(voxel_resolution, (list, tuple)):
                    resolutions = [int(vr * res) for res in voxel_resolution]
                else:
                    raise ValueError(f"Invalid voxel_resolution type: {type(voxel_resolution)}")
                
                # 使用多尺度PVConv
                layers.append(
                    PVConvMultiScale(
                        in_channels=in_channels,
                        out_channels=out_channels,
                        kernel_size=3,
                        resolutions=resolutions,
                        module_add=module_add,
                        with_se=with_se,
                        normalize=normalize,
                        eps=eps
                    )
                )
            else:
                # 单尺度模式 - 使用原始PVConv
                block = functools.partial(
                    PVConv, 
                    kernel_size=3, 
                    resolution=int(vr * voxel_resolution),
                    with_se=with_se, 
                    normalize=normalize, 
                    eps=eps, 
                    module_add=module_add
                )
                layers.append(block(in_channels, out_channels))
            
            in_channels = out_channels
            concat_channels += out_channels
            
    return layers, in_channels, concat_channels

# def create_pointnet_components(blocks, in_channels, module_add, with_se=False, normalize=True, eps=0,
#                                width_multiplier=1, voxel_resolution_multiplier=1):
#     # normalize=True, eps=0,      # 是否归一化、归一化中的 ε
#     # with_se=False,              # 是否使用 SE 注意力机制

#     r, vr = width_multiplier, voxel_resolution_multiplier

#     layers, concat_channels = [], 0
#     # blocks 定义了多个 stage
#     # 例如：blocks = [(64, 1, 32), (128, 2, 16), (512, 1, None), (2048, 1, None)]
#     #     表示：
#     #         第一层：输出 64 通道，1 个 block，体素分辨率 32。
#     #         第二层：输出 128 通道，2 个 block，体素分辨率 16。
#     #         后两层是 SharedMLP（非体素卷积，表示用点 MLP 代替 PVConv）。

#     for out_channels, num_blocks, voxel_resolution in blocks:
#         out_channels = int(r * out_channels)

#         if voxel_resolution is None:
#             block = SharedMLP
#         else:
#             # 构造一个 带默认参数的 PVConv 构造函数
#             #   后续只需要传入 in_channels 和 out_channels
#             block = functools.partial(PVConv, kernel_size=3, resolution=int(vr * voxel_resolution),
#                                       with_se=with_se, normalize=normalize, eps=eps, module_add=module_add)
#             # block = functools.partial(PVConvVPS, kernel_size=3, 
#             #                           with_se=with_se, normalize=normalize, eps=eps, module_add=module_add,
#             #                           resolutions=[(32,32,32), (16,16,16), (8,8,8)])
#         for _ in range(num_blocks):
#             layers.append(block(in_channels, out_channels))
#             # 每层的输入就是上一层的输出
#             in_channels = out_channels


#             concat_channels += out_channels
#     return layers, in_channels, concat_channels


# def create_pointnet_components(blocks, in_channels, module_add, with_se=False, normalize=True, eps=0,
#                                width_multiplier=1, voxel_resolution_multiplier=1):
#     r, vr = width_multiplier, voxel_resolution_multiplier
#     layers, concat_channels = [], 0
    
#     for out_channels, num_blocks, voxel_resolutions in blocks:
#         out_channels = int(r * out_channels)
        
#         # 处理None情况（不使用体素卷积的层）
#         if voxel_resolutions is None:
#             block = SharedMLP
#             for _ in range(num_blocks):
#                 layers.append(block(in_channels, out_channels))
#                 in_channels = out_channels
#                 concat_channels += out_channels
#             continue
        
#         # 处理多尺度配置
#         if isinstance(voxel_resolutions, int):
#             voxel_resolutions = [voxel_resolutions]  # 兼容单尺度
        
#         for _ in range(num_blocks):
#             # 使用多尺度PVConv
#             layers.append(
#                 PVConvVPS(
#                     in_channels=in_channels,
#                     out_channels=out_channels,
#                     kernel_size=3,
#                     resolutions=[int(vr * res) for res in voxel_resolutions],
#                     module_add=module_add,
#                     with_se=with_se,
#                     normalize=normalize,
#                     eps=eps
#                 )
#             )
#             in_channels = out_channels
#             concat_channels += out_channels
            
#     return layers, in_channels, concat_channels


def create_pointnet2_sa_components(sa_blocks, extra_feature_channels, with_se=False, normalize=True, eps=0,
                                   width_multiplier=1, voxel_resolution_multiplier=1):
    r, vr = width_multiplier, voxel_resolution_multiplier
    in_channels = extra_feature_channels + 3

    # sa_blocks = [
    #   (
    #     (64, 2, 16),               # conv_configs: 输出64通道，2层卷积，voxel分辨率16
    #     (512, 0.1, 32, [64, 128])  # sa_configs: 采样512点，半径0.1，找32邻居，输出两个MLP层
    #   ),
    #   (
    #     None,                      # 不用卷积
    #     (None, None, None, [256])  # 全局池化，输出256
    #   )
    # ]


    sa_layers = []         # 存放构造好的 SA 层
    sa_in_channels = []    # 每个 SA 层输入的通道数
    for conv_configs, sa_configs in sa_blocks:
        sa_in_channels.append(in_channels)
        sa_blocks = []
        if conv_configs is not None:
            out_channels, num_blocks, voxel_resolution = conv_configs
            out_channels = int(r * out_channels)
            if voxel_resolution is None:
                # 如果没有体素化，就用普通的 MLP
                block = SharedMLP
            else:
                block = functools.partial(PVConv, kernel_size=3, resolution=int(vr * voxel_resolution),
                                          with_se=with_se, normalize=normalize, eps=eps)
            for _ in range(num_blocks):
                sa_blocks.append(block(in_channels, out_channels))
                in_channels = out_channels
            extra_feature_channels = in_channels
        num_centers, radius, num_neighbors, out_channels = sa_configs
        _out_channels = []
        for oc in out_channels:
            if isinstance(oc, (list, tuple)):
                _out_channels.append([int(r * _oc) for _oc in oc])
            else:
                _out_channels.append(int(r * oc))
        out_channels = _out_channels
        if num_centers is None:
            block = PointNetAModule       # 不采样（全局 SA），比如全局场景分类
        else:
            # 采样，PointNetSAModule: 会采样 num_centers 个中心点，邻域半径为 radius，找 num_neighbors 个邻居。
            block = functools.partial(PointNetSAModule, num_centers=num_centers, radius=radius,
                                      num_neighbors=num_neighbors)
        sa_blocks.append(block(in_channels=extra_feature_channels, out_channels=out_channels,
                               include_coordinates=True))
        in_channels = extra_feature_channels = sa_blocks[-1].out_channels
        if len(sa_blocks) == 1:
            sa_layers.append(sa_blocks[0])
        else:
            sa_layers.append(nn.Sequential(*sa_blocks))

    return sa_layers, sa_in_channels, in_channels, 1 if num_centers is None else num_centers


# 将稀疏特征上采样回原始点，这一步就是 FP
def create_pointnet2_fp_modules(fp_blocks, in_channels, sa_in_channels, with_se=False, normalize=True, eps=0,
                                width_multiplier=1, voxel_resolution_multiplier=1):
    r, vr = width_multiplier, voxel_resolution_multiplier

    fp_layers = []
    for fp_idx, (fp_configs, conv_configs) in enumerate(fp_blocks):
        fp_blocks = []
        out_channels = tuple(int(r * oc) for oc in fp_configs)
        fp_blocks.append(
            PointNetFPModule(in_channels=in_channels + sa_in_channels[-1 - fp_idx], out_channels=out_channels)
        )
        in_channels = out_channels[-1]
        if conv_configs is not None:
            out_channels, num_blocks, voxel_resolution = conv_configs
            out_channels = int(r * out_channels)
            if voxel_resolution is None:
                block = SharedMLP
            else:
                block = functools.partial(PVConv, kernel_size=3, resolution=int(vr * voxel_resolution),
                                          with_se=with_se, normalize=normalize, eps=eps)
            for _ in range(num_blocks):
                fp_blocks.append(block(in_channels, out_channels))
                in_channels = out_channels
        if len(fp_blocks) == 1:
            fp_layers.append(fp_blocks[0])
        else:
            fp_layers.append(nn.Sequential(*fp_blocks))

    return fp_layers, in_channels

