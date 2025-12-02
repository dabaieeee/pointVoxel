# configs/semantic_kitti/pvcnn.py

from utils.config import Config, configs
from datasets.semantic_kitti import SemanticKITTI
from models.s3dis import PVCNN  # 直接复用 S3DIS 的 PVCNN 语义分割头

# ------------ 数据集配置 ------------

# SemanticKITTI 类别数
configs.data.num_classes = 19

# 用 Config 包一层，和 S3DIS/ShapeNet 的写法一致
configs.dataset = Config(SemanticKITTI)
configs.dataset.root = '/mnt/data0/lqc/public_dataset/SemanticKITTI/dataset/sequences'
configs.dataset.num_points = 4096   # 或者 8192，看显存
configs.dataset.with_normalized_coords = True
# 训练/测试用哪些序列
configs.dataset.sequences = {
    'train': ['00', '01', '02', '03', '04'],
    'test':  ['08'],
}
configs.dataset.voxel_size = 0.05
configs.dataset.max_voxels = 84000

# ------------ 模型配置 ------------

# 创建 PVCNN 模型 Config
configs.model = Config(PVCNN)
configs.model.num_classes = configs.data.num_classes

# 你在 datasets/semantic_kitti.py 里构造的特征是 7 维：
# [x_local, y_local, z_local, reflectivity, x_norm, y_norm, z_norm]
# PVCNN 里 coords = inputs[:, :3, :]，剩下 4 维是额外特征
configs.model.extra_feature_channels = 4

# ------------ 训练配置（可按需改） ------------

if 'train' not in configs:
    configs.train = Config()

configs.train.batch_size = 16        # 根据显存调
# configs.train.num_epochs = 100

import torch.optim as optim
configs.train.optimizer = Config(optim.Adam)
configs.train.optimizer.lr = 1e-3
configs.train.optimizer.weight_decay = 1e-4