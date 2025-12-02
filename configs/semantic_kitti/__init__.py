import torch.optim as optim
import torch.nn as nn

from models.s3dis import PVCNN
from utils.config import Config, configs
from datasets.semantic_kitti import SemanticKITTI
from meters.s3dis import MeterS3DIS  # 如果想沿用 mIoU/mAcc 统计
from evaluate.s3dis.eval import evaluate  # 若暂时无评估可去掉


# model
configs.model = Config(PVCNN)
configs.model.num_classes = 19 # SemanticKITTI has 19 classes
configs.model.extra_feature_channels = 4

configs.dataset = Config(SemanticKITTI)
configs.dataset.num_points = 4096
configs.dataset.with_normalized_coords = True
configs.dataset.sequences = {
    'train': ['00', '01', '02', '03', '04'],
    'test': ['08'],
}
configs.dataset.voxel_size = 0.05
configs.dataset.max_voxels = 84000
configs.dataset.root = '/mnt/data0/lqc/public_dataset/SemanticKITTI/dataset/sequences'


configs.train = Config()
configs.train.num_epochs = 50
configs.train.batch_size = 256
configs.train.meters = Config()
configs.train.metrics = []      # 或者把 mIoU/mAcc 填进去
configs.train.metric = None
configs.train.criterion = Config(nn.CrossEntropyLoss)
configs.train.optimizer = Config(optim.Adam)
configs.train.optimizer.lr = 1e-3
configs.train.optimizer.weight_decay = 1e-4
# 如需 scheduler，也要 Config(...)

configs.train.optimizer.weight_decay = 1e-5
# train: scheduler

configs.train.scheduler = Config(optim.lr_scheduler.CosineAnnealingLR)
configs.train.scheduler.T_max = configs.train.num_epochs
