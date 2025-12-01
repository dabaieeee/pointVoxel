from utils.config import configs

# PVConv 配置
# module_add: 是否使用注意力/加权融合（True/False）
# use_multiscale: 是否使用多尺度体素分支（True/False）
# width_multiplier: 网络宽度缩放（1 为原始宽度）
# configs.model.module_add = True
# configs.model.use_multiscale = False
configs.model.width_multiplier = 1
# configs.train.batch_size = 32