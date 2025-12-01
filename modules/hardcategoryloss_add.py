import torch
import torch.nn as nn
import torch.nn.functional as F


class HardCategoryLoss(nn.Module):
    def __init__(self, num_classes, update_freq, smoothing=0.1):
        """
        num_classes: 类别总数
        update_freq: 更新类别权重的频率（步数）
        smoothing: 平滑因子，防止权重为0
        """
        super().__init__()
        self.num_classes = num_classes
        self.update_freq = update_freq
        self.smoothing = smoothing
        
        # 初始化类别权重
        self.register_buffer('class_weights', torch.ones(num_classes))
        self.register_buffer('class_correct', torch.zeros(num_classes))
        self.register_buffer('class_total', torch.zeros(num_classes))
        self.register_buffer('global_step', torch.tensor(0))
        
        # 基础交叉熵损失
        self.ce = nn.CrossEntropyLoss(reduction='none')
    
    def update_class_weights(self):
        """更新类别权重基于类别准确率"""
        with torch.no_grad():
            # 计算每个类别的准确率
            class_acc = self.class_correct / (self.class_total + 1e-8)
            
            # 准确率越低权重越高（1 - 准确率）
            new_weights = 1.0 - class_acc
            
            # 应用平滑处理
            new_weights = new_weights * (1 - self.smoothing) + self.smoothing
            
            # 归一化权重
            new_weights = new_weights / new_weights.mean()
            
            # 更新权重
            self.class_weights.copy_(new_weights)
            
            # 重置统计
            self.class_correct.zero_()
            self.class_total.zero_()
    

    def forward(self, preds, targets):
        # 确保预测和目标张量维度正确
        if preds.dim() == 3:  # [B, C, N]
            # 计算每个点的损失
            per_point_loss = self.ce(preds, targets)  # [B, N]
            
            if self.training:
                with torch.no_grad():
                    # 获取预测类别 [B, N]
                    pred_classes = preds.argmax(dim=1)
                    
                    # 更新每个类别的正确预测数和总数
                    for cls in range(self.num_classes):
                        # 创建类别掩码 [B, N]
                        cls_mask = (targets == cls)
                        
                        # 统计正确预测数
                        correct = (pred_classes[cls_mask] == cls)
                        if correct.numel() > 0:  # 确保有元素
                            self.class_correct[cls] += correct.sum().item()
                        
                        # 统计总点数
                        self.class_total[cls] += cls_mask.sum().item()
                    
                    # 更新全局步数
                    self.global_step += 1
                    
                    # 定期更新类别权重
                    if self.global_step % self.update_freq == 0:
                        self.update_class_weights()
            
            # 为每个点分配其类别的权重
            weights = self.class_weights[targets]  # [B, N]
            
            # 加权平均损失
            return (per_point_loss * weights).mean()
        
        else:
            # 如果维度不匹配，使用标准交叉熵损失
            return self.ce(preds, targets).mean()

    # def forward(self, preds, targets):
    #     # 计算每个点的损失
    #     per_point_loss = self.ce(preds, targets)
        
    #     # 更新类别统计（仅在训练时）
    #     if self.training:
    #         with torch.no_grad():
    #             # 获取预测类别
    #             pred_classes = preds.argmax(dim=-1)
                
    #             # 更新每个类别的正确预测数和总数
    #             for cls in range(self.num_classes):
    #                 cls_mask = (targets == cls)
    #                 self.class_correct[cls] += (pred_classes[cls_mask] == cls).sum().item()
    #                 self.class_total[cls] += cls_mask.sum().item()
                
    #             # 更新全局步数
    #             self.global_step += 1
                
    #             # 定期更新类别权重
    #             if self.global_step % self.update_freq == 0:
    #                 self.update_class_weights()
        
    #     # 为每个点分配其类别的权重
    #     weights = self.class_weights[targets]
        
    #     # 加权平均损失
    #     return (per_point_loss * weights).mean()
