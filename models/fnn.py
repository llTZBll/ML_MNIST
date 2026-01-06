# -*- coding: utf-8 -*-
"""前馈神经网络（FNN）模型定义"""

import torch
from torch import nn
from torch.functional import F


class FNNModel(nn.Module):
    """前馈神经网络模型 - 用于MNIST手写数字识别"""
    
    def __init__(self, input_size=28*28, hidden_size=128, num_classes=10):
        """
        初始化前馈神经网络
        
        Args:
            input_size: 输入特征维度 (28*28=784 for MNIST)
            hidden_size: 隐藏层维度
            num_classes: 输出类别数 (10 for MNIST)
        """
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)
        
    def forward(self, x):
        """
        前向传播
        
        Args:
            x: 输入张量 [batch_size, 1, 28, 28]
            
        Returns:
            输出logits [batch_size, 10]
        """
        bsz = x.shape[0]
        # 展平图像
        x = x.view(bsz, -1)
        # 第一个全连接层
        x = self.fc1(x)
        x = F.relu(x)
        # 第二个全连接层
        x = self.fc2(x)
        return x

