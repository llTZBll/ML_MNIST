# -*- coding: utf-8 -*-
"""循环神经网络（RNN）模型定义"""

import torch
from torch import nn
from torch.functional import F


class RNNModel(nn.Module):
    """循环神经网络模型 - 用于MNIST手写数字识别
    
    将28x28的图像看作28个时间步，每个时间步输入28个特征
    """
    
    def __init__(self, input_size=28, hidden_size=128, num_layers=2, num_classes=10):
        """
        初始化循环神经网络
        
        Args:
            input_size: 每个时间步的输入特征维度 (28 for MNIST)
            hidden_size: 隐藏层维度
            num_layers: RNN层数
            num_classes: 输出类别数 (10 for MNIST)
        """
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # LSTM层
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0
        )
        
        # 全连接层
        self.fc = nn.Linear(hidden_size, num_classes)
        
    def forward(self, x):
        """
        前向传播
        
        Args:
            x: 输入张量 [batch_size, 1, 28, 28]
            
        Returns:
            输出logits [batch_size, 10]
        """
        # 将图像重塑为序列: [batch_size, 1, 28, 28] -> [batch_size, 28, 28]
        bsz = x.size(0)
        x = x.squeeze(1)  # 移除通道维度: [batch_size, 28, 28]
        
        # LSTM前向传播
        # x: [batch_size, 28, 28] (28个时间步，每个时间步28个特征)
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        # 使用最后一个时间步的输出
        # lstm_out: [batch_size, 28, hidden_size]
        # 取最后一个时间步: [batch_size, hidden_size]
        out = lstm_out[:, -1, :]
        
        # 全连接层
        out = self.fc(out)
        
        return out

