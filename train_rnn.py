# -*- coding: utf-8 -*-
"""训练循环神经网络（RNN）模型"""

import torch
import numpy as np
import os
from torch import optim
from torch.functional import F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm
import config
from models import RNNModel

def train_model():
    """训练RNN模型"""
    # 设置设备
    device = config.DEVICE if torch.cuda.is_available() else 'cpu'
    print('使用设备: {}'.format(device))
    
    # 加载数据集
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(config.MEAN, config.STD)
    ])
    
    train_dataset = datasets.MNIST(
        config.DATA_DIR, 
        train=True, 
        download=True, 
        transform=transform
    )
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config.BATCH_SIZE, 
        shuffle=True, 
        num_workers=4
    )
    
    test_dataset = datasets.MNIST(
        config.DATA_DIR, 
        train=False, 
        download=True, 
        transform=transform
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=config.BATCH_SIZE, 
        shuffle=False, 
        num_workers=4
    )
    
    # 初始化模型
    model = RNNModel(
        input_size=28, 
        hidden_size=128, 
        num_layers=2, 
        num_classes=10
    )
    model.to(device)
    optimizer = optim.Adam(
        model.parameters(), 
        lr=config.LEARNING_RATE
    )
    
    print('模型结构:')
    print(model)
    print('\n开始训练...')
    
    # 训练
    model.train()
    for epoch in range(config.NUM_EPOCHS):
        losses = []
        with tqdm(train_loader) as pbar:
            for batch_idx, (data, target) in enumerate(pbar):
                data = data.to(device)
                target = target.to(device)
                
                optimizer.zero_grad()
                output = model(data)
                loss = F.cross_entropy(output, target)
                losses.append(loss.item())
                loss.backward()
                optimizer.step()
                
                pbar.set_description(
                    'Epoch: {} Loss: {:.4f}'.format(epoch, np.mean(losses[-100:]))
                )
    
    # 测试
    print('\n开始测试...')
    model.eval()
    results = []
    with torch.no_grad():
        with tqdm(test_loader) as pbar:
            for batch_idx, (data, target) in enumerate(pbar):
                data = data.to(device)
                target = target.to(device)
                output = model(data)
                pred = output.argmax(dim=1)
                result = pred == target
                results.extend(result.tolist())
                pbar.set_description('Test Acc: {:.4f}'.format(np.mean(results)))
    
    test_accuracy = np.mean(results)
    print('\n最终测试准确率: {:.4f}'.format(test_accuracy))
    
    # 保存模型
    os.makedirs(config.MODELS_DIR, exist_ok=True)
    model_path = os.path.join(config.MODELS_DIR, 'rnn_model.pth')
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'test_accuracy': test_accuracy,
        'num_epochs': config.NUM_EPOCHS,
        'batch_size': config.BATCH_SIZE,
        'model_name': 'RNNModel',
        'model_type': 'rnn',
    }, model_path)
    print('模型已保存到: {}'.format(model_path))
    
    return model_path, test_accuracy

if __name__ == '__main__':
    train_model()

