# -*- coding: utf-8 -*-
"""可视化脚本 - 加载模型并进行可视化展示"""

import torch
import torch.nn.functional as F
import random
import os
from datetime import datetime
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm
import config
from models import FNNModel, CNNModel, RNNModel

# 配置matplotlib支持中文
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK JP', 'SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

def get_model_result_dir(model_type):
    """根据模型类型获取对应的结果目录"""
    model_type = model_type.lower()
    if model_type == 'fnn':
        return config.RESULTS_FNN_DIR
    elif model_type == 'cnn':
        return config.RESULTS_CNN_DIR
    elif model_type == 'rnn':
        return config.RESULTS_RNN_DIR
    else:
        return os.path.join(config.RESULTS_DIR, model_type)

def ensure_dirs_exist():
    """确保所有结果目录存在"""
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    os.makedirs(config.RESULTS_FNN_DIR, exist_ok=True)
    os.makedirs(config.RESULTS_CNN_DIR, exist_ok=True)
    os.makedirs(config.RESULTS_RNN_DIR, exist_ok=True)
    os.makedirs(config.COMPARISONS_DIR, exist_ok=True)

def load_model(model_path, device):
    """加载训练好的模型"""
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    
    # 根据模型类型加载相应的模型
    model_type = checkpoint.get('model_type', 'fnn')
    
    if model_type == 'fnn':
        model = FNNModel(input_size=28*28, hidden_size=128, num_classes=10)
    elif model_type == 'cnn':
        model = CNNModel(num_classes=10)
    elif model_type == 'rnn':
        model = RNNModel(input_size=28, hidden_size=128, num_layers=2, num_classes=10)
    else:
        raise ValueError('未知的模型类型: {}'.format(model_type))
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    print('模型类型: {}'.format(model_type.upper()))
    if 'test_accuracy' in checkpoint:
        print('模型测试准确率: {:.4f}'.format(checkpoint['test_accuracy']))
    
    return model, model_type, checkpoint

def save_model_results(model_type, test_accuracy, checkpoint, detailed_accuracy=None):
    """保存模型的详细运行结果到文本文件"""
    result_dir = get_model_result_dir(model_type)
    result_file = os.path.join(result_dir, 'results.txt')
    
    with open(result_file, 'w', encoding='utf-8') as f:
        f.write('='*60 + '\n')
        f.write('{} 模型详细运行结果\n'.format(model_type.upper()))
        f.write('='*60 + '\n')
        f.write('生成时间: {}\n'.format(datetime.now().strftime('%Y-%m-%d %H:%M:%S')))
        f.write('\n')
        
        # 模型基本信息
        f.write('【模型信息】\n')
        f.write('模型类型: {}\n'.format(model_type.upper()))
        f.write('模型名称: {}\n'.format(checkpoint.get('model_name', 'Unknown')))
        f.write('\n')
        
        # 训练参数
        f.write('【训练参数】\n')
        f.write('训练轮数: {}\n'.format(checkpoint.get('num_epochs', 'Unknown')))
        f.write('批次大小: {}\n'.format(checkpoint.get('batch_size', 'Unknown')))
        f.write('\n')
        
        # 测试结果
        f.write('【测试结果】\n')
        f.write('测试准确率: {:.4f}\n'.format(test_accuracy))
        if detailed_accuracy is not None:
            f.write('详细准确率: {:.4f}\n'.format(detailed_accuracy))
        if 'test_accuracy' in checkpoint:
            f.write('训练时保存的准确率: {:.4f}\n'.format(checkpoint['test_accuracy']))
        f.write('\n')
        
        # 文件信息
        f.write('【生成文件】\n')
        f.write('预测结果图: visualization.png\n')
        f.write('混淆矩阵图: confusion_matrix.png\n')
        f.write('\n')
        f.write('='*60 + '\n')
    
    print('详细运行结果已保存到 {}'.format(result_file))

def visualize_fnn_features(model, test_dataset, device, num_samples=5):
    """FNN模型专门可视化：权重分布和特征重要性"""
    from models import FNNModel
    model.eval()
    result_dir = get_model_result_dir('fnn')
    
    # 获取权重
    fc1_weight = model.fc1.weight.data.cpu().numpy()  # [128, 784]
    fc2_weight = model.fc2.weight.data.cpu().numpy()   # [10, 128]
    
    # 第一张图：权重分布对比（宽矮比例）
    fig1, ax1 = plt.subplots(figsize=(16, 4))
    ax1_twin = ax1.twinx()
    
    # 第一层权重分布
    n1, bins1, patches1 = ax1.hist(fc1_weight.flatten(), bins=50, alpha=0.6, 
                                   color='blue', edgecolor='navy', linewidth=0.5, label='第一层 (784→128)')
    ax1.set_xlabel('权重值', fontsize=12)
    ax1.set_ylabel('频数 (第一层)', fontsize=12, color='blue')
    ax1.tick_params(axis='y', labelcolor='blue')
    ax1.axvline(0, color='red', linestyle='--', linewidth=1.5, alpha=0.7, label='零值')
    ax1.grid(True, alpha=0.3, axis='x')
    
    # 第二层权重分布（使用右侧y轴）
    n2, bins2, patches2 = ax1_twin.hist(fc2_weight.flatten(), bins=50, alpha=0.6, 
                                        color='green', edgecolor='darkgreen', linewidth=0.5, label='第二层 (128→10)')
    ax1_twin.set_ylabel('频数 (第二层)', fontsize=12, color='green')
    ax1_twin.tick_params(axis='y', labelcolor='green')
    
    # 添加统计信息文本（移到右上角，避免与图例重叠）
    stats_text = (f'第一层: 均值={fc1_weight.mean():.6f}, 标准差={fc1_weight.std():.6f}, '
                 f'范围=[{fc1_weight.min():.4f}, {fc1_weight.max():.4f}]\n'
                 f'第二层: 均值={fc2_weight.mean():.6f}, 标准差={fc2_weight.std():.6f}, '
                 f'范围=[{fc2_weight.min():.4f}, {fc2_weight.max():.4f}]')
    ax1.text(0.98, 0.98, stats_text, transform=ax1.transAxes, fontsize=10,
             verticalalignment='top', horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))
    
    ax1.set_title('权重分布对比：第一层 vs 第二层', fontsize=13, fontweight='bold', pad=10)
    # 调整图例位置，避免重叠
    ax1.legend(loc='upper left', bbox_to_anchor=(0.02, 0.98))
    ax1_twin.legend(loc='upper right', bbox_to_anchor=(0.98, 0.98))
    
    plt.tight_layout()
    filename1 = os.path.join(result_dir, 'fnn_weights_analysis_1_distribution.png')
    plt.savefig(filename1, dpi=150, bbox_inches='tight')
    print('FNN权重分析图1（权重分布）已保存到 {}'.format(filename1))
    plt.close()
    
    # 第二张图：第一层神经元学习到的空间特征模式（稍微长一点，不那么扁）
    fig2, axes2 = plt.subplots(2, 4, figsize=(16, 6))
    axes2 = axes2.flatten()
    
    # 选择权重方差最大的神经元
    neuron_variances = np.var(fc1_weight, axis=1)
    top_neurons = np.argsort(neuron_variances)[-8:][::-1]
    
    weight_min = -np.abs(fc1_weight).max()
    weight_max = np.abs(fc1_weight).max()
    
    for idx, neuron_idx in enumerate(top_neurons):
        ax = axes2[idx]
        weight_2d = fc1_weight[neuron_idx].reshape(28, 28)
        im = ax.imshow(weight_2d, cmap='RdBu_r', interpolation='bilinear', 
                      vmin=weight_min, vmax=weight_max)
        ax.set_title(f'神经元 {neuron_idx}\n(方差: {neuron_variances[neuron_idx]:.4f})', 
                    fontsize=11, fontweight='bold', pad=5)
        ax.axis('off')
        # 移除colorbar，让所有图对齐
    
    fig2.suptitle('第一层神经元学习到的空间特征模式（权重方差最大的8个神经元）', 
                 fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    filename2 = os.path.join(result_dir, 'fnn_weights_analysis_2_spatial_features.png')
    plt.savefig(filename2, dpi=150, bbox_inches='tight')
    print('FNN权重分析图2（空间特征）已保存到 {}'.format(filename2))
    plt.close()
    
    # 第三张图：类别-神经元关系分析（宽矮比例，左右两个子图）
    fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(16, 4))
    
    # 左图：各数字类别对隐藏层神经元的依赖程度热力图
    neuron_importance = np.abs(fc2_weight).T  # [128, 10]
    im3a = ax3a.imshow(neuron_importance, aspect='auto', cmap='YlOrRd', 
                       interpolation='nearest', vmin=0, vmax=np.abs(fc2_weight).max())
    ax3a.set_title('各数字类别对隐藏层神经元的依赖程度', fontsize=12, fontweight='bold', pad=10)
    ax3a.set_xlabel('数字类别', fontsize=11)
    ax3a.set_ylabel('隐藏层神经元索引', fontsize=11)
    ax3a.set_xticks(range(10))
    ax3a.set_yticks(range(0, 128, 16))
    ax3a.set_yticklabels(range(0, 128, 16))
    cbar3a = plt.colorbar(im3a, ax=ax3a, fraction=0.046)
    cbar3a.set_label('权重绝对值', fontsize=10)
    
    # 右图：每个数字类别最重要的隐藏层神经元
    top_neurons_per_class = []
    for class_idx in range(10):
        top_neuron = np.argmax(np.abs(fc2_weight[class_idx]))
        top_neurons_per_class.append((class_idx, top_neuron, np.abs(fc2_weight[class_idx, top_neuron])))
    
    classes, neurons, weights = zip(*top_neurons_per_class)
    bars = ax3b.bar(range(10), weights, color=plt.cm.tab10(range(10)), 
                   alpha=0.8, edgecolor='black', linewidth=1.5)
    ax3b.set_title('各数字类别最重要的隐藏层神经元', fontsize=12, fontweight='bold', pad=10)
    ax3b.set_xlabel('数字类别', fontsize=11)
    ax3b.set_ylabel('最大权重绝对值', fontsize=11)
    ax3b.set_xticks(range(10))
    ax3b.set_xticklabels(range(10))
    ax3b.grid(True, alpha=0.3, axis='y')
    ax3b.set_ylim([0, max(weights) * 1.15])
    
    # 在柱状图上标注神经元索引
    for i, (class_idx, neuron_idx, weight) in enumerate(top_neurons_per_class):
        ax3b.text(i, weight + max(weights) * 0.02, f'N{neuron_idx}', 
                 ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    filename3 = os.path.join(result_dir, 'fnn_weights_analysis_3_class_neuron.png')
    plt.savefig(filename3, dpi=150, bbox_inches='tight')
    print('FNN权重分析图3（类别-神经元关系）已保存到 {}'.format(filename3))
    plt.close()
    
    # 2. 可视化输入像素的重要性（通过反向传播梯度）- 横向布局
    num_plots = min(num_samples, 6)
    # 改为横向布局：2行，每行多个样本（原图和梯度图并排）
    fig, axes = plt.subplots(2, num_plots, figsize=(4*num_plots, 8))
    if num_plots == 1:
        axes = axes.reshape(2, 1)
    
    for i in range(num_plots):
        data, target = random.choice(test_dataset)
        data_tensor = data.unsqueeze(0).to(device)
        data_tensor.requires_grad = True
        
        model.zero_grad()
        output = model(data_tensor)
        loss = output[0, target]
        loss.backward()
        
        # 获取输入梯度
        grad = data_tensor.grad.data[0, 0].cpu().numpy()
        grad_abs = np.abs(grad)
        
        # 第一行：显示原图
        im = transforms.ToPILImage()(data * config.STD[0] + config.MEAN[0])
        axes[0, i].imshow(im, cmap='gray')
        axes[0, i].set_title('原始图像\n(标签: {})'.format(target), fontsize=11, fontweight='bold')
        axes[0, i].axis('off')
        
        # 第二行：显示梯度重要性
        im_grad = axes[1, i].imshow(grad_abs, cmap='hot', interpolation='bilinear')
        axes[1, i].set_title('像素重要性 (梯度)\n(标签: {})'.format(target), fontsize=11, fontweight='bold')
        axes[1, i].axis('off')
        # 只在第一列添加colorbar
        if i == 0:
            plt.colorbar(im_grad, ax=axes[1, i], fraction=0.046, pad=0.04)
    
    plt.suptitle('FNN模型：输入像素重要性分析（通过梯度反向传播）', 
                fontsize=13, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    filename = os.path.join(result_dir, 'fnn_pixel_importance.png')
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print('FNN像素重要性图已保存到 {}'.format(filename))
    plt.close()

def visualize_cnn_features(model, test_dataset, device, num_samples=5):
    """CNN模型专门可视化：卷积特征图和滤波器"""
    from models import CNNModel
    model.eval()
    result_dir = get_model_result_dir('cnn')
    
    # 1. 可视化特征图
    fig, axes = plt.subplots(num_samples, 5, figsize=(15, 3*num_samples))
    if num_samples == 1:
        axes = axes.reshape(1, -1)
    
    for idx in range(num_samples):
        data, target = random.choice(test_dataset)
        data_tensor = data.unsqueeze(0).to(device)
        
        with torch.no_grad():
            # 提取各层特征图
            x = data_tensor
            # Conv1
            feat1 = F.relu(model.conv1(x))  # [1, 32, 28, 28]
            # Conv2
            feat2 = F.relu(model.conv2(feat1))  # [1, 64, 28, 28]
            # Pool1
            feat3 = model.pool1(feat2)  # [1, 64, 14, 14]
            # Conv3
            feat4 = F.relu(model.conv3(feat3))  # [1, 128, 14, 14]
            # Conv4
            feat5 = F.relu(model.conv4(feat4))  # [1, 128, 14, 14]
        
        # 显示原图
        im = transforms.ToPILImage()(data * config.STD[0] + config.MEAN[0])
        axes[idx, 0].imshow(im, cmap='gray')
        axes[idx, 0].set_title('原图 (标签: {})'.format(target), fontsize=10)
        axes[idx, 0].axis('off')
        
        # 显示各层特征图（选择部分通道）
        layers = [
            (feat1[0, 0].cpu().numpy(), 'Conv1 (32通道)'),
            (feat2[0, 0].cpu().numpy(), 'Conv2 (64通道)'),
            (feat3[0, 0].cpu().numpy(), 'Pool1后 (64通道)'),
            (feat4[0, 15].cpu().numpy(), 'Conv3 (128通道)'),
        ]
        
        for i, (feat_map, title) in enumerate(layers):
            axes[idx, i+1].imshow(feat_map, cmap='viridis')
            axes[idx, i+1].set_title(title, fontsize=10)
            axes[idx, i+1].axis('off')
    
    plt.tight_layout()
    filename = os.path.join(result_dir, 'cnn_feature_maps.png')
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print('CNN特征图可视化已保存到 {}'.format(filename))
    plt.close()
    
    # 3. 改进的层特征统计可视化（分开显示，避免重叠）
    data, target = random.choice(test_dataset)
    data_tensor = data.unsqueeze(0).to(device)
    
    with torch.no_grad():
        features = []
        x = data_tensor
        features.append(('输入', x[0, 0].cpu().numpy().flatten()))
        x = F.relu(model.conv1(x))
        features.append(('Conv1', x[0].cpu().numpy().flatten()))
        x = F.relu(model.conv2(x))
        features.append(('Conv2', x[0].cpu().numpy().flatten()))
        x = model.pool1(x)
        features.append(('Pool1', x[0].cpu().numpy().flatten()))
        x = F.relu(model.conv3(x))
        features.append(('Conv3', x[0].cpu().numpy().flatten()))
        x = F.relu(model.conv4(x))
        features.append(('Conv4', x[0].cpu().numpy().flatten()))
        x = model.pool2(x)
        features.append(('Pool2', x[0].cpu().numpy().flatten()))
    
    # 第一张图：特征值分布（分开显示，避免重叠）
    fig1, ax1 = plt.subplots(figsize=(16, 5))
    colors = plt.cm.tab10(np.linspace(0, 1, len(features)))
    
    # 使用不同的透明度，并添加图例
    for idx, (name, feat) in enumerate(features):
        # 只显示非零值的分布（避免零值过多导致看不清）
        feat_nonzero = feat[feat != 0]
        if len(feat_nonzero) > 0:
            ax1.hist(feat_nonzero, bins=50, alpha=0.6, label=name, 
                    color=colors[idx], edgecolor='black', linewidth=0.5)
    
    ax1.set_xlabel('特征值（非零值）', fontsize=12)
    ax1.set_ylabel('频数', fontsize=12)
    ax1.set_title('各层特征值分布（仅显示非零值，避免零值过多导致重叠）', fontsize=13, fontweight='bold')
    ax1.legend(loc='upper right', fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_yscale('log')  # 使用对数刻度，更好地显示不同数量级
    
    plt.tight_layout()
    filename1 = os.path.join(result_dir, 'cnn_layer_statistics_1_distribution.png')
    plt.savefig(filename1, dpi=150, bbox_inches='tight')
    print('CNN层统计图1（特征分布）已保存到 {}'.format(filename1))
    plt.close()
    
    # 第二张图：特征统计量
    fig2, ax2 = plt.subplots(figsize=(16, 5))
    layer_names = [f[0] for f in features]
    means = [np.mean(f[1]) for f in features]
    stds = [np.std(f[1]) for f in features]
    zeros_ratio = [np.sum(f[1] == 0) / len(f[1]) * 100 for f in features]  # 零值比例
    
    x_pos = np.arange(len(layer_names))
    width = 0.25
    
    bars1 = ax2.bar(x_pos - width, means, width, label='均值', alpha=0.8, color='blue')
    bars2 = ax2.bar(x_pos, stds, width, label='标准差', alpha=0.8, color='green')
    bars3 = ax2.bar(x_pos + width, zeros_ratio, width, label='零值比例(%)', alpha=0.8, color='red')
    
    ax2.set_xlabel('层', fontsize=12)
    ax2.set_ylabel('值', fontsize=12)
    ax2.set_title('各层特征统计量（均值、标准差、零值比例）', fontsize=13, fontweight='bold')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(layer_names, rotation=45, ha='right')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3, axis='y')
    
    # 在柱状图上标注数值
    for i, (mean, std, zero) in enumerate(zip(means, stds, zeros_ratio)):
        ax2.text(i - width, mean + max(means) * 0.02, f'{mean:.3f}', 
                ha='center', va='bottom', fontsize=8)
        ax2.text(i, std + max(stds) * 0.02, f'{std:.3f}', 
                ha='center', va='bottom', fontsize=8)
        ax2.text(i + width, zero + max(zeros_ratio) * 0.02, f'{zero:.1f}%', 
                ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    filename2 = os.path.join(result_dir, 'cnn_layer_statistics_2_statistics.png')
    plt.savefig(filename2, dpi=150, bbox_inches='tight')
    print('CNN层统计图2（统计量）已保存到 {}'.format(filename2))
    plt.close()
    
    # 4. Grad-CAM可视化（改进的类激活映射）
    fig, axes = plt.subplots(2, num_samples, figsize=(4*num_samples, 8))
    if num_samples == 1:
        axes = axes.reshape(2, 1)
    
    for idx in range(num_samples):
        data, target = random.choice(test_dataset)
        data_tensor = data.unsqueeze(0).to(device)
        
        # 前向传播，保存最后一个卷积层的特征图
        x = data_tensor
        x = F.relu(model.conv1(x))
        x = F.relu(model.conv2(x))
        x = model.pool1(x)
        x = F.relu(model.conv3(x))
        feat = F.relu(model.conv4(x))  # [1, 128, 14, 14]
        feat.retain_grad()  # 保留梯度
        
        # 继续前向传播
        x = model.pool2(feat)
        x = x.view(x.size(0), -1)
        x = F.relu(model.fc1(x))
        x = model.dropout(x)
        output = model.fc2(x)
        
        pred = output.argmax(dim=1).item()
        score = output[0, pred]
        
        # 反向传播
        model.zero_grad()
        score.backward(retain_graph=True)
        
        # 获取特征图的梯度
        gradients = feat.grad.data  # [1, 128, 14, 14]
        
        # 计算权重（梯度的全局平均池化）
        weights = torch.mean(gradients, dim=(2, 3), keepdim=True)  # [1, 128, 1, 1]
        
        # 计算Grad-CAM
        cam = torch.sum(weights * feat, dim=1, keepdim=True)  # [1, 1, 14, 14]
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=(28, 28), mode='bilinear', align_corners=False)
        cam = cam[0, 0].cpu().detach().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        
        # 显示原图
        im = transforms.ToPILImage()(data * config.STD[0] + config.MEAN[0])
        axes[0, idx].imshow(im, cmap='gray')
        color = 'green' if pred == target else 'red'
        axes[0, idx].set_title('原图\n(标签: {}, 预测: {})'.format(target, pred), 
                              fontsize=11, fontweight='bold', color=color)
        axes[0, idx].axis('off')
        
        # 显示Grad-CAM热力图（叠加在原图上）
        axes[1, idx].imshow(im, cmap='gray')
        im_cam = axes[1, idx].imshow(cam, cmap='jet', alpha=0.6, interpolation='bilinear')
        axes[1, idx].set_title('Grad-CAM热力图\n(红色=高激活区域)', 
                              fontsize=11, fontweight='bold')
        axes[1, idx].axis('off')
        if idx == 0:
            plt.colorbar(im_cam, ax=axes[1, idx], fraction=0.046, pad=0.04)
    
    plt.suptitle('CNN模型：Grad-CAM可视化（显示模型关注的图像区域）', 
                fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    filename = os.path.join(result_dir, 'cnn_cam.png')
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print('CNN类激活映射图已保存到 {}'.format(filename))
    plt.close()
    
    # 5. 多层特征图对比（展示特征从低级到高级的演变）
    fig, axes = plt.subplots(2, 4, figsize=(16, 6))
    axes = axes.flatten()
    
    data, target = random.choice(test_dataset)
    data_tensor = data.unsqueeze(0).to(device)
    
    with torch.no_grad():
        # 原图
        im = transforms.ToPILImage()(data * config.STD[0] + config.MEAN[0])
        axes[0].imshow(im, cmap='gray')
        axes[0].set_title('输入图像\n(标签: {})'.format(target), fontsize=11, fontweight='bold')
        axes[0].axis('off')
        
        # 各层特征图（选择最活跃的通道）
        x = data_tensor
        # Conv1 - 选择激活值最大的通道
        feat1 = F.relu(model.conv1(x))  # [1, 32, 28, 28]
        max_ch1 = torch.argmax(torch.mean(feat1, dim=(2, 3)))
        axes[1].imshow(feat1[0, max_ch1].cpu().numpy(), cmap='viridis')
        axes[1].set_title('Conv1\n(通道{}, 28×28)'.format(max_ch1.item()), fontsize=11, fontweight='bold')
        axes[1].axis('off')
        
        # Conv2
        feat2 = F.relu(model.conv2(feat1))  # [1, 64, 28, 28]
        max_ch2 = torch.argmax(torch.mean(feat2, dim=(2, 3)))
        axes[2].imshow(feat2[0, max_ch2].cpu().numpy(), cmap='viridis')
        axes[2].set_title('Conv2\n(通道{}, 28×28)'.format(max_ch2.item()), fontsize=11, fontweight='bold')
        axes[2].axis('off')
        
        # Pool1
        feat3 = model.pool1(feat2)  # [1, 64, 14, 14]
        max_ch3 = torch.argmax(torch.mean(feat3, dim=(2, 3)))
        axes[3].imshow(feat3[0, max_ch3].cpu().numpy(), cmap='viridis')
        axes[3].set_title('Pool1后\n(通道{}, 14×14)'.format(max_ch3.item()), fontsize=11, fontweight='bold')
        axes[3].axis('off')
        
        # Conv3
        feat4 = F.relu(model.conv3(feat3))  # [1, 128, 14, 14]
        max_ch4 = torch.argmax(torch.mean(feat4, dim=(2, 3)))
        axes[4].imshow(feat4[0, max_ch4].cpu().numpy(), cmap='viridis')
        axes[4].set_title('Conv3\n(通道{}, 14×14)'.format(max_ch4.item()), fontsize=11, fontweight='bold')
        axes[4].axis('off')
        
        # Conv4
        feat5 = F.relu(model.conv4(feat4))  # [1, 128, 14, 14]
        max_ch5 = torch.argmax(torch.mean(feat5, dim=(2, 3)))
        axes[5].imshow(feat5[0, max_ch5].cpu().numpy(), cmap='viridis')
        axes[5].set_title('Conv4\n(通道{}, 14×14)'.format(max_ch5.item()), fontsize=11, fontweight='bold')
        axes[5].axis('off')
        
        # Pool2
        feat6 = model.pool2(feat5)  # [1, 128, 7, 7]
        max_ch6 = torch.argmax(torch.mean(feat6, dim=(2, 3)))
        axes[6].imshow(feat6[0, max_ch6].cpu().numpy(), cmap='viridis')
        axes[6].set_title('Pool2后\n(通道{}, 7×7)'.format(max_ch6.item()), fontsize=11, fontweight='bold')
        axes[6].axis('off')
        
        # 最终预测
        output = model(data_tensor)
        probs = torch.softmax(output, dim=1)[0]
        pred = output.argmax(dim=1).item()
        confidence = probs[pred].item()
        axes[7].axis('off')
        axes[7].text(0.5, 0.5, f'预测: {pred}\n置信度: {confidence:.3f}\n真实: {target}', 
                     ha='center', va='center', fontsize=14, fontweight='bold',
                     bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        axes[7].set_title('最终预测', fontsize=11, fontweight='bold')
    
    plt.suptitle('CNN特征提取过程：从输入到输出的特征演变（选择每层最活跃的通道）', 
                fontsize=13, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    filename = os.path.join(result_dir, 'cnn_feature_evolution.png')
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print('CNN特征演变图已保存到 {}'.format(filename))
    plt.close()

def visualize_rnn_features(model, test_dataset, device, num_samples=5):
    """RNN模型专门可视化：序列处理和隐藏状态变化"""
    from models import RNNModel
    model.eval()
    result_dir = get_model_result_dir('rnn')
    
    # 1. 可视化不同时间步的隐藏状态（横向布局：3行，num_samples列）
    fig, axes = plt.subplots(3, num_samples, figsize=(6*num_samples, 12))
    if num_samples == 1:
        axes = axes.reshape(-1, 1)
    
    for idx in range(num_samples):
        data, target = random.choice(test_dataset)
        data_tensor = data.unsqueeze(0).to(device)
        
        with torch.no_grad():
            # 将图像转换为序列
            x = data_tensor.squeeze(1)  # [1, 28, 28]
            
            # 获取LSTM所有时间步的输出
            lstm_out, (h_n, c_n) = model.lstm(x)
            # lstm_out: [1, 28, 128]
            
            # 显示原图（第一行）
            im = transforms.ToPILImage()(data * config.STD[0] + config.MEAN[0])
            axes[0, idx].imshow(im, cmap='gray')
            axes[0, idx].set_title('原图 (标签: {})'.format(target), fontsize=12)
            axes[0, idx].axis('off')
            
            # 可视化隐藏状态随时间的变化（选择部分维度）（第二行）
            hidden_states = lstm_out[0].cpu().numpy()  # [28, 128]
            selected_dims = [0, 32, 64, 96, 127]  # 选择5个维度
            
            for i, dim in enumerate(selected_dims):
                axes[1, idx].plot(range(28), hidden_states[:, dim], 
                                 label=f'Dim {dim}', alpha=0.7, linewidth=2)
            axes[1, idx].set_xlabel('时间步 (行)')
            axes[1, idx].set_ylabel('隐藏状态值')
            axes[1, idx].set_title('隐藏状态随时间变化 (部分维度)', fontsize=12)
            axes[1, idx].legend(fontsize=8)
            axes[1, idx].grid(True, alpha=0.3)
            
            # 可视化隐藏状态热力图（所有维度，所有时间步）（第三行）
            im_hidden = axes[2, idx].imshow(hidden_states.T, aspect='auto', 
                                           cmap='viridis', interpolation='nearest')
            axes[2, idx].set_xlabel('时间步 (行)')
            axes[2, idx].set_ylabel('隐藏维度')
            axes[2, idx].set_title('隐藏状态热力图 (128维 × 28时间步)', fontsize=12)
            plt.colorbar(im_hidden, ax=axes[2, idx])
    
    plt.tight_layout()
    filename = os.path.join(result_dir, 'rnn_hidden_states.png')
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print('RNN隐藏状态可视化已保存到 {}'.format(filename))
    plt.close()
    
    # 2. 可视化不同时间步对最终预测的贡献
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for idx in range(min(6, num_samples*2)):
        data, target = random.choice(test_dataset)
        data_tensor = data.unsqueeze(0).to(device)
        
        with torch.no_grad():
            x = data_tensor.squeeze(1)
            lstm_out, _ = model.lstm(x)
            
            # 计算每个时间步的输出（通过全连接层）
            contributions = []
            for t in range(28):
                out_t = model.fc(lstm_out[:, t, :])
                prob_t = torch.softmax(out_t, dim=1)[0, target].item()
                contributions.append(prob_t)
        
        # 显示原图
        im = transforms.ToPILImage()(data * config.STD[0] + config.MEAN[0])
        axes[idx].imshow(im, cmap='gray', extent=[0, 28, 0, 1], aspect='auto')
        
        # 叠加时间步贡献度
        axes[idx].plot(range(28), contributions, 'r-', linewidth=2, label='预测概率')
        axes[idx].fill_between(range(28), contributions, alpha=0.3, color='red')
        axes[idx].set_xlabel('时间步 (图像行)')
        axes[idx].set_ylabel('对正确类别的预测概率')
        axes[idx].set_title('时间步贡献度 (标签: {})'.format(target), fontsize=10)
        axes[idx].legend()
        axes[idx].grid(True, alpha=0.3)
    
    plt.tight_layout()
    filename = os.path.join(result_dir, 'rnn_timestep_contribution.png')
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print('RNN时间步贡献度图已保存到 {}'.format(filename))
    plt.close()
    
    # 3. 可视化LSTM的cell state和hidden state
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    data, target = random.choice(test_dataset)
    data_tensor = data.unsqueeze(0).to(device)
    
    with torch.no_grad():
        x = data_tensor.squeeze(1)
        lstm_out, (h_n, c_n) = model.lstm(x)
        
        # h_n: [2, 1, 128] (2层LSTM)
        # c_n: [2, 1, 128]
        
        # 可视化最后一层的hidden state和cell state
        h_last = h_n[-1, 0].cpu().numpy()  # [128]
        c_last = c_n[-1, 0].cpu().numpy()  # [128]
        
        axes[0].bar(range(128), h_last, alpha=0.7, color='blue', label='Hidden State')
        axes[0].set_xlabel('隐藏维度')
        axes[0].set_ylabel('值')
        axes[0].set_title('最终Hidden State (最后一层)', fontsize=12)
        axes[0].legend()
        axes[0].grid(True, alpha=0.3, axis='y')
        
        axes[1].bar(range(128), c_last, alpha=0.7, color='green', label='Cell State')
        axes[1].set_xlabel('隐藏维度')
        axes[1].set_ylabel('值')
        axes[1].set_title('最终Cell State (最后一层)', fontsize=12)
        axes[1].legend()
        axes[1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    filename = os.path.join(result_dir, 'rnn_final_states.png')
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print('RNN最终状态图已保存到 {}'.format(filename))
    plt.close()
    
    # 4. 隐藏状态演化轨迹（PCA降维可视化）
    try:
        from sklearn.decomposition import PCA
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        for idx in range(min(6, num_samples*2)):
            data, target = random.choice(test_dataset)
            data_tensor = data.unsqueeze(0).to(device)
            
            with torch.no_grad():
                x = data_tensor.squeeze(1)
                lstm_out, _ = model.lstm(x)
                # lstm_out: [1, 28, 128]
                
                # 使用PCA降维到2D
                hidden_states = lstm_out[0].cpu().numpy()  # [28, 128]
                pca = PCA(n_components=2)
                hidden_2d = pca.fit_transform(hidden_states)  # [28, 2]
                
                # 显示原图
                im = transforms.ToPILImage()(data * config.STD[0] + config.MEAN[0])
                axes[idx].imshow(im, cmap='gray', extent=[0, 1, 0, 1], aspect='auto')
                
                # 在图像上叠加PCA轨迹
                # 归一化PCA坐标到图像范围
                x_norm = (hidden_2d[:, 0] - hidden_2d[:, 0].min()) / (hidden_2d[:, 0].max() - hidden_2d[:, 0].min() + 1e-8)
                y_norm = (hidden_2d[:, 1] - hidden_2d[:, 1].min()) / (hidden_2d[:, 1].max() - hidden_2d[:, 1].min() + 1e-8)
                
                # 绘制轨迹
                axes[idx].plot(x_norm, y_norm, 'r-', linewidth=2, alpha=0.7, label='隐藏状态轨迹')
                axes[idx].scatter(x_norm[0], y_norm[0], c='green', s=100, marker='o', label='起始', zorder=5)
                axes[idx].scatter(x_norm[-1], y_norm[-1], c='red', s=100, marker='s', label='结束', zorder=5)
                axes[idx].set_title('隐藏状态演化轨迹 (标签: {})\nPCA解释方差: {:.2%}'.format(
                    target, pca.explained_variance_ratio_.sum()), fontsize=10)
                axes[idx].legend(fontsize=8)
                axes[idx].axis('off')
        
        plt.tight_layout()
        filename = os.path.join(result_dir, 'rnn_hidden_trajectory.png')
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print('RNN隐藏状态演化轨迹图已保存到 {}'.format(filename))
        plt.close()
    except ImportError:
        print('警告: 未安装sklearn，跳过PCA可视化')
    
    # 5. 序列处理过程可视化（逐行扫描过程）
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for idx in range(min(6, num_samples*2)):
        data, target = random.choice(test_dataset)
        data_tensor = data.unsqueeze(0).to(device)
        
        with torch.no_grad():
            x = data_tensor.squeeze(1)  # [1, 28, 28]
            
            # 逐步处理序列，记录每个时间步的预测
            predictions_over_time = []
            h = None
            c = None
            
            for t in range(28):
                # 只输入到时间步t
                x_t = x[:, :t+1, :]  # [1, t+1, 28]
                lstm_out_t, (h_t, c_t) = model.lstm(x_t)
                # 使用最后一个时间步的输出
                out_t = model.fc(lstm_out_t[:, -1, :])
                prob_t = torch.softmax(out_t, dim=1)[0]
                predictions_over_time.append(prob_t.cpu().numpy())
                h, c = h_t, c_t
        
        # 可视化预测概率随时间的变化
        predictions_array = np.array(predictions_over_time)  # [28, 10]
        
        # 显示原图
        im = transforms.ToPILImage()(data * config.STD[0] + config.MEAN[0])
        axes[idx].imshow(im, cmap='gray', extent=[0, 28, 0, 1], aspect='auto')
        
        # 叠加预测概率曲线（只显示正确类别和预测类别）
        pred_class = np.argmax(predictions_array[-1])
        axes[idx].plot(range(28), predictions_array[:, target], 'g-', linewidth=2, 
                      label=f'真实类别 {target}', alpha=0.8)
        axes[idx].plot(range(28), predictions_array[:, pred_class], 'r-', linewidth=2, 
                      label=f'预测类别 {pred_class}', alpha=0.8)
        axes[idx].fill_between(range(28), predictions_array[:, target], alpha=0.3, color='green')
        axes[idx].fill_between(range(28), predictions_array[:, pred_class], alpha=0.3, color='red')
        axes[idx].set_xlabel('时间步 (已处理的行数)')
        axes[idx].set_ylabel('预测概率')
        axes[idx].set_title('序列处理过程 (标签: {}, 预测: {})'.format(target, pred_class), fontsize=10)
        axes[idx].legend(fontsize=8)
        axes[idx].grid(True, alpha=0.3)
        axes[idx].set_ylim([0, 1])
    
    plt.tight_layout()
    filename = os.path.join(result_dir, 'rnn_sequence_processing.png')
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print('RNN序列处理过程图已保存到 {}'.format(filename))
    plt.close()
    
    # 6. 不同层的隐藏状态对比（多层LSTM）
    if model.num_layers > 1:
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        axes = axes.flatten()
        
        data, target = random.choice(test_dataset)
        data_tensor = data.unsqueeze(0).to(device)
        
        with torch.no_grad():
            x = data_tensor.squeeze(1)
            lstm_out, (h_n, c_n) = model.lstm(x)
            
            # h_n: [num_layers, 1, 128]
            # 可视化每一层的最终隐藏状态
            for layer_idx in range(model.num_layers):
                h_layer = h_n[layer_idx, 0].cpu().numpy()  # [128]
                c_layer = c_n[layer_idx, 0].cpu().numpy()  # [128]
                
                # 隐藏状态
                axes[layer_idx*2].bar(range(128), h_layer, alpha=0.7, color='blue')
                axes[layer_idx*2].set_xlabel('隐藏维度')
                axes[layer_idx*2].set_ylabel('值')
                axes[layer_idx*2].set_title('第{}层 Hidden State'.format(layer_idx+1), fontsize=12)
                axes[layer_idx*2].grid(True, alpha=0.3, axis='y')
                
                # Cell状态
                axes[layer_idx*2+1].bar(range(128), c_layer, alpha=0.7, color='green')
                axes[layer_idx*2+1].set_xlabel('隐藏维度')
                axes[layer_idx*2+1].set_ylabel('值')
                axes[layer_idx*2+1].set_title('第{}层 Cell State'.format(layer_idx+1), fontsize=12)
                axes[layer_idx*2+1].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        filename = os.path.join(result_dir, 'rnn_multi_layer_states.png')
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print('RNN多层状态对比图已保存到 {}'.format(filename))
        plt.close()
    
    # 7. 隐藏状态相似度矩阵（展示不同时间步之间的相似性）
    try:
        from sklearn.metrics.pairwise import cosine_similarity
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        for idx in range(min(6, num_samples*2)):
            data, target = random.choice(test_dataset)
            data_tensor = data.unsqueeze(0).to(device)
            
            with torch.no_grad():
                x = data_tensor.squeeze(1)
                lstm_out, _ = model.lstm(x)
                # lstm_out: [1, 28, 128]
                
                hidden_states = lstm_out[0].cpu().numpy()  # [28, 128]
                
                # 计算时间步之间的余弦相似度
                similarity_matrix = cosine_similarity(hidden_states)  # [28, 28]
            
            # 显示原图
            im = transforms.ToPILImage()(data * config.STD[0] + config.MEAN[0])
            axes[idx].imshow(im, cmap='gray', extent=[0, 28, 0, 28], aspect='auto', alpha=0.3)
            
            # 叠加相似度矩阵
            im_sim = axes[idx].imshow(similarity_matrix, cmap='hot', interpolation='nearest', 
                                      alpha=0.7, aspect='auto', extent=[0, 28, 0, 28])
            axes[idx].set_xlabel('时间步')
            axes[idx].set_ylabel('时间步')
            axes[idx].set_title('隐藏状态相似度矩阵 (标签: {})'.format(target), fontsize=10)
            plt.colorbar(im_sim, ax=axes[idx])
        
        plt.tight_layout()
        filename = os.path.join(result_dir, 'rnn_similarity_matrix.png')
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print('RNN相似度矩阵图已保存到 {}'.format(filename))
        plt.close()
    except ImportError:
        print('警告: 未安装sklearn，跳过相似度矩阵可视化')

def visualize_single_prediction(model, test_dataset, device, num_samples=10, model_type='fnn'):
    """可视化单个预测结果"""
    model.eval()
    result_dir = get_model_result_dir(model_type)
    
    fig, axes = plt.subplots(2, 5, figsize=(12, 6))
    axes = axes.flatten()
    
    for i in range(num_samples):
        data, target = random.choice(test_dataset)
        data_tensor = data.unsqueeze(0).to(device)
        
        with torch.no_grad():
            output = model(data_tensor)
            pred = output.argmax(dim=1).item()
            probs = torch.softmax(output, dim=1)[0]
            confidence = probs[pred].item()
        
        # 反标准化显示图像
        im = transforms.ToPILImage()(data * config.STD[0] + config.MEAN[0])
        
        axes[i].imshow(im, cmap='gray')
        color = 'green' if pred == target else 'red'
        axes[i].set_title('Pred: {} (True: {})\nConf: {:.2f}'.format(
            pred, target, confidence), color=color, fontsize=10)
        axes[i].axis('off')
    
    plt.suptitle('{} 模型预测结果'.format(model_type.upper()), fontsize=14)
    plt.tight_layout()
    filename = os.path.join(result_dir, 'visualization.png')
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print('可视化结果已保存到 {}'.format(filename))
    plt.close()

def evaluate_model(model, test_loader, device):
    """评估模型在测试集上的准确率"""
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
    
    accuracy = np.mean(results)
    print('测试集准确率: {:.4f}'.format(accuracy))
    return accuracy

def visualize_confusion_matrix(model, test_loader, device, model_type='fnn'):
    """可视化混淆矩阵"""
    try:
        from sklearn.metrics import confusion_matrix
        import seaborn as sns
    except ImportError:
        print('警告: 未安装sklearn或seaborn，跳过混淆矩阵生成')
        return None
    
    model.eval()
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for data, target in test_loader:
            data = data.to(device)
            target = target.to(device)
            output = model(data)
            pred = output.argmax(dim=1)
            all_preds.extend(pred.cpu().numpy())
            all_targets.extend(target.cpu().numpy())
    
    cm = confusion_matrix(all_targets, all_preds)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=range(10), yticklabels=range(10))
    plt.xlabel('预测标签')
    plt.ylabel('真实标签')
    plt.title('{} 模型混淆矩阵'.format(model_type.upper()))
    plt.tight_layout()
    result_dir = get_model_result_dir(model_type)
    filename = os.path.join(result_dir, 'confusion_matrix.png')
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print('混淆矩阵已保存到 {}'.format(filename))
    plt.close()
    
    return cm

def count_parameters(model):
    """计算模型参数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_class_accuracy(model, test_loader, device, num_classes=10):
    """计算各类别的准确率"""
    model.eval()
    class_correct = [0] * num_classes
    class_total = [0] * num_classes
    
    with torch.no_grad():
        for data, target in test_loader:
            data = data.to(device)
            target = target.to(device)
            output = model(data)
            pred = output.argmax(dim=1)
            
            for i in range(len(target)):
                label = target[i].item()
                class_total[label] += 1
                if pred[i].item() == label:
                    class_correct[label] += 1
    
    class_accuracies = [class_correct[i] / class_total[i] if class_total[i] > 0 else 0 
                       for i in range(num_classes)]
    return class_accuracies

def compare_models(model_paths, device):
    """对比多个模型的性能，生成详细数据表格和可视化"""
    print('\n=== 模型对比 ===')
    
    # 加载数据
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(config.MEAN, config.STD)
    ])
    test_dataset = datasets.MNIST(
        config.DATA_DIR, 
        train=False, 
        download=False, 
        transform=transform
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=config.BATCH_SIZE, 
        shuffle=False, 
        num_workers=4
    )
    
    results = []
    models_data = []
    
    for model_path in model_paths:
        print('正在加载模型: {}'.format(model_path))
        model, model_type, checkpoint = load_model(model_path, device)
        
        # 计算测试准确率
        test_acc = evaluate_model(model, test_loader, device)
        
        # 计算参数量
        num_params = count_parameters(model)
        
        # 计算各类别准确率
        print('正在计算各类别准确率...')
        class_accuracies = get_class_accuracy(model, test_loader, device)
        
        # 获取训练参数
        num_epochs = checkpoint.get('num_epochs', 0)
        batch_size = checkpoint.get('batch_size', 0)
        
        results.append((model_type, test_acc))
        models_data.append({
            'model_type': model_type.upper(),
            'test_accuracy': float(test_acc),
            'num_parameters': int(num_params),
            'num_epochs': int(num_epochs),
            'batch_size': int(batch_size),
            'class_accuracies': [float(acc) for acc in class_accuracies],
            'model_path': model_path
        })
        print('{}: 准确率={:.4f}, 参数量={:,}'.format(model_type.upper(), test_acc, num_params))
    
    # 保存详细数据表格（CSV格式）
    try:
        import csv
        csv_file = os.path.join(config.COMPARISONS_DIR, 'model_comparison.csv')
        with open(csv_file, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            # 表头
            header = ['模型类型', '测试准确率', '参数量', '训练轮数', '批次大小']
            header.extend(['类别{}准确率'.format(i) for i in range(10)])
            writer.writerow(header)
            # 数据行
            for data in models_data:
                row = [
                    data['model_type'],
                    '{:.4f}'.format(data['test_accuracy']),
                    data['num_parameters'],
                    data['num_epochs'],
                    data['batch_size']
                ]
                row.extend(['{:.4f}'.format(acc) for acc in data['class_accuracies']])
                writer.writerow(row)
        print('详细对比数据表格（CSV）已保存到 {}'.format(csv_file))
    except Exception as e:
        print('保存CSV文件时出错: {}'.format(e))
    
    # 保存详细数据表格（JSON格式）
    try:
        import json
        json_file = os.path.join(config.COMPARISONS_DIR, 'model_comparison.json')
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump({
                'generation_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'models': models_data
            }, f, indent=2, ensure_ascii=False)
        print('详细对比数据表格（JSON）已保存到 {}'.format(json_file))
    except Exception as e:
        print('保存JSON文件时出错: {}'.format(e))
    
    # 1. 准确率对比柱状图
    model_types = [r[0].upper() for r in results]
    accuracies = [r[1] for r in results]
    
    plt.figure(figsize=(10, 6))
    colors = ['#3498db', '#2ecc71', '#e74c3c']
    bars = plt.bar(model_types, accuracies, color=colors[:len(model_types)])
    plt.ylabel('测试准确率', fontsize=12)
    plt.title('模型性能对比', fontsize=14, fontweight='bold')
    plt.ylim([0.85, 1.0])
    plt.grid(True, alpha=0.3, axis='y')
    
    # 在柱状图上显示数值
    for bar, acc in zip(bars, accuracies):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                '{:.4f}'.format(acc), ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    filename = os.path.join(config.COMPARISONS_DIR, 'model_comparison_accuracy.png')
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print('准确率对比图已保存到 {}'.format(filename))
    plt.close()
    
    # 2. 参数量对比
    param_counts = [data['num_parameters'] for data in models_data]
    plt.figure(figsize=(10, 6))
    bars = plt.bar(model_types, param_counts, color=colors[:len(model_types)])
    plt.ylabel('参数量', fontsize=12)
    plt.title('模型参数量对比', fontsize=14, fontweight='bold')
    plt.yscale('log')  # 使用对数刻度
    plt.grid(True, alpha=0.3, axis='y')
    
    # 在柱状图上显示数值
    for bar, count in zip(bars, param_counts):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.1,
                '{:,}'.format(count), ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    filename = os.path.join(config.COMPARISONS_DIR, 'model_comparison_parameters.png')
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print('参数量对比图已保存到 {}'.format(filename))
    plt.close()
    
    # 3. 各类别准确率对比
    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(10)
    width = 0.25
    
    for i, data in enumerate(models_data):
        offset = (i - len(models_data)/2 + 0.5) * width
        ax.bar(x + offset, data['class_accuracies'], width, 
               label=data['model_type'], color=colors[i], alpha=0.8)
    
    ax.set_xlabel('数字类别', fontsize=12)
    ax.set_ylabel('准确率', fontsize=12)
    ax.set_title('各类别准确率对比', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([str(i) for i in range(10)])
    ax.set_ylim([0.8, 1.0])
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    filename = os.path.join(config.COMPARISONS_DIR, 'model_comparison_class_accuracy.png')
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print('各类别准确率对比图已保存到 {}'.format(filename))
    plt.close()
    
    # 4. 混淆矩阵对比
    try:
        from sklearn.metrics import confusion_matrix
        import seaborn as sns
        
        num_models = len(models_data)
        fig, axes = plt.subplots(1, num_models, figsize=(6*num_models, 5))
        if num_models == 1:
            axes = [axes]
        
        for idx, (model_path, data) in enumerate(zip(model_paths, models_data)):
            model, model_type, _ = load_model(model_path, device)
            model.eval()
            
            all_preds = []
            all_targets = []
            
            with torch.no_grad():
                for batch_data, batch_target in test_loader:
                    batch_data = batch_data.to(device)
                    output = model(batch_data)
                    pred = output.argmax(dim=1).cpu()
                    all_preds.extend(pred.tolist())
                    all_targets.extend(batch_target.tolist())
            
            cm = confusion_matrix(all_targets, all_preds)
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx], 
                       cbar_kws={'label': '样本数'})
            axes[idx].set_xlabel('预测标签', fontsize=11)
            axes[idx].set_ylabel('真实标签', fontsize=11)
            axes[idx].set_title('{} 混淆矩阵'.format(data['model_type']), fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        filename = os.path.join(config.COMPARISONS_DIR, 'model_comparison_confusion_matrix.png')
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print('混淆矩阵对比图已保存到 {}'.format(filename))
        plt.close()
    except Exception as e:
        print('生成混淆矩阵对比图时出错: {}'.format(e))
    
    # 5. 性能雷达图
    try:
        # 选择关键指标
        categories = ['准确率', '参数量(归一化)', '类别0', '类别1', '类别2', '类别3', '类别4',
                     '类别5', '类别6', '类别7', '类别8', '类别9']
        
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
        
        # 计算角度
        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
        angles += angles[:1]  # 闭合
        
        for i, data in enumerate(models_data):
            values = [data['test_accuracy']]  # 准确率
            # 参数量归一化（取倒数，然后归一化到0-1）
            max_params = max([d['num_parameters'] for d in models_data])
            normalized_params = 1 - (data['num_parameters'] / max_params)  # 参数量越小越好
            values.append(normalized_params)
            # 各类别准确率
            values.extend(data['class_accuracies'])
            values += values[:1]  # 闭合
            
            ax.plot(angles, values, 'o-', linewidth=2, label=data['model_type'], color=colors[i])
            ax.fill(angles, values, alpha=0.15, color=colors[i])
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, fontsize=9)
        ax.set_ylim([0, 1])
        ax.set_title('模型性能雷达图', fontsize=14, fontweight='bold', pad=20)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=10)
        ax.grid(True)
        
        plt.tight_layout()
        filename = os.path.join(config.COMPARISONS_DIR, 'model_comparison_radar.png')
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print('性能雷达图已保存到 {}'.format(filename))
        plt.close()
    except Exception as e:
        print('生成雷达图时出错: {}'.format(e))
    
    # 6. 综合对比表格可视化
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.axis('tight')
    ax.axis('off')
    
    # 准备表格数据
    table_data = []
    headers = ['模型', '准确率', '参数量', '类别0', '类别1', '类别2', '类别3', '类别4',
               '类别5', '类别6', '类别7', '类别8', '类别9']
    
    for data in models_data:
        row = [data['model_type']]
        row.append('{:.4f}'.format(data['test_accuracy']))
        row.append('{:,}'.format(data['num_parameters']))
        row.extend(['{:.3f}'.format(acc) for acc in data['class_accuracies']])
        table_data.append(row)
    
    table = ax.table(cellText=table_data, colLabels=headers, 
                    cellLoc='center', loc='center',
                    colWidths=[0.12] + [0.065] * 12)
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2)
    
    # 设置表头样式
    for i in range(len(headers)):
        table[(0, i)].set_facecolor('#4CAF50')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # 设置数据行样式
    for i in range(1, len(table_data) + 1):
        for j in range(len(headers)):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#f0f0f0')
    
    plt.title('模型详细对比表格', fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    filename = os.path.join(config.COMPARISONS_DIR, 'model_comparison_table.png')
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print('对比表格图已保存到 {}'.format(filename))
    plt.close()
    
    # 保存对比结果到文本文件（保留原有功能）
    comparison_file = os.path.join(config.COMPARISONS_DIR, 'comparison_results.txt')
    with open(comparison_file, 'w', encoding='utf-8') as f:
        f.write('='*60 + '\n')
        f.write('模型性能对比结果\n')
        f.write('='*60 + '\n')
        f.write('生成时间: {}\n'.format(datetime.now().strftime('%Y-%m-%d %H:%M:%S')))
        f.write('\n')
        for data in models_data:
            f.write('{}:\n'.format(data['model_type']))
            f.write('  测试准确率: {:.4f}\n'.format(data['test_accuracy']))
            f.write('  参数量: {:,}\n'.format(data['num_parameters']))
            f.write('  训练轮数: {}\n'.format(data['num_epochs']))
            f.write('  批次大小: {}\n'.format(data['batch_size']))
            f.write('  各类别准确率:\n')
            for i, acc in enumerate(data['class_accuracies']):
                f.write('    类别{}: {:.4f}\n'.format(i, acc))
            f.write('\n')
        f.write('='*60 + '\n')
    print('对比结果文本文件已保存到 {}'.format(comparison_file))

def main():
    """主函数"""
    import sys
    
    # 确保所有目录存在
    ensure_dirs_exist()
    
    # 默认模型路径
    if len(sys.argv) > 1:
        model_paths = sys.argv[1:]
    else:
        # 默认加载所有模型
        model_paths = [
            'models/fnn_model.pth',
            'models/cnn_model.pth',
            'models/rnn_model.pth'
        ]
    
    device = config.DEVICE if torch.cuda.is_available() else 'cpu'
    print('使用设备: {}'.format(device))
    
    # 加载数据
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(config.MEAN, config.STD)
    ])
    
    test_dataset = datasets.MNIST(
        config.DATA_DIR, 
        train=False, 
        download=False, 
        transform=transform
    )
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=config.BATCH_SIZE, 
        shuffle=False, 
        num_workers=4
    )
    
    # 如果只指定一个模型，进行详细可视化
    if len(model_paths) == 1:
        model_path = model_paths[0]
        print('正在加载模型: {}'.format(model_path))
        model, model_type, checkpoint = load_model(model_path, device)
        
        # 评估模型
        print('\n正在评估模型...')
        test_accuracy = evaluate_model(model, test_loader, device)
        
        # 保存详细运行结果
        print('\n正在保存详细运行结果...')
        save_model_results(model_type, test_accuracy, checkpoint, detailed_accuracy=test_accuracy)
        
        # 基础可视化：预测结果
        print('\n正在生成基础可视化结果...')
        visualize_single_prediction(model, test_dataset, device, num_samples=10, model_type=model_type)
        
        # 生成混淆矩阵
        print('\n正在生成混淆矩阵...')
        visualize_confusion_matrix(model, test_loader, device, model_type=model_type)
        
        # 模型专门的可视化（体现模型特点）
        print('\n正在生成模型专门的可视化（体现模型特点）...')
        if model_type == 'fnn':
            print('  - FNN: 权重分布、特征重要性、像素重要性')
            visualize_fnn_features(model, test_dataset, device, num_samples=5)
        elif model_type == 'cnn':
            print('  - CNN: 卷积核、特征图、层统计')
            visualize_cnn_features(model, test_dataset, device, num_samples=5)
        elif model_type == 'rnn':
            print('  - RNN: 隐藏状态、时间步贡献、序列处理')
            visualize_rnn_features(model, test_dataset, device, num_samples=5)
    else:
        # 对比多个模型
        compare_models(model_paths, device)
        
        # 为每个模型生成可视化
        for model_path in model_paths:
            print('\n' + '='*50)
            print('处理模型: {}'.format(model_path))
            model, model_type, checkpoint = load_model(model_path, device)
            test_accuracy = evaluate_model(model, test_loader, device)
            
            # 保存详细运行结果
            save_model_results(model_type, test_accuracy, checkpoint, detailed_accuracy=test_accuracy)
            
            # 基础可视化
            visualize_single_prediction(model, test_dataset, device, num_samples=5, model_type=model_type)
            visualize_confusion_matrix(model, test_loader, device, model_type=model_type)
            
            # 模型专门的可视化
            if model_type == 'fnn':
                visualize_fnn_features(model, test_dataset, device, num_samples=3)
            elif model_type == 'cnn':
                visualize_cnn_features(model, test_dataset, device, num_samples=3)
            elif model_type == 'rnn':
                visualize_rnn_features(model, test_dataset, device, num_samples=3)

if __name__ == '__main__':
    main()
