# MNIST 手写数字识别实验

基于PyTorch实现三种不同的神经网络模型进行MNIST手写数字识别。

## 实验要求

1. 基于PyTorch搭建前馈神经网络（FNN）实现手写体数字识别
2. 基于PyTorch搭建卷积神经网络（CNN）实现手写体数字识别
3. 基于PyTorch搭建循环神经网络（RNN）实现手写体数字识别

## 项目结构

```
ML_MNIST/
├── config.py              # 共享配置文件（超参数、路径等）
├── models/                # 模型定义目录
│   ├── __init__.py
│   ├── fnn.py            # 前馈神经网络模型定义
│   ├── cnn.py            # 卷积神经网络模型定义
│   └── rnn.py            # 循环神经网络模型定义
├── train_fnn.py          # 训练前馈神经网络
├── train_cnn.py          # 训练卷积神经网络
├── train_rnn.py          # 训练循环神经网络
├── visualize.py          # 可视化脚本（支持所有模型）
├── models/               # 保存的模型权重目录
│   ├── fnn_model.pth
│   ├── cnn_model.pth
│   └── rnn_model.pth
├── results/              # 实验结果目录（按模型分类）
│   ├── fnn/              # FNN模型结果
│   │   ├── visualization.png      # 预测结果图
│   │   ├── confusion_matrix.png   # 混淆矩阵图
│   │   ├── fnn_weights_analysis.png  # 权重分析
│   │   ├── fnn_pixel_importance.png  # 像素重要性
│   │   └── results.txt            # 详细运行结果
│   ├── cnn/              # CNN模型结果
│   │   ├── visualization.png
│   │   ├── confusion_matrix.png
│   │   ├── cnn_filters.png       # 卷积核可视化
│   │   ├── cnn_feature_maps.png  # 特征图
│   │   ├── cnn_layer_statistics.png  # 层统计
│   │   └── results.txt
│   ├── rnn/              # RNN模型结果
│   │   ├── visualization.png
│   │   ├── confusion_matrix.png
│   │   ├── rnn_hidden_states.png  # 隐藏状态
│   │   ├── rnn_timestep_contribution.png  # 时间步贡献
│   │   ├── rnn_final_states.png  # 最终状态
│   │   └── results.txt
│   └── comparisons/      # 模型对比结果
│       ├── model_comparison.png
│       └── comparison_results.txt
├── data/                 # MNIST数据集（自动下载）
└── README.md            # 本文件
```

## 模型说明

### 1. 前馈神经网络（FNN）
- **结构**: 输入层(784) → 隐藏层(128) → 输出层(10)
- **特点**: 全连接层，简单高效
- **优化器**: SGD with momentum

### 2. 卷积神经网络（CNN）
- **结构**: 
  - 卷积层1: Conv2d(1→32) → Conv2d(32→64) → MaxPool2d
  - 卷积层2: Conv2d(64→128) → Conv2d(128→128) → MaxPool2d
  - 全连接层: Linear(6272→512) → Dropout → Linear(512→10)
- **特点**: 利用空间特征，适合图像识别
- **优化器**: Adam

### 3. 循环神经网络（RNN）
- **结构**: LSTM(2层, hidden_size=128) → Linear(128→10)
- **特点**: 将图像看作序列，利用时序特征
- **优化器**: Adam

## 使用方法

### 1. 安装依赖

```bash
pip install torch torchvision numpy matplotlib tqdm
# 可选（用于混淆矩阵）
pip install scikit-learn seaborn
```

### 2. 训练模型

分别训练三种模型：

```bash
# 训练前馈神经网络
python train_fnn.py

# 训练卷积神经网络
python train_cnn.py

# 训练循环神经网络
python train_rnn.py
```

训练完成后，模型会自动保存到 `models/` 目录。

### 3. 可视化结果

#### 可视化单个模型

```bash
# 可视化FNN模型
python visualize.py models/fnn_model.pth

# 可视化CNN模型
python visualize.py models/cnn_model.pth

# 可视化RNN模型
python visualize.py models/rnn_model.pth
```

#### 对比所有模型

```bash
# 对比所有三个模型
python visualize.py models/fnn_model.pth models/cnn_model.pth models/rnn_model.pth
```

可视化脚本会：
- 显示模型在测试集上的准确率
- 生成基础可视化：预测结果图、混淆矩阵
- **针对每个模型特点的专门可视化**（体现对模型的深度理解）：
  - **FNN模型**：
    - `fnn_weights_analysis.png` - 权重分布和特征重要性分析
    - `fnn_pixel_importance.png` - 输入像素重要性（通过梯度分析）
  - **CNN模型**：
    - `cnn_filters.png` - 卷积核（滤波器）可视化
    - `cnn_feature_maps.png` - 各层特征图可视化
    - `cnn_layer_statistics.png` - 各层特征统计量
  - **RNN模型**：
    - `rnn_hidden_states.png` - 隐藏状态随时间变化
    - `rnn_timestep_contribution.png` - 不同时间步对预测的贡献
    - `rnn_final_states.png` - 最终hidden state和cell state

**结果保存位置**：
- 每个模型的结果保存在对应的模型目录中（`results/fnn/`, `results/cnn/`, `results/rnn/`）
- 每个模型目录包含：
  - `visualization.png` - 预测结果可视化图
  - `confusion_matrix.png` - 混淆矩阵图
  - `results.txt` - 详细运行结果（模型信息、训练参数、测试准确率等）
  - **模型专门的可视化文件**（见上方列表）
- 模型对比结果保存在 `results/comparisons/` 目录

所有结果按模型分类存储，便于管理和查看。专门的可视化帮助深入理解不同模型的工作原理和特点。

## 配置文件

所有超参数都在 `config.py` 中统一管理：

```python
NUM_EPOCHS = 10        # 训练轮数
BATCH_SIZE = 1024      # 批次大小
LEARNING_RATE = 0.01   # 学习率
MOMENTUM = 0.5         # 动量（SGD使用）
DEVICE = 'cuda'        # 设备（cuda/cpu）
```

## 实验结果

训练完成后，每个模型会保存以下信息：
- 模型权重
- 测试准确率
- 训练参数

可以通过 `visualize.py` 查看详细的性能指标和可视化结果。

## 注意事项

1. 确保有足够的GPU内存（如果使用CUDA）
2. 首次运行会自动下载MNIST数据集
3. 训练时间取决于硬件配置，CNN和RNN通常需要更长时间
4. 可视化需要matplotlib支持图形界面

## 文件说明

- `homework_0.py`: 原始训练文件（已重构为三个独立训练脚本）
- `models/`: 包含所有模型定义，便于扩展和维护
- `train_*.py`: 独立的训练脚本，每个对应一种模型
- `visualize.py`: 统一的可视化脚本，支持所有模型类型
