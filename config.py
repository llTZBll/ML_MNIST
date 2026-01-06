# -*- coding: utf-8 -*-
"""配置文件 - 共享的超参数和配置"""

# 超参数
NUM_EPOCHS = 10
BATCH_SIZE = 1024
LEARNING_RATE = 0.01
MOMENTUM = 0.5

# 设备配置
DEVICE = 'cuda'

# 数据路径
DATA_DIR = 'data'

# 模型保存路径
MODELS_DIR = 'models'

# 结果保存路径（按模型分类）
RESULTS_DIR = 'results'
RESULTS_FNN_DIR = 'results/fnn'
RESULTS_CNN_DIR = 'results/cnn'
RESULTS_RNN_DIR = 'results/rnn'
COMPARISONS_DIR = 'results/comparisons'

# MNIST数据标准化参数
MEAN = (0.1307,)
STD = (0.3081,)

