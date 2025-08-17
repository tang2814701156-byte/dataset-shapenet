# ReCon MindSpore版本

这是ReCon项目的MindSpore实现版本，将原有的PyTorch代码完全迁移到MindSpore框架。

## 项目概述

ReCon是一个多模态3D点云理解系统，支持：
- 3D点云重建
- 跨模态对比学习（点云-图像-文本）
- 单模态对比学习
- 掩码自编码器预训练

## 主要特性

- **多模态输入**：支持3D点云、图像和文本输入
- **Transformer架构**：基于MAE（Masked Autoencoder）的编码器-解码器结构
- **对比学习**：跨模态和单模态对比学习
- **MindSpore框架**：完全基于MindSpore实现，支持GPU/CPU训练

## 安装依赖

```bash
pip install -r requirements_mindspore.txt
```

## 数据准备

1. 下载ShapeNet55数据集
2. 将数据放置在以下目录结构：
```
data/
├── ShapeNet55-34/
│   ├── ShapeNet-55/
│   │   ├── train.txt
│   │   └── test.txt
│   ├── shapenet_pc/
│   │   └── *.npy (点云文件)
│   ├── shapenet_img/
│   │   └── *.png (图像文件)
│   └── shapenet55.json (文本描述文件)
```

## 使用方法

### 训练模型

```bash
python main_mindspore.py
```

### 自定义训练

```python
from main_mindspore import Config, ReConTrainer

# 创建配置
config = Config()

# 创建训练器
trainer = ReConTrainer(config, batch_size=16, learning_rate=0.0005)

# 训练模型
trainer.train(epochs=10, save_path="./checkpoints")

# 评估模型
trainer.evaluate()
```

### 加载预训练模型

```python
# 加载检查点
trainer.load_checkpoint("./checkpoints/recon_epoch_5.ckpt")

# 使用模型进行推理
trainer.model.set_train(False)
# ... 推理代码
```

## 模型架构

### 主要组件

1. **Group模块**：点云分组，使用最远点采样
2. **Encoder模块**：点云特征编码
3. **MaskTransformer**：掩码Transformer编码器
4. **TransformerDecoder**：Transformer解码器
5. **对比学习模块**：跨模态和单模态对比学习

### 训练流程

1. **点云分组**：将输入点云分组为局部区域
2. **掩码处理**：随机掩码部分点云区域
3. **编码**：使用Transformer编码器处理可见区域
4. **解码**：重建被掩码的区域
5. **对比学习**：计算跨模态和单模态对比损失
6. **总损失**：结合重建损失和对比损失

## 配置参数

主要配置参数包括：

- `group_size`: 每组点云大小 (默认: 32)
- `num_group`: 组数量 (默认: 64)
- `trans_dim`: Transformer维度 (默认: 384)
- `depth`: Transformer深度 (默认: 12)
- `mask_ratio`: 掩码比例 (默认: 0.6)
- `learning_rate`: 学习率 (默认: 0.0005)

## 性能优化

1. **数据并行**：支持多GPU训练
2. **混合精度**：支持FP16训练加速
3. **内存优化**：优化的数据加载和批处理

## 与PyTorch版本的差异

1. **框架差异**：
   - 使用MindSpore的Cell类替代PyTorch的Module
   - 使用MindSpore的数据集API
   - 使用MindSpore的优化器和损失函数

2. **API差异**：
   - `nn.Module` → `nn.Cell`
   - `forward()` → `construct()`
   - `torch.Tensor` → `mindspore.Tensor`
   - `torch.utils.data.Dataset` → `mindspore.dataset.Dataset`

3. **功能保持**：
   - 保持原有的模型架构
   - 保持原有的训练流程
   - 保持原有的损失函数设计

## 故障排除

### 常见问题

1. **内存不足**：减少batch_size或使用梯度累积
2. **数据加载慢**：增加num_workers或使用SSD存储
3. **训练不稳定**：调整学习率或使用学习率调度器

### 调试技巧

1. 使用小数据集进行快速验证
2. 检查数据格式和路径
3. 监控损失变化趋势

## 贡献指南

欢迎提交Issue和Pull Request来改进这个项目。

## 许可证

本项目遵循原项目的许可证。
