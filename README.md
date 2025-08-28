# 销售订单延期预测项目

此项目旨在通过机器学习方法预测销售订单的延期情况，帮助业务部门提前识别可能延期的订单并采取相应措施。

## 项目结构

```
project/
│
├── data/               # 数据文件夹
│   ├── raw/           # 原始数据
│   └── processed/     # 处理后的数据
│
├── notebooks/         # Jupyter notebooks
│   └── eda/          # 探索性数据分析
│
├── src/              # 源代码
│   ├── data/         # 数据处理脚本
│   ├── features/     # 特征工程脚本
│   ├── models/       # 模型训练和预测脚本
│   └── utils/        # 工具函数
│
├── models/           # 保存训练好的模型
│
├── reports/          # 分析报告
│   └── figures/      # 图表
│
└── tests/            # 单元测试
```

## 环境设置

项目使用Python 3.8+，主要依赖包括：
- pandas
- numpy
- scikit-learn
- plotly
- seaborn

## 使用说明

1. 数据探索与分析在 notebooks/eda 目录下
2. 特征工程相关代码在 src/features 目录下
3. 模型训练和预测代码在 src/models 目录下
4. 生成的模型保存在 models 目录下
5. 可视化结果保存在 reports/figures 目录下

## 数据预处理

原始数据包含以下类别型特征：
- plant：工厂代码
- Document：文档编号
- PO：采购订单编号
- Material：物料代码

这些特征在进行机器学习建模时需要进行适当的编码处理。
