# CrossLegCheck 项目结构文档

## 📁 项目结构

```
crosslegcheck/
├── 📚 文档
│   ├── README.md                     # 项目主文档
│   ├── README_12_sensors.md          # 12传感器系统文档
│   ├── PROJECT_STRUCTURE.md          # 本文档
│   ├── QUICK_START.md                # 快速开始指南
│   └── history.md                    # 项目历史记录
│
├── 🎯 核心脚本 (scripts/)
│   ├── 🔥 12传感器SVM系统
│   │   ├── realtime_prediction.py         # 12传感器实时检测器
│   │   ├── svm_train_12_sensors.py       # SVM模型训练
│   │   ├── test_12_sensor_model.py       # SVM模型测试
│   │   ├── export_model_to_stm32.py      # 模型导出STM32
│   │   └── data_augmentation.py          # 数据增强
│   │
│   ├── 📡 数据采集工具
│   │   ├── simple_12_sensor_collector.py # 12传感器数据采集
│   │   └── pressuresensor.ino            # Arduino固件
│   │
│   └── 🔧 数据处理
│       ├── process_12_sensor_data.py     # 数据预处理
│       └── export_pkl.py                 # 模型导出工具
│
├── 📊 数据集 (data/)
│   ├── 12_sensor_dataset.csv             # 12传感器训练数据
│   ├── 12_sensor_test.csv               # 12传感器测试数据
│   └── (其他历史数据文件)
│
├── 🧠 模型文件 (models_12_sensors/)
│   ├── svm_model.pkl                     # SVM模型 (95%+准确率)
│   ├── scaler.pkl                        # 数据标准化器
│   ├── pca.pkl                           # PCA降维器
│   ├── label_encoder.pkl                 # 标签编码器
│   └── *_augmented.pkl                  # 数据增强版本模型
│
├── ⚡ 嵌入式代码 (cubeide/)
│   ├── Core/Src/
│   │   ├── main.c                        # 主程序
│   │   ├── posture_model.c               # AI模型参数
│   │   ├── posture_prediction.c          # 预测逻辑
│   │   ├── lcd.c                         # LCD显示
│   │   └── usb_dbg_uart.c               # UART通信
│   │
│   └── Core/Inc/
│       ├── posture_model.h               # 模型头文件
│       ├── posture_integration.h         # 集成接口
│       └── lcd.h                         # LCD头文件
│
└── 📄 STM32文档
    ├── STM32_MINIMAL_INTEGRATION.md      # 最小集成方案
    ├── STM32_POSTURE_INTEGRATION_GUIDE.md # 集成指南
    ├── STM32_TOOLS_EXPLANATION.md        # 工具说明
    └── STM32CubeIDE_COMPILE_GUIDE.md    # 编译指南
```

## 🎯 关键文件说明

### **12传感器SVM系统** (推荐使用)

| 文件 | 功能 | 状态 |
|------|------|------|
| `realtime_prediction.py` | 实时坐姿检测 | ✅ 完全可用 |
| `svm_train_12_sensors.py` | SVM模型训练 | ✅ 完全可用 |
| `test_12_sensor_model.py` | 模型性能测试 | ✅ 完全可用 |
| `export_model_to_stm32.py` | STM32模型导出 | ✅ 完全可用 |
| `12_sensor_dataset.csv` | 训练数据 | ✅ 完整数据集 |
| `models_12_sensors/` | 训练好的SVM模型 | ✅ 95%+准确率 |
| `cubeide/` | STM32嵌入式代码 | ✅ 完全可用 |

## 🚀 快速开始

### 1. 模型训练和测试
```bash
# 训练SVM模型
python scripts/svm_train_12_sensors.py

# 测试模型性能
python scripts/test_12_sensor_model.py

# 导出模型到STM32
python scripts/export_model_to_stm32.py
```

### 2. 实时检测
```bash
# 演示模式
python scripts/realtime_prediction.py --demo --full

# 硬件模式
python scripts/realtime_prediction.py --port /dev/cu.usbserial-14230 --full
```

### 3. STM32集成
- 使用STM32CubeIDE编译 `cubeide/` 项目
- 参考 `STM32_MINIMAL_INTEGRATION.md` 进行集成

## 🧠 技术架构

### SVM模型流程
```
12传感器数据 → StandardScaler → PCA降维 → SVM分类 → 坐姿预测
```

### 数据流
```
Arduino → USB(CDC) → STM32 → UART(蓝牙) → PC/手机
                ↓
              LCD显示
                ↓
            AI坐姿预测
```

## 📈 性能指标

| 指标 | 数值 |
|------|------|
| 检测准确率 | 95%+ |
| 传感器数量 | 12个 |
| 预测时间 | <1ms (STM32) |
| 内存占用 | <3KB |
| 模型大小 | <1KB |

## 🎯 项目特点

- ✅ **高准确率**: SVM模型达到95%+准确率
- ✅ **低成本**: 仅需12个传感器
- ✅ **实时性**: <1ms预测时间
- ✅ **嵌入式**: 完整的STM32部署方案
- ✅ **端到端**: 从传感器到预测的完整流程

---

**推荐**: 新用户直接使用12传感器SVM系统，获得最佳的性能和体验！ 🚀