# STM32H750坐姿预测模型集成指南

## 概述

本指南说明如何将12传感器坐姿预测模型移植到STM32H750微控制器上。

## 已生成的文件

### 模型参数文件
- `cubeide/Core/Src/posture_model.c` - 模型参数实现
- `cubeide/Core/Inc/posture_model.h` - 模型参数头文件

### 预测功能文件
- `cubeide/Core/Src/posture_prediction.c` - 坐姿预测算法实现
- `cubeide/Core/Inc/posture_model.h` - 预测函数声明（已包含）

### 集成示例文件
- `cubeide/Core/Src/posture_integration_example.c` - 完整集成示例
- `cubeide/Core/Inc/posture_integration.h` - 集成接口头文件

## 模型信息

- **传感器数量**: 12个
- **PCA主成分数**: 6个
- **SVM支持向量数**: 447个
- **坐姿类别数**: 3种 (left, normal, right)
- **数据预处理**: StandardScaler标准化
- **降维方法**: PCA主成分分析
- **分类算法**: SVM支持向量机

## 集成步骤

### 1. 添加文件到项目

将以下文件添加到STM32CubeIDE项目中：

```
Core/Src/
├── posture_model.c          # 模型参数
├── posture_prediction.c     # 预测算法
└── posture_integration_example.c  # 集成示例（可选）

Core/Inc/
├── posture_model.h          # 模型参数声明
└── posture_integration.h    # 集成接口（可选）
```

### 2. 修改main.c

在`main.c`中添加以下代码：

```c
/* USER CODE BEGIN Includes */
#include "posture_model.h"
#include "posture_prediction.h"
/* USER CODE END Includes */

/* USER CODE BEGIN 2 */
printf("🪑 Posture Model: %d sensors, %d classes\n", num_sensors, num_posture_classes);
/* USER CODE END 2 */

/* USER CODE BEGIN WHILE */
while (1) {
    // 现有的USB处理代码...
    MX_USB_HOST_Process();
    
    // 现有的CDC数据处理代码...
    
    // 添加坐姿预测处理（在有新传感器数据时）
    if (last_values_ready == 2) {
        // 转换传感器数据格式
        float sensor_data[12];
        for (int i = 0; i < 12; i++) {
            sensor_data[i] = (float)parsed_sensor_values[i];
        }
        
        // 预测坐姿
        int prediction = predict_posture(sensor_data);
        const char* posture_name = get_posture_label(prediction);
        
        // 输出结果到UART（蓝牙）
        printf("Posture: %s\n", posture_name);
        
        last_values_ready = 0; // 清除标志
    }
    
    // 其他现有代码...
}
/* USER CODE END WHILE */
```

### 3. 数据接口

#### 传感器数据格式
- Arduino输出格式: `x,x,x,x.....x;` (12个逗号分隔的数值，以分号结尾)
- STM32接收格式: 相同格式，通过USB CDC接收
- 数据类型: 整数 (0-8000，根据传感器校准)
- 更新频率: 50Hz (每20ms输出一次)
- 示例: `120,150,200,180,120,90,110,130,140,160,170,190;`

#### 数据解析示例
```c
// 在USB CDC接收回调中
void CDC_ReceiveCallback(uint8_t* Buf, uint32_t Len) {
    // 将数据写入环形缓冲区
    for (uint32_t i = 0; i < Len; i++) {
        cdc_stream_buf[cdc_stream_head] = Buf[i];
        cdc_stream_head = (cdc_stream_head + 1) % CDC_STREAM_BUF_SIZE;
    }
    cdc_data_available = 1;
}
```

### 4. 内存使用

#### ROM占用
- 模型参数: ~15KB (447个支持向量 × 6维 × 4字节 + 其他参数)
- 代码: ~5KB
- **总计**: ~20KB ROM

#### RAM占用
- 临时缓冲区: ~2KB
- 堆栈使用: ~1KB
- **总计**: ~3KB RAM

### 5. 性能特性

#### 预测时间
- 数据标准化: ~50μs
- PCA变换: ~100μs  
- SVM分类: ~500μs (447个支持向量)
- **总预测时间**: ~650μs

#### 更新频率
- 支持: 最高1000Hz预测
- 推荐: 10-20Hz (与传感器数据同步)

## API接口

### 核心函数

```c
// 预测坐姿
int predict_posture(const float sensor_data[12]);

// 获取坐姿标签
const char* get_posture_label(int label_index);

// 初始化系统
void posture_prediction_init(void);

// 主处理函数
void posture_prediction_process(void);
```

### 数据结构

```c
// 模型参数（自动生成）
extern const float scaler_mean[12];
extern const float scaler_scale[12];
extern const float pca_components[6][12];
extern const float svm_support_vectors[447][6];
extern const float svm_dual_coef[3][447];
extern const float svm_intercept[3];
```

## 显示输出

### LCD显示
集成示例支持在LCD上显示：
- 当前坐姿 (left/normal/right)
- 活跃传感器数量
- 总压力和最大压力
- 左右压力对比

### USB输出
通过USB CDC发送JSON格式数据：
```json
{"posture":"normal","sensors":[100,150,200,180,120,90,110,130,140,160,170,190]}
```

## 调试建议

### 1. 验证模型参数
```c
printf("Model loaded: %d sensors, %d components, %d support vectors\n", 
       num_sensors, num_pca_components, num_support_vectors);
```

### 2. 测试预测功能
```c
// 使用测试数据验证
float test_data[12] = {100,150,200,180,120,90,110,130,140,160,170,190};
int predicted = predict_posture(test_data);
printf("Predicted posture: %s\n", get_posture_label(predicted));
```

### 3. 监控性能
```c
uint32_t start_time = HAL_GetTick();
int prediction = predict_posture(sensor_data);
uint32_t prediction_time = HAL_GetTick() - start_time;
printf("Prediction took: %lu ms\n", prediction_time);
```

## 优化建议

### 1. 减少支持向量
如果预测时间过长，可以考虑：
- 重新训练模型，减少支持向量数量
- 使用模型剪枝技术

### 2. 优化数据类型
- 使用`float32_t`替代`float`确保精度一致
- 考虑使用定点数运算减少计算时间

### 3. 并行处理
- 使用DMA进行数据传输
- 在后台处理预测计算

## 故障排除

### 常见问题

1. **编译错误**
   - 检查所有头文件包含路径
   - 确认浮点数库已链接

2. **预测结果异常**
   - 验证输入数据格式和范围
   - 检查模型参数是否正确加载

3. **性能问题**
   - 监控预测时间
   - 优化循环和数组访问

4. **内存不足**
   - 检查RAM和ROM使用情况
   - 考虑优化模型大小

### 调试工具

- 使用串口输出调试信息
- 监控任务执行时间
- 检查内存使用情况

## 更新模型

当需要更新模型时：

1. 重新训练Python模型
2. 运行`export_model_to_stm32.py`生成新参数
3. 替换`posture_model.c`文件
4. 重新编译项目

## 技术支持

如有问题，请检查：
1. 模型参数文件是否正确生成
2. 数据格式是否符合要求
3. 内存和性能是否满足需求