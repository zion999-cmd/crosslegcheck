# STM32H750最小集成方案

## 快速集成步骤

### 1. 添加必要文件
将以下文件复制到STM32项目：
- `cubeide/Core/Src/posture_model.c`
- `cubeide/Core/Inc/posture_model.h`
- `cubeide/Core/Src/posture_prediction.c`

### 2. 修改main.c

在main.c的包含部分添加：
```c
/* USER CODE BEGIN Includes */
#include "posture_model.h"
/* USER CODE END Includes */
```

在main()函数初始化部分添加：
```c
/* USER CODE BEGIN 2 */
printf("🪑 Posture Model: %d sensors, %d classes\n", num_sensors, num_posture_classes);
/* USER CODE END 2 */
```

在main.c包含部分添加：
```c
/* USER CODE BEGIN Includes */
#include "posture_model.h"
#include "posture_prediction.h"
/* USER CODE END Includes */
```

在main()函数初始化部分添加：
```c
/* USER CODE BEGIN 2 */
printf("🪑 Posture Model: %d sensors, %d classes\n", num_sensors, num_posture_classes);
/* USER CODE END 2 */
```

在主循环中添加预测处理：
```c
/* USER CODE BEGIN WHILE */
while (1) {
    // 现有代码...
    MX_USB_HOST_Process();
    
    // 现有的CDC处理代码...
    
    // 如果有新的传感器数据（格式：x,x,x,x.....x;）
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
        
        // 在LCD上显示（可选）
        char display_buf[32];
        snprintf(display_buf, sizeof(display_buf), "Posture: %s", posture_name);
        LCD_ShowString(10, 200, display_buf, 0x0000, 0xFFFF);
        
        last_values_ready = 0; // 清除标志
    }
}
/* USER CODE END WHILE */
```

### 3. 编译设置

在STM32CubeIDE中：
1. 右键项目 → Properties
2. C/C++ Build → Settings → Tool Settings
3. MCU GCC Linker → Libraries
4. 添加：`m` (数学库)
5. 在Library search paths添加：`${SysRoot}/usr/lib`

### 4. 验证集成

编译并下载程序后，通过串口应该能看到：
```
🪑 Posture Model: 12 sensors, 3 classes
Posture: normal
Posture: left
Posture: normal
```

## 内存和性能

- **ROM使用**: ~20KB
- **RAM使用**: ~3KB  
- **预测时间**: ~650μs
- **支持频率**: 最高1000Hz

这个最小集成方案保持了现有代码结构，只添加必要的预测功能。