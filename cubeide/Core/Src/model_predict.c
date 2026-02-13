
#include "model_scaler.h"
#include "model_pca.h"
#include "model_weights.h"
#include "model_labels.h"
#include <math.h>
#include <stdio.h>
#include <stdint.h>

// 外部声明蓝牙打印函数
extern void bluetooth_printf(const char *format, ...);

// 外部声明SVM预测函数
extern int predict(float *x);

#ifndef DEBUG
#define DEBUG 1
#endif

#define INPUT_SIZE 12
#define PCA_SIZE 6
#define NUM_CLASSES 3

#define DEBUG_BUFFER_SIZE 512

const char* posture_labels[] = { "left", "normal", "right" };

static char debug_buffer[DEBUG_BUFFER_SIZE];  // 统一输出避免串口阻塞

int predict_posture_svm(float sensor_values[INPUT_SIZE]) {
    char debug_buffer[512];
    int len = 0;

    // 检查所有传感器是否都为0
    uint8_t all_zero = 1;
    for(int i = 0; i < INPUT_SIZE; i++) {
        if(sensor_values[i] != 0.0f) {
            all_zero = 0;
            break;
        }
    }
    if(all_zero) {
        if (DEBUG)
            bluetooth_printf("All sensors zero -> returning normal\n");
        return LABEL_NORMAL;
    }

    float x_scaled[INPUT_SIZE];
    float x_pca[PCA_SIZE];

    // --- 1. 标准化 ---
    len += sprintf(debug_buffer + len, "===== DEBUG START =====\nScaled: ");
    for(int i = 0; i < INPUT_SIZE; i++) {
        x_scaled[i] = (sensor_values[i] - scaler_mean[i]) / scaler_scale[i];
        len += sprintf(debug_buffer + len, "%.3f ", x_scaled[i]);
    }
    len += sprintf(debug_buffer + len, "\n");

    // --- 2. PCA 投影 ---
    len += sprintf(debug_buffer + len, "PCA: ");
    for(int i = 0; i < PCA_SIZE; i++) {
        x_pca[i] = 0.0f;
        for(int j = 0; j < INPUT_SIZE; j++) {
            x_pca[i] += x_scaled[j] * pca_matrix[i][j];
        }
        len += sprintf(debug_buffer + len, "%.3f ", x_pca[i]);
    }
    len += sprintf(debug_buffer + len, "\n");

    // --- 3. 调用 micromlgen SVM ---
    int class_idx = predict(x_pca);

    // --- 4. 输出 debug ---
    len += sprintf(debug_buffer + len, "Predicted class index: %d (%s)\n", class_idx, posture_labels[class_idx]);
    len += sprintf(debug_buffer + len, "===== DEBUG END =====\n");

    if (DEBUG)
        bluetooth_printf("%s", debug_buffer);

    return class_idx;
}

// 输入：sensor_values[12]
// 输出：类别索引 0:left 1:normal 2:right
int predict_posture_stm32(const float sensor_data[12]) {
    // 检查所有传感器是否都为0
    uint8_t all_zero = 1;
    for (int i = 0; i < 12; i++) {
        if(sensor_data[i] != 0.0f) {
            all_zero = 0;
            break;
        }
    }
    if(all_zero) {
        if (DEBUG)
            bluetooth_printf("All sensors zero -> returning normal\n");
        return LABEL_NORMAL;
    }

    float x_scaled[12];
    float x_pca[6];
    float decision[3];

    // --- 1. Scaler: 标准化 ---
    for (int i = 0; i < 12; i++) {
        x_scaled[i] = (sensor_data[i] - scaler_mean[i]) / scaler_scale[i];
    }

    // --- 2. PCA 投影 ---
    // 注意：micromlgen 导出的 pca_components 已经融合均值，不要再减 pca_mean
    for (int i = 0; i < 6; i++) {
        x_pca[i] = 0.0f;
        for (int j = 0; j < 12; j++) {
            x_pca[i] += pca_matrix[i][j] * x_scaled[j];
        }
    }

    // --- 3. 线性 SVM 得分 ---
    for (int k = 0; k < 3; k++) {
        decision[k] = svm_bias[k];
        for (int i = 0; i < 6; i++) {
            decision[k] += svm_weights[k][i] * x_pca[i];
        }
    }

    // --- 4. 找最大得分 ---
    int max_idx = 0;
    float max_val = decision[0];
    for (int k = 1; k < 3; k++) {
        if (decision[k] > max_val) {
            max_val = decision[k];
            max_idx = k;
        }
    }

    sprintf(debug_buffer , "\r\n>>> FINAL PREDICTION = %d <<<\r\n", max_idx);
    if (DEBUG)
        bluetooth_printf("%s", debug_buffer);

    return max_idx; // 0:left, 1:normal, 2:right
}


