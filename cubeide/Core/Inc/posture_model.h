/*
 * 12传感器坐姿预测模型头文件
 * 自动生成 - 请勿手动修改
 */

#ifndef __POSTURE_MODEL_H
#define __POSTURE_MODEL_H

#include <stdint.h>

// ==================== 外部变量声明 ====================

// 标准化参数
extern const float scaler_mean[12];
extern const float scaler_scale[12];

// PCA参数
extern const float pca_components[6][12];
extern const float pca_mean[12];

// SVM参数
extern const float svm_support_vectors[447][6];
extern const float svm_dual_coef[2][447];
extern const float svm_intercept[3];

// 标签编码
extern const char* posture_labels[];
extern const int num_posture_classes;

// 模型维度信息
extern const int num_sensors;
extern const int num_pca_components;
extern const int num_support_vectors;

// ==================== 函数声明 ====================

/**
 * @brief 预测坐姿
 * @param sensor_data 12个传感器数据数组
 * @return 预测的坐姿标签索引
 */
int predict_posture(const float sensor_data[12]);

/**
 * @brief 获取坐姿标签字符串
 * @param label_index 标签索引
 * @return 坐姿标签字符串
 */
const char* get_posture_label(int label_index);

#endif // __POSTURE_MODEL_H