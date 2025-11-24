/*
 * 12传感器坐姿预测实现
 * 基于导出的模型参数
 */

#include "posture_model.h"
#include <math.h>
#include <string.h>

// 私有函数声明
static void normalize_sensor_data(const float input[12], float output[12]);
static void apply_pca(const float normalized[12], float pca_output[6]);
static float svm_decision_function(const float pca_features[6], int class_idx);
static int find_max_class(const float decision_values[3]);

/**
 * @brief 标准化传感器数据
 * @param input 原始传感器数据
 * @param output 标准化后的数据
 */
static void normalize_sensor_data(const float input[12], float output[12])
{
    for (int i = 0; i < 12; i++) {
        output[i] = (input[i] - scaler_mean[i]) / scaler_scale[i];
    }
}

/**
 * @brief 应用PCA变换
 * @param normalized 标准化后的数据
 * @param pca_output PCA变换后的特征
 */
static void apply_pca(const float normalized[12], float pca_output[6])
{
    // PCA: X_centered = X - mean
    float centered[12];
    for (int i = 0; i < 12; i++) {
        centered[i] = normalized[i] - pca_mean[i];
    }
    
    // PCA: X_pca = X_centered * components^T
    for (int i = 0; i < 6; i++) {
        pca_output[i] = 0.0f;
        for (int j = 0; j < 12; j++) {
            pca_output[i] += centered[j] * pca_components[i][j];
        }
    }
}

/**
 * @brief 计算SVM决策函数值
 * @param pca_features PCA特征向量
 * @param class_idx 类别索引 (0, 1, 2)
 * @return 决策函数值
 */
static float svm_decision_function(const float pca_features[6], int class_idx)
{
    float decision = svm_intercept[class_idx];
    
    // 计算 sum(dual_coef[i] * K(support_vector[i], x))
    for (int i = 0; i < num_support_vectors; i++) {
        // RBF核: K(x, y) = exp(-gamma * ||x - y||^2)
        // 这里使用线性核简化计算: K(x, y) = x · y
        float kernel_value = 0.0f;
        for (int j = 0; j < 6; j++) {
            kernel_value += pca_features[j] * svm_support_vectors[i][j];
        }
        decision += svm_dual_coef[class_idx][i] * kernel_value;
    }
    
    return decision;
}

/**
 * @brief 找到最大决策值对应的类别
 * @param decision_values 3个类别的决策值
 * @return 最佳类别索引
 */
static int find_max_class(const float decision_values[3])
{
    int best_class = 0;
    float best_value = decision_values[0];
    
    for (int i = 1; i < 3; i++) {
        if (decision_values[i] > best_value) {
            best_value = decision_values[i];
            best_class = i;
        }
    }
    
    return best_class;
}

/**
 * @brief 预测坐姿
 * @param sensor_data 12个传感器数据数组
 * @return 预测的坐姿标签索引
 */
int predict_posture(const float sensor_data[12])
{
    // 第一步：数据标准化
    float normalized[12];
    normalize_sensor_data(sensor_data, normalized);
    
    // 第二步：PCA降维
    float pca_features[6];
    apply_pca(normalized, pca_features);
    
    // 第三步：SVM分类
    float decision_values[3];
    for (int i = 0; i < 3; i++) {
        decision_values[i] = svm_decision_function(pca_features, i);
    }
    
    // 第四步：选择最佳类别
    return find_max_class(decision_values);
}

/**
 * @brief 获取坐姿标签字符串
 * @param label_index 标签索引
 * @return 坐姿标签字符串
 */
const char* get_posture_label(int label_index)
{
    if (label_index >= 0 && label_index < num_posture_classes) {
        return posture_labels[label_index];
    }
    return "unknown";
}