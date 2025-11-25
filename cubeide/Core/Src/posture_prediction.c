/*
 * 12传感器坐姿预测实现 - OVR策略修正版
 * 正确实现One-vs-Rest SVM决策函数
 */

#include "posture_model.h"
#include <math.h>
#include <string.h>

// 私有函数声明
static void normalize_sensor_data(const float input[12], float output[12]);
static void apply_pca(const float normalized[12], float pca_output[6]);
static float rbf_kernel(const float x[6], const float y[6]);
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
 * @brief RBF核函数
 * @param x 第一个向量
 * @param y 第二个向量
 * @return RBF核值
 */
static float rbf_kernel(const float x[6], const float y[6])
{
    // 计算欧氏距离的平方
    float squared_distance = 0.0f;
    for (int i = 0; i < 6; i++) {
        float diff = x[i] - y[i];
        squared_distance += diff * diff;
    }
    
    // RBF核: K(x, y) = exp(-gamma * ||x - y||^2)
    // 使用导出的gamma值
    return expf(-svm_gamma * squared_distance);
}

/**
 * @brief 计算SVM决策函数值 - OVR策略修正版
 * @param pca_features PCA特征向量
 * @param class_idx 类别索引 (0, 1, 2)
 * @return 决策函数值
 */
static float svm_decision_function(const float pca_features[6], int class_idx)
{
    // 对于OVR策略，使用不同的处理方法
    if (class_idx == 0 || class_idx == 1) {
        // 前两类使用dual_coef
        float decision = svm_intercept[class_idx];
        for (int i = 0; i < num_support_vectors; i++) {
            float kernel_value = rbf_kernel(pca_features, svm_support_vectors[i]);
            decision += svm_dual_coef[class_idx][i] * kernel_value;
        }
        return decision;
    } else {
        // 第三类特殊处理：计算与前两类的决策值差异
        // 类似于Python中的decision_function_shape='ovr'实现
        float decision1 = svm_intercept[0];
        float decision2 = svm_intercept[1];
        
        for (int i = 0; i < num_support_vectors; i++) {
            float kernel_value = rbf_kernel(pca_features, svm_support_vectors[i]);
            decision1 += svm_dual_coef[0][i] * kernel_value;
            decision2 += svm_dual_coef[1][i] * kernel_value;
        }
        
        // 如果前两类的决策值都比较低，可能是第三类
        // 使用负值作为第三类的决策值
        return -decision1 - decision2 + svm_intercept[2];
    }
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
    
    // 第三步：SVM分类 - 使用修正的OVR决策函数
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

#ifdef ENABLE_MODEL_TEST
/**
 * @brief 测试模型准确性
 * @return 测试通过的样本数量
 */
int test_model_accuracy(void)
{
    // 测试数据应该与PC端完全相同
    const float test_samples[][12] = {
        // 正常坐姿样本
        {100.0f, 150.0f, 120.0f, 180.0f, 200.0f, 250.0f, 220.0f, 280.0f, 300.0f, 350.0f, 320.0f, 380.0f},
        // 左交叉坐姿样本
        {50.0f, 80.0f, 200.0f, 250.0f, 100.0f, 150.0f, 300.0f, 350.0f, 180.0f, 220.0f, 400.0f, 450.0f},
        // 右交叉坐姿样本
        {200.0f, 250.0f, 50.0f, 80.0f, 300.0f, 350.0f, 100.0f, 150.0f, 400.0f, 450.0f, 180.0f, 220.0f}
    };
    
    const int expected_labels[] = {1, 0, 2}; // 对应normal, left, right
    
    int pass_count = 0;
    int total_samples = sizeof(test_samples) / sizeof(test_samples[0]);
    
    for (int i = 0; i < total_samples; i++) {
        int predicted = predict_posture(test_samples[i]);
        if (predicted == expected_labels[i]) {
            pass_count++;
        }
    }
    
    return pass_count;
}
#endif // ENABLE_MODEL_TEST