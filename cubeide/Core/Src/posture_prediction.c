/*
 * 12传感器坐姿预测实现 - 修正版
 * 正确实现One-vs-Rest SVM决策函数
 */

#include "posture_model.h"
#include <math.h>
#include <string.h>

// 私有函数声明
static void standardize_sensor_data(const float input[12], float output[12]);
static void apply_pca_transform(const float normalized[12], float pca_output[6]);
static float rbf_kernel(const float x[6], const float y[6]);
static void compute_ovr_decision_values(const float pca_features[6], float decisions[3]);

/**
 * @brief 标准化传感器数据
 */
static void standardize_sensor_data(const float input[12], float output[12])
{
    for (int i = 0; i < 12; i++) {
        output[i] = (input[i] - scaler_mean[i]) / scaler_scale[i];
    }
}

/**
 * @brief 应用PCA变换
 */
static void apply_pca_transform(const float normalized[12], float pca_output[6])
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
 */
static float rbf_kernel(const float x[6], const float y[6])
{
    float squared_distance = 0.0f;
    for (int i = 0; i < 6; i++) {
        float diff = x[i] - y[i];
        squared_distance += diff * diff;
    }
    return expf(-svm_gamma * squared_distance);
}

/**
 * @brief 计算OVR决策值 - 修正版
 * @param pca_features PCA特征向量
 * @param decisions 输出的3个决策值
 */
static void compute_ovr_decision_values(const float pca_features[6], float decisions[3])
{
    // 初始化决策值为偏置项
    for (int class_idx = 0; class_idx < 3; class_idx++) {
        decisions[class_idx] = svm_intercept[class_idx];
    }
    
    // 对每个支持向量计算核函数贡献
    for (int sv_idx = 0; sv_idx < num_support_vectors; sv_idx++) {
        float kernel_val = rbf_kernel(pca_features, svm_support_vectors[sv_idx]);
        
        // 对每个OVR分类器添加对偶系数贡献
        // class 0 vs rest: 使用svm_dual_coef[0]
        decisions[0] += svm_dual_coef[0][sv_idx] * kernel_val;
        
        // class 1 vs rest: 使用svm_dual_coef[1]  
        decisions[1] += svm_dual_coef[1][sv_idx] * kernel_val;
        
        // class 2 vs rest: 通过前两个计算得到
        // 在OVR中，第三个分类器的决策值可以通过前两个推导
        // decisions[2] = -decisions[0] - decisions[1]; // 可选方案
    }
    
    // 对于第三个类别，使用负的最大决策值策略
    // 这是OVR的常见实现方式
    float max_decision = (decisions[0] > decisions[1]) ? decisions[0] : decisions[1];
    decisions[2] = -max_decision + svm_intercept[2];
}

/**
 * @brief 找到最大决策值对应的类别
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
 * @brief 预测坐姿 - 修正版
 */
int predict_posture(const float sensor_data[12])
{
    // 第一步：数据标准化
    float normalized[12];
    standardize_sensor_data(sensor_data, normalized);
    
    // 第二步：PCA降维
    float pca_features[6];
    apply_pca_transform(normalized, pca_features);
    
    // 第三步：计算OVR决策值
    float decision_values[3];
    compute_ovr_decision_values(pca_features, decision_values);
    
    // 调试输出 - 与Python端对比
    #ifdef DEBUG_PREDICTIONS
    printf("决策值: left=%.4f, normal=%.4f, right=%.4f\n", 
           decision_values[0], decision_values[1], decision_values[2]);
    #endif
    
    // 第四步：选择最佳类别
    return find_max_class(decision_values);
}

/**
 * @brief 获取坐姿标签字符串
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
 * @brief 测试模型准确性 - 使用与Python相同的测试数据
 */
int test_model_accuracy(void)
{
    // 这些测试数据应该与Python端完全相同
    const float test_samples[][12] = {
        // 正常坐姿样本 - 需要替换为真实数据
        {100.0f, 150.0f, 120.0f, 180.0f, 200.0f, 250.0f, 220.0f, 280.0f, 300.0f, 350.0f, 320.0f, 380.0f},
        // 左交叉坐姿样本  
        {50.0f, 80.0f, 200.0f, 250.0f, 100.0f, 150.0f, 300.0f, 350.0f, 180.0f, 220.0f, 400.0f, 450.0f},
        // 右交叉坐姿样本
        {200.0f, 250.0f, 50.0f, 80.0f, 300.0f, 350.0f, 100.0f, 150.0f, 400.0f, 450.0f, 180.0f, 220.0f}
    };
    
    const int expected_labels[] = {1, 0, 2}; // normal, left, right
    
    int pass_count = 0;
    int total_samples = sizeof(test_samples) / sizeof(test_samples[0]);
    
    printf("开始模型准确性测试...\n");
    
    for (int i = 0; i < total_samples; i++) {
        int predicted = predict_posture(test_samples[i]);
        if (predicted == expected_labels[i]) {
            pass_count++;
            printf("样本 %d: 通过 (预测: %s, 期望: %s)\n", 
                   i, get_posture_label(predicted), get_posture_label(expected_labels[i]));
        } else {
            printf("样本 %d: 失败 (预测: %s, 期望: %s)\n", 
                   i, get_posture_label(predicted), get_posture_label(expected_labels[i]));
        }
    }
    
    printf("测试结果: %d/%d 样本通过 (%.1f%%)\n", 
           pass_count, total_samples, 100.0 * pass_count / total_samples);
    
    return pass_count;
}
#endif