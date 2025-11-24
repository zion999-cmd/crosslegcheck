/*
 * 12传感器坐姿预测头文件
 * 基于导出的模型参数
 */

#ifndef POSTURE_PREDICTION_H
#define POSTURE_PREDICTION_H

#include "posture_model.h"

/**
 * @brief 预测坐姿
 * @param sensor_data 12个传感器数据数组
 * @return 预测的坐姿标签索引 (0=Left, 1=Normal, 2=Right)
 */
int predict_posture(const float sensor_data[12]);

/**
 * @brief 获取坐姿标签字符串
 * @param label_index 标签索引
 * @return 坐姿标签字符串
 */
const char* get_posture_label(int label_index);

#endif /* POSTURE_PREDICTION_H */