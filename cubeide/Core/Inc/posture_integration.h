/*
 * 12传感器坐姿预测集成头文件
 */

#ifndef __POSTURE_INTEGRATION_H
#define __POSTURE_INTEGRATION_H

#include "main.h"

/**
 * @brief 初始化坐姿预测系统
 */
void posture_prediction_init(void);

/**
 * @brief 坐姿预测主处理函数
 * 在主循环中调用此函数
 */
void posture_prediction_process(void);

#endif // __POSTURE_INTEGRATION_H