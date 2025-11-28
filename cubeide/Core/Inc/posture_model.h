#ifndef POSTURE_MODEL_H
#define POSTURE_MODEL_H

#include <stdint.h>

#define INPUT_SIZE 12
#define PCA_SIZE 6
#define MODEL_CLASSES 3

typedef enum {
    LABEL_LEFT = 0,
    LABEL_NORMAL = 1,
    LABEL_RIGHT = 2,
} PostureLabel;

extern const float scaler_mean[INPUT_SIZE];
extern const float scaler_scale[INPUT_SIZE];
extern const float pca_matrix[PCA_SIZE][INPUT_SIZE];
extern const float svm_coef[MODEL_CLASSES][PCA_SIZE];
extern const float svm_bias[MODEL_CLASSES];

// SVM预测函数声明
int predict_posture_svm(const float sensor[INPUT_SIZE]);
int predict_posture_stm32(const float sensor_data[INPUT_SIZE]);

#endif // POSTURE_MODEL_H
