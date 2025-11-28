#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import joblib
import os
from micromlgen import port

OUTPUT_DIR = "cubeide/Core"

def load_pickle(name):
    with open(name, "rb") as f:
        return joblib.load(f)

print("📦 Loading model files...")

svm = load_pickle("models_12_sensors/svm_model.pkl")
scaler = load_pickle("models_12_sensors/scaler.pkl")
pca = load_pickle("models_12_sensors/pca.pkl")
label_encoder = load_pickle("models_12_sensors/label_encoder.pkl")

print("✔ Loaded")

# -------------------------------------------------------------------------
# 1️⃣ 生成 Scaler 参数
# -------------------------------------------------------------------------
scaler_type = scaler.__class__.__name__

if scaler_type == "StandardScaler":
    scale = scaler.scale_.astype(np.float32)
    mean = scaler.mean_.astype(np.float32)
elif scaler_type == "MinMaxScaler":
    scale = scaler.scale_.astype(np.float32)
    mean = scaler.min_.astype(np.float32)
else:
    raise ValueError(f"⚠ Unsupported scaler type: {scaler_type}")


with open(f"{OUTPUT_DIR}/Inc/model_scaler.h", "w") as f:
    f.write("#ifndef MODEL_SCALER_H\n#define MODEL_SCALER_H\n\n")
    f.write(f"#define INPUT_SIZE {len(scale)}\n\n")
    
    f.write("static const float scaler_scale[INPUT_SIZE] = {")
    f.write(",".join(f"{v:.6f}f" for v in scale))
    f.write("};\n\n")

    f.write("static const float scaler_mean[INPUT_SIZE] = {")
    f.write(",".join(f"{v:.6f}f" for v in mean))
    f.write("};\n\n")

    f.write("#endif\n")

print("✔ model_scaler.h generated")

# -------------------------------------------------------------------------
# 2️⃣ 生成 PCA 参数
# -------------------------------------------------------------------------
components = pca.components_.astype(np.float32)

with open(f"{OUTPUT_DIR}/Inc/model_pca.h", "w") as f:
    f.write("#ifndef MODEL_PCA_H\n#define MODEL_PCA_H\n\n")
    f.write(f"#define PCA_SIZE {components.shape[0]}\n")
    f.write(f"#define INPUT_SIZE {components.shape[1]}\n\n")
    f.write("static const float pca_matrix[PCA_SIZE][INPUT_SIZE] = {\n")

    for row in components:
        f.write("{" + ",".join(f"{v:.6f}f" for v in row) + "},\n")

    f.write("};\n\n#endif\n")

print("✔ model_pca.h generated")

# -------------------------------------------------------------------------
# 3️⃣ 生成 SVM 参数
# -------------------------------------------------------------------------
coef = svm.coef_.astype(np.float32)
intercept = svm.intercept_.astype(np.float32)

with open(f"{OUTPUT_DIR}/Inc/model_weights.h", "w") as f:
    f.write("#ifndef MODEL_WEIGHTS_H\n#define MODEL_WEIGHTS_H\n\n")
    f.write(f"#define MODEL_CLASSES {len(label_encoder.classes_)}\n")
    f.write(f"#define PCA_SIZE {coef.shape[1]}\n\n")

    f.write("static const float svm_weights[MODEL_CLASSES][PCA_SIZE] = {\n")
    for row in coef:
        f.write("{" + ",".join(f"{v:.6f}f" for v in row) + "},\n")
    f.write("};\n\n")

    f.write("static const float svm_bias[MODEL_CLASSES] = {")
    f.write(",".join(f"{v:.6f}f" for v in intercept))
    f.write("};\n\n#endif\n")

print("✔ model_weights.h generated")

# -------------------------------------------------------------------------
# 4️⃣ Label map
# -------------------------------------------------------------------------
with open(f"{OUTPUT_DIR}/Inc/model_labels.h", "w") as f:
    f.write("#ifndef MODEL_LABELS_H\n#define MODEL_LABELS_H\n\n")
    for i, label in enumerate(label_encoder.classes_):
        f.write(f"#define LABEL_{label.upper()} {i}\n")
    f.write("\n#endif\n")

print("✔ model_labels.h generated")

# -------------------------------------------------------------------------
# 5️⃣ 生成 C 推理函数
# -------------------------------------------------------------------------
predict_c = r"""
#ifndef POSTURE_PREDICT_H
#define POSTURE_PREDICT_H

#include "model_scaler.h"
#include "model_pca.h"
#include "model_weights.h"
#include <math.h>

// 简单蓝牙打印宏，如果你用的是 printf 或其他可以改
#ifndef bluetooth_printf
#define bluetooth_printf(...) // 或者 printf(__VA_ARGS__)
#endif

int predict_posture(const float input_raw[INPUT_SIZE])
{
    float x[INPUT_SIZE];

    // 1️⃣ StandardScaler
    for(int i=0; i<INPUT_SIZE; i++)
        x[i] = (input_raw[i] - scaler_mean[i]) / scaler_scale[i];

    bluetooth_printf("\r\nSCALED:\r\n");
    for(int i=0; i<INPUT_SIZE; i++)
        bluetooth_printf("%.6f,", x[i]);

    // 2️⃣ PCA
    // 修正：pca_matrix[r][c] 对应 Python components_[r,c]
    float xp[PCA_SIZE];
    for(int r=0; r<PCA_SIZE; r++) {
        xp[r] = 0;
        for(int c=0; c<INPUT_SIZE; c++)
            xp[r] += x[c] * pca_matrix[r][c];
    }

    bluetooth_printf("\r\nPCA RESULT:\r\n");
    for(int i=0; i<PCA_SIZE; i++)
        bluetooth_printf("%.6f,", xp[i]);

    // 3️⃣ Linear SVM Prediction
    float bestScore = -INFINITY;
    int bestClass = 0;

    for(int c=0; c<MODEL_CLASSES; c++) {
        float s = svm_bias[c];
        for(int i=0; i<PCA_SIZE; i++)
            s += xp[i] * svm_weights[c][i];

        bluetooth_printf("\r\n Class %d Score: %.6f", c, s);

        if(s > bestScore) {
            bestScore = s;
            bestClass = c;
        }
    }

    return bestClass;
}

#endif

"""

with open(f"{OUTPUT_DIR}/Src/model_predict.c", "w") as f:
    f.write(predict_c)

print("✔ model_predict.c generated")

print("\n🎉 Export Completed — STM32 firmware ready!\n")
