import numpy as np
import joblib

# --- 加载模型 ---
clf = joblib.load('models_12_sensors/svm_model.pkl')
scaler = joblib.load('models_12_sensors/scaler.pkl')
pca = joblib.load('models_12_sensors/pca.pkl')
label_encoder = joblib.load('models_12_sensors/label_encoder.pkl')

def compare_stm32_decision_scores(sensor_data, stm32_scores):
    """
    sensor_data: list of 12 floats/ints
    stm32_scores: list of floats from STM32 decision_scores
    """
    x = np.array(sensor_data).reshape(1, -1)
    x_scaled = scaler.transform(x)
    x_pca = pca.transform(x_scaled)

    py_scores = clf.decision_function(x_pca).flatten()
    py_pred_idx = np.argmax(py_scores)
    py_pred_label = label_encoder.inverse_transform([py_pred_idx])[0]

    stm32_pred_idx = np.argmax(stm32_scores)
    stm32_pred_label = label_encoder.inverse_transform([stm32_pred_idx])[0]
    
    print("Class order:", clf.classes_)
    print("SVM coef matrix shape:", clf.coef_.shape)

    for i, c in enumerate(clf.classes_):
        print(f"\nClass {c} coef mapping:")
        for j in range(len(clf.coef_[i])):
            print(f"  PCA[{j}] -> coef[{i}][{j}] = {clf.coef_[i][j]}")


    print("=== Decision Scores Comparison ===")
    print("Python : ", py_scores)
    print("STM32   : ", stm32_scores)
    print("Diff    : ", py_scores - np.array(stm32_scores))
    print("Python Predict : ", py_pred_label)
    print("STM32 Predict  : ", stm32_pred_label)

# --- 示例调用 ---
# sensor_sample = [0, 0, 400, 600, 0, 0, 500, 400, 500, 500, 500, 500]
# sensor_sample = [400, 600, 0, 0, 600, 400, 300, 200, 500, 500, 500, 500]
sensor_sample = [350, 400, 400, 380, 500, 400, 500, 400, 500, 500, 500, 500]
stm32_scores_sample = [-25.556911, -6.663310, 17.217102]  # 从 STM32 debug 输出

compare_stm32_decision_scores(sensor_sample, stm32_scores_sample)
