import joblib
import numpy as np
import serial
import time

# ===================== Load Model Files =====================
model = joblib.load('models_12_sensors/svm_model.pkl')
scaler = joblib.load('models_12_sensors/scaler.pkl')
pca = joblib.load('models_12_sensors/pca.pkl')
label_encoder = joblib.load('models_12_sensors/label_encoder.pkl')

# ===================== Serial Port Setup =====================
try:
    ser = serial.Serial('/dev/cu.HC05', 115200, timeout=1)
    print("Connected to /dev/cu.HC05")
    time.sleep(2)  # 等待连接稳定
except serial.SerialException as e:
    print(f"Failed to connect to /dev/cu.HC05: {e}")
    exit(1)

print("\n===== REAL-TIME PREDICTION START =====\n")

def predict_single_sample(sample_data):
    """对单个样本进行预测"""
    sample = np.array(sample_data).reshape(1, -1)
    
    print("\n===== DEBUG START (Python) =====\n")
    
    # ===================== Step 1: Scaler =====================
    scaled = (sample - scaler.mean_) / scaler.scale_
    
    print("--- Scaler Output ---")
    for i, v in enumerate(scaled[0]):
        print(f"x[{i}] = {v:.6f}")
    
    # ===================== Step 2: PCA =====================
    xp = scaled @ pca.components_.T
    
    print("\n--- PCA Output ---")
    for i, v in enumerate(xp[0]):
        print(f"xp[{i}] = {v:.6f}")
    
    # ===================== Step 3: SVM Decision Function =====================
    coef = model.coef_
    bias = model.intercept_
    
    scores = coef @ xp.T + bias.reshape(-1,1)
    
    print("\n--- SVM Decision Function ---")
    values = []
    for i, s in enumerate(scores):
        val = float(s[0])
        values.append(val)
        print(f"Class {i} score = {val:.6f}")
    
    # ===================== Step 4: Argmax =====================
    pred = np.argmax(values)
    label = label_encoder.inverse_transform([pred])[0]
    
    print(f"\n>>> FINAL PREDICTION = {pred} ({label}) <<<")
    print("\n===== DEBUG END =====\n")
    
    return pred, label, values

# ===================== Main Loop =====================
try:
    while True:
        if ser.in_waiting > 0:
            line = ser.readline().decode('utf-8').strip()
            
            # 跳过空行
            if not line:
                continue
                
            # 解析数据格式: "241, 56, 0, 0, 592, 454, 0, 0, 953, 3687, 0, 0;"
            # 移除末尾的分号
            if line.endswith(';'):
                line = line[:-1]
            
            try:
                # 分割并转换为整数
                sensor_values = [int(x.strip()) for x in line.split(',')]
                
                # 确保有12个值
                if len(sensor_values) == 12:
                    # 进行预测
                    pred, label, values = predict_single_sample(sensor_values)
                    
                    # 打印结果
                    print(f"Input: {sensor_values}")
                    print(f"Scores: [{', '.join([f'{v:.3f}' for v in values])}]")
                    print(f">>> PREDICTION = {pred} ({label}) <<<")
                    print("-" * 50)
                else:
                    print(f"Invalid data length: {len(sensor_values)} (expected 12)")
                    
            except ValueError as e:
                print(f"Data parsing error: {e}")
                print(f"Raw line: {line}")
                
except KeyboardInterrupt:
    print("\n===== STOPPED BY USER =====")
except serial.SerialException as e:
    print(f"Serial error: {e}")
finally:
    ser.close()
    print("Serial port closed")
