# src/edge_server.py
import torch
import numpy as np
import asyncio
import json
import time
import random
import websockets
import wfdb
from sklearn.preprocessing import StandardScaler
from model import SleepRNNDemo

# ---------- 配置 ----------
MODEL_TYPE = 'GRU'                # 可选 'RNN', 'GRU', 'LSTM'
HIDDEN_SIZE = 64                  # 根据你的选择
WEIGHTS_PATH = f'checkpoints/ecg_{MODEL_TYPE.lower()}_h{HIDDEN_SIZE}.pth'
HOST = "127.0.0.1"
PORT = 8766

# 异常检测参数
ERROR_HISTORY_LEN = 100
THRESHOLD_FACTOR = 3.0

# 测试记录（未在训练中使用的记录）
TEST_RECORD = '105'               # 可改为 '106', '107' 等
SAMPLES = 5000                    # 截取的点数

# ---------- 加载模型 ----------
device = torch.device('cpu')
model = SleepRNNDemo(cell_type=MODEL_TYPE, hidden_size=HIDDEN_SIZE).to(device)
try:
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device))
    print(f"成功加载权重: {WEIGHTS_PATH}")
except FileNotFoundError:
    print(f"警告: 未找到 {WEIGHTS_PATH}，将使用随机初始化权重进行演示。")
model.eval()

# ---------- 加载真实 MIT-BIH 数据 ----------
def load_real_ecg(record_name, sampto):
    """
    从 MIT-BIH 数据库加载指定记录的第一导联（MLII），归一化后返回一维数组。
    """
    print(f"正在加载记录 {record_name} (前 {sampto} 个点)...")
    record = wfdb.rdrecord(record_name, pn_dir='mitdb', sampto=sampto)
    signal = record.p_signal[:, 0]   # 第一导联
    # 归一化（使用整条记录的均值和标准差，与训练时做法一致）
    scaler = StandardScaler()
    signal_norm = scaler.fit_transform(signal.reshape(-1, 1)).flatten()
    print(f"加载完成，信号长度: {len(signal_norm)}")
    return signal_norm

# 加载真实信号（若网络不畅，首次会自动下载数据）
test_signal = load_real_ecg(TEST_RECORD, SAMPLES)

# 可选：在真实信号上叠加一些尖峰以演示报警（若不想叠加，注释掉下面几行）
np.random.seed(42)
for _ in range(10):
    pos = np.random.randint(200, len(test_signal)-200)
    test_signal[pos:pos+10] += 2.0 * np.random.randn(10)   # 模拟室性早搏

# ---------- 异常检测状态 ----------
error_history = []

def detect_anomaly(error):
    error_history.append(error)
    if len(error_history) > ERROR_HISTORY_LEN:
        error_history.pop(0)
    if len(error_history) < 10:
        return False, 0.0, 0.0
    mean_err = np.mean(error_history)
    std_err = np.std(error_history)
    threshold = mean_err + THRESHOLD_FACTOR * std_err
    is_anomaly = error > threshold
    return is_anomaly, mean_err, threshold

# ---------- WebSocket 流 ----------
async def stream_data(websocket):
    print(f"[边缘终端] 客户端连接，开始推送真实心电预测流 (模型: {MODEL_TYPE})")
    seq_len = 50
    window = list(test_signal[:seq_len])
    idx = seq_len

    try:
        with torch.no_grad():
            while idx < len(test_signal) - 1:
                start_time = time.time()

                # 输入 (1, seq_len, 1)
                input_tensor = torch.tensor(window, dtype=torch.float32).view(1, seq_len, 1).to(device)
                pred_tensor = model(input_tensor)          # (1, seq_len, 1)
                pred_value = pred_tensor[0, -1, 0].item()  # 最后一步预测

                actual_value = test_signal[idx]
                error = abs(actual_value - pred_value)
                is_anomaly, mean_err, threshold = detect_anomaly(error)

                # 模拟边缘计算延迟（含真实计算时间 + 随机抖动）
                calc_time = (time.time() - start_time) * 1000
                simulated_latency = calc_time + random.uniform(2.0, 10.0)

                payload = {
                    "timestamp": time.time() * 1000,
                    "model_type": MODEL_TYPE,
                    "ch1_actual": float(actual_value),
                    "ch2_predict": float(pred_value),
                    "error_abs": float(error),
                    "latency_ms": round(simulated_latency, 2),
                    "alert": 1 if is_anomaly else 0,
                    "threshold": float(threshold),
                    "mean_error": float(mean_err)
                }
                await websocket.send(json.dumps(payload))

                # 更新滑动窗口
                window.pop(0)
                window.append(actual_value)
                idx += 1

                await asyncio.sleep(0.03)   # 约 33 Hz 采样（可调整）

    except websockets.exceptions.ConnectionClosed:
        print("客户端断开连接")
    except Exception as e:
        print(f"流异常: {e}")

async def main():
    async with websockets.serve(stream_data, HOST, PORT):
        print("===============================================")
        print(f"  边缘计算遥测终端（真实心电）已启动")
        print(f"  模型: {MODEL_TYPE} (hidden_size={HIDDEN_SIZE})")
        print(f"  测试记录: {TEST_RECORD} (前 {SAMPLES} 点)")
        print(f"  监听: ws://{HOST}:{PORT}")
        print("  等待前端监控面板接入...")
        print("===============================================")
        await asyncio.Future()  # 永久运行

if __name__ == "__main__":
    asyncio.run(main())