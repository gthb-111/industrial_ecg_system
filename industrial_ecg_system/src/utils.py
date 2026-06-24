# src/utils.py
import wfdb
import numpy as np
from sklearn.preprocessing import StandardScaler
import torch


def load_mit_bih(record_names=['100', '101', '102', '103', '104', '105', '106'],
                 sampto=4000):
    """
    加载MIT-BIH心律失常数据库的多个记录，截取前sampto个点，
    返回一维归一化信号（所有记录拼接）。
    参数：
        record_names: 记录名称列表
        sampto: 每个记录截取的点数
    返回：
        data: 归一化后的一维numpy数组
    """
    all_signals = []
    for rec in record_names:
        try:
            # 方法1：使用 rdrecord (推荐，更稳定)
            record = wfdb.rdrecord(rec, pn_dir='mitdb', sampto=sampto)
            ecg = record.p_signal[:, 0]  # 第一导联 (MLII)
            all_signals.append(ecg)
            print(f"成功加载记录 {rec}, 长度 {len(ecg)}")
        except Exception as e:
            print(f"警告：读取记录 {rec} 失败，跳过。错误信息：{e}")
            # 尝试方法2：使用 rdsamp 并指定 pn_dir（新版 wfdb 已改为 pn_dir）
            try:
                signals, fields = wfdb.rdsamp(rec, pn_dir='mitdb', sampto=sampto)
                ecg = signals[:, 0]
                all_signals.append(ecg)
                print(f"成功加载记录 {rec} (通过rdsamp), 长度 {len(ecg)}")
            except Exception as e2:
                print(f"第二种方法也失败：{e2}，跳过此记录。")

    if not all_signals:
        raise ValueError("未成功加载任何记录，请检查网络或数据源。建议：\n"
                         "1. 确保网络畅通，首次使用需从 physionet.org 下载数据。\n"
                         "2. 若网络受限，可手动下载 MIT-BIH 数据文件放置于当前目录的 mitdb/ 文件夹。")

    # 拼接所有记录
    combined = np.concatenate(all_signals)
    # 归一化到均值为0，标准差为1
    scaler = StandardScaler()
    normalized = scaler.fit_transform(combined.reshape(-1, 1)).flatten()
    return normalized


def create_sequences(data, seq_len=50):
    """
    将一维时间序列转换为监督学习的输入X和输出y。
    参数：
        data: 一维数组
        seq_len: 滑动窗口长度
    返回：
        X: shape (num_samples, seq_len, 1)
        y: shape (num_samples, 1)
    """
    X, y = [], []
    for i in range(len(data) - seq_len - 1):
        X.append(data[i:i + seq_len])
        y.append(data[i + seq_len])
    X = torch.tensor(X, dtype=torch.float32).unsqueeze(-1)  # 添加特征维度
    y = torch.tensor(y, dtype=torch.float32).unsqueeze(-1)
    return X, y