# src/train.py
import os
import pickle
import torch
import torch.nn as nn
import numpy as np
from utils import load_mit_bih, create_sequences
from model import SleepRNNDemo

def train_model(cell_type, hidden_size=32, seq_len=50, epochs=100,
                batch_size=128, lr=0.001, device=None):
    """
    训练单个模型，返回训练损失、验证损失、梯度范数列表。
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n========== 开始训练 {cell_type} (hidden_size={hidden_size}) ==========")
    print(f"设备: {device}")

    # 1. 加载数据
    data = load_mit_bih(record_names=['100', '101', '102', '103', '104'], sampto=4000)
    X, y = create_sequences(data, seq_len=seq_len)
    # 划分训练集和验证集 (80% / 20%)
    split = int(0.8 * len(X))
    train_X, val_X = X[:split], X[split:]
    train_y, val_y = y[:split], y[split:]

    # 转换为DataLoader
    train_dataset = torch.utils.data.TensorDataset(train_X, train_y)
    val_dataset = torch.utils.data.TensorDataset(val_X, val_y)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # 2. 初始化模型、优化器、损失函数
    model = SleepRNNDemo(cell_type=cell_type, hidden_size=hidden_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    train_losses, val_losses, grad_norms = [], [], []

    # 3. 训练循环
    for epoch in range(epochs):
        model.train()
        total_train_loss = 0.0
        total_grad_norm = 0.0
        num_batches = 0

        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            optimizer.zero_grad()
            output = model(batch_X)               # shape: (batch, seq_len, 1)
            pred = output[:, -1, :]               # 取最后一个时间步作为预测值 (batch, 1)
            loss = criterion(pred, batch_y)
            loss.backward()
            # 计算整个模型的梯度范数
            grad_norm = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    grad_norm += p.grad.norm().item() ** 2
            grad_norm = np.sqrt(grad_norm)
            total_grad_norm += grad_norm
            optimizer.step()
            total_train_loss += loss.item() * batch_X.size(0)
            num_batches += 1

        avg_train_loss = total_train_loss / len(train_loader.dataset)
        avg_grad_norm = total_grad_norm / num_batches
        train_losses.append(avg_train_loss)
        grad_norms.append(avg_grad_norm)

        # 验证
        model.eval()
        total_val_loss = 0.0
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                output = model(batch_X)
                pred = output[:, -1, :]
                loss = criterion(pred, batch_y)
                total_val_loss += loss.item() * batch_X.size(0)
        avg_val_loss = total_val_loss / len(val_loader.dataset)
        val_losses.append(avg_val_loss)

        if (epoch+1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} | Train Loss: {avg_train_loss:.6f} | Val Loss: {avg_val_loss:.6f} | Grad Norm: {avg_grad_norm:.6f}")

    # 保存模型权重
    os.makedirs('checkpoints', exist_ok=True)
    weight_path = f'checkpoints/ecg_{cell_type.lower()}_h{hidden_size}.pth'
    torch.save(model.state_dict(), weight_path)
    print(f"模型权重已保存至 {weight_path}")

    # 返回记录
    return {'train_loss': train_losses, 'val_loss': val_losses, 'grad_norm': grad_norms}


if __name__ == "__main__":
    # 配置
    hidden = 64
    epochs = 100
    seq_len = 50
    models_to_train = ['RNN', 'GRU', 'LSTM']
    all_results = {}

    for cell in models_to_train:
        result = train_model(cell, hidden_size=hidden, seq_len=seq_len, epochs=epochs)
        all_results[cell] = result

    # 保存所有结果到 logs/ 目录
    os.makedirs('logs', exist_ok=True)
    with open('logs/training_results.pkl', 'wb') as f:
        pickle.dump(all_results, f)
    print("\n所有模型训练完成！结果已保存至 logs/training_results.pkl")