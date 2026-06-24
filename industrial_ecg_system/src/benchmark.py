# src/benchmark.py
import time
import torch
import numpy as np
import matplotlib.pyplot as plt
import os
from model import SleepRNNDemo


def benchmark_inference(cell_type='LSTM', hidden_sizes=[16, 32, 64, 128], seq_len=50, iterations=1000):
    """
    测量不同hidden_size下的推理延迟和参数量，模拟边缘设备（CPU）。
    """
    device = torch.device('cpu')  # 强制使用CPU模拟边缘
    results = {}

    for h in hidden_sizes:
        model = SleepRNNDemo(cell_type=cell_type, hidden_size=h).to(device)
        model.eval()
        dummy_input = torch.randn(1, seq_len, 1).to(device)

        # 预热
        for _ in range(10):
            _ = model(dummy_input)

        # 测量推理时间
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        start = time.perf_counter()
        for _ in range(iterations):
            _ = model(dummy_input)
        elapsed = time.perf_counter() - start
        avg_latency_ms = (elapsed / iterations) * 1000

        # 参数量（粗略估算功耗）
        params = sum(p.numel() for p in model.parameters())
        results[h] = {'latency_ms': avg_latency_ms, 'params': params}
        print(f"Hidden={h:3d} | Latency={avg_latency_ms:.3f} ms | Params={params:,}")

    return results


def plot_benchmark(results, cell_type='LSTM'):
    os.makedirs('results', exist_ok=True)
    hidden_sizes = list(results.keys())
    latencies = [results[h]['latency_ms'] for h in hidden_sizes]
    params = [results[h]['params'] for h in hidden_sizes]

    fig, ax1 = plt.subplots(figsize=(10, 5))

    color = 'tab:red'
    ax1.set_xlabel('Hidden Size')
    ax1.set_ylabel('Latency (ms)', color=color)
    ax1.plot(hidden_sizes, latencies, marker='o', color=color, label='Inference Latency')
    ax1.tick_params(axis='y', labelcolor=color)

    ax2 = ax1.twinx()
    color = 'tab:blue'
    ax2.set_ylabel('Number of Parameters', color=color)
    ax2.plot(hidden_sizes, params, marker='s', color=color, label='Params')
    ax2.tick_params(axis='y', labelcolor=color)

    plt.title(f'{cell_type} Model: Latency vs Parameter Count (Edge Simulation)')
    fig.tight_layout()
    plt.savefig(f'results/edge_benchmark_{cell_type.lower()}.png', dpi=300)
    plt.show()
    print(f"图表已保存至 results/edge_benchmark_{cell_type.lower()}.png")


if __name__ == "__main__":
    # 选择最优模型类型（根据之前训练结果，通常LSTM或GRU）
    cell = 'GRU'  # 可以改为'GRU'或'RNN'进行对比
    print(f"========== 边缘推理性能评估 (模型: {cell}) ==========")
    bench_results = benchmark_inference(cell_type=cell, hidden_sizes=[16, 32, 64, 128])
    plot_benchmark(bench_results, cell_type=cell)