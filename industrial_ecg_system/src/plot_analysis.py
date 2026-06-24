# src/plot_analysis.py
import pickle
import matplotlib.pyplot as plt
import os


def plot_results():
    # 加载训练结果
    with open('logs/training_results.pkl', 'rb') as f:
        results = pickle.load(f)

    # 创建 results 目录
    os.makedirs('results', exist_ok=True)

    # 图1：验证损失收敛曲线
    plt.figure(figsize=(10, 5))
    for model, data in results.items():
        plt.plot(data['val_loss'], label=model)
    plt.title('Validation Loss Convergence')
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig('results/val_loss_convergence.png', dpi=300)
    plt.show()

    # 图2：梯度范数对比（反映梯度消失程度）
    plt.figure(figsize=(10, 5))
    for model, data in results.items():
        plt.plot(data['grad_norm'], label=model)
    plt.title('Gradient Norm (Vanishing Gradient Indicator)')
    plt.xlabel('Epoch')
    plt.ylabel('||grad||')
    plt.legend()
    plt.grid(True)
    plt.savefig('results/gradient_norm_comparison.png', dpi=300)
    plt.show()

    # 图3：训练损失和验证损失（可选，显示过拟合情况）
    plt.figure(figsize=(12, 6))
    for model, data in results.items():
        plt.subplot(1, 3, list(results.keys()).index(model) + 1)
        plt.plot(data['train_loss'], label='Train')
        plt.plot(data['val_loss'], label='Val')
        plt.title(f'{model} Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
    plt.tight_layout()
    plt.savefig('results/train_val_loss_per_model.png', dpi=300)
    plt.show()

    print("所有图表已保存至 results/ 目录")


if __name__ == "__main__":
    plot_results()