# src/model.py
import torch  # <--- 添加这一行
import torch.nn as nn


class SleepRNNDemo(nn.Module):
    """
    统一模型类，支持RNN、GRU、LSTM三种结构，用于时序预测。
    """

    def __init__(self, cell_type='LSTM', input_size=1, hidden_size=32,
                 num_layers=1, output_size=1):
        super(SleepRNNDemo, self).__init__()
        self.cell_type = cell_type.upper()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        if self.cell_type == 'RNN':
            self.rnn_core = nn.RNN(input_size, hidden_size, num_layers, batch_first=True)
        elif self.cell_type == 'GRU':
            self.rnn_core = nn.GRU(input_size, hidden_size, num_layers, batch_first=True)
        elif self.cell_type == 'LSTM':
            self.rnn_core = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        else:
            raise ValueError("cell_type must be 'RNN', 'GRU', or 'LSTM'")

        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x, return_state=False):
        """
        x: (batch, seq_len, input_size)
        return_state: 是否返回隐藏状态（用于梯度分析或特征提取）
        """
        device = x.device
        batch_size = x.size(0)
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(device)

        if self.cell_type == 'LSTM':
            c0 = torch.zeros(self.num_layers, batch_size, self.hidden_size).to(device)
            out, (hn, cn) = self.rnn_core(x, (h0, c0))
            state = (hn, cn)
        else:
            out, hn = self.rnn_core(x, h0)
            state = hn

        y = self.fc(out)  # (batch, seq_len, output_size)
        if return_state:
            return y, state
        return y