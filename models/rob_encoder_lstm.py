import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class LSTMRobEncoder(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, drop_prob=0.5):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            dropout=drop_prob, batch_first=True)
        

    def forward(self, x, lengths):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        packed_x = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        _, (final_h, _) = self.lstm(packed_x, (h0, c0))

        return final_h[-1]

class BinaryLSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size, drop_prob=0.5, mode='cnn'):
        super(BinaryLSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.square_size = int(np.sqrt(hidden_size))
        self.flat_size = output_size * output_size * output_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            dropout=drop_prob, batch_first=True)
        self.mode = mode
        self.fc = nn.Linear(hidden_size, self.flat_size)
        self.cnn1 = nn.Conv2d(1, self.output_size * 2, kernel_size=(3, 3), padding=1)
        self.maxpool = nn.MaxPool2d(3, stride=2)
        self.cnn2 = nn.Conv2d(self.output_size * 2, self.output_size, kernel_size=(3, 3), padding=1)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        output, (final_h, final_c) = self.lstm(x, (h0, c0))

        if self.mode == 'linear':  # linear, fully connected module
            out = self.fc(final_h[-1])
            out = torch.reshape(out, (self.output_size, self.output_size, self.output_size))
        else:  # CNN module
            out = torch.reshape(final_h, (1, self.square_size, self.square_size))
            out = F.relu(self.cnn1(out))
            out = self.maxpool(out)
            out = F.relu(self.cnn2(out))
            out = F.interpolate(out.unsqueeze(0), size=(self.output_size, self.output_size), mode='bilinear',
                                align_corners=False)
        return out


class BinaryTwoDimLSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size, optim_typ, drop_prob=0.5, mode='cnn'):
        super(BinaryTwoDimLSTMModel, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.square_size = int(np.sqrt(hidden_size))
        self.flat_size = output_size * output_size
        self.num_layers = num_layers
        self.optim_typ = optim_typ
        self.mode = mode
        if self.mode == 'cnn':
            self.hidden_size = self.square_size * self.square_size  # change hidden size so it fits square definition
            self.cnn1 = nn.Conv2d(1, 16, kernel_size=(3, 3), padding=1)
            self.maxpool = nn.MaxPool2d(3, stride=2)
            self.cnn2 = nn.Conv2d(16, 1, kernel_size=(3, 3), padding=1)
        elif self.mode == 'linear':
            self.fc = nn.Linear(hidden_size, self.flat_size)
        self.lstm = nn.LSTM(input_size, self.hidden_size, self.num_layers,
                            dropout=drop_prob, batch_first=True)

    def forward(self, x, lengths):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        packed_x = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        output, (final_h, final_c) = self.lstm(packed_x, (h0, c0))

        if self.mode == 'linear':  # linear, fully connected module
            out = self.fc(final_h[-1])
            out = torch.reshape(out, (-1, self.output_size, self.output_size))
            if self.optim_typ == 'binary':
                out = torch.sigmoid(out)  # torch.unsqueeze(out, 0)
        else:  # CNN module
            out = torch.reshape(final_h, (1, self.square_size, self.square_size))
            out = self.cnn1(out)
            out = F.tanh(out)
            out = self.maxpool(out)
            out = F.tanh(self.cnn2(out))
            out = F.interpolate(out.unsqueeze(0), size=(self.output_size, self.output_size), mode='bilinear',
                                align_corners=False)
            if self.optim_typ == 'binary':
                out = torch.sigmoid(out.squeeze(dim=1))
        return out
