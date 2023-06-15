import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard.writer import SummaryWriter
from datetime import datetime as dt
from tqdm import tqdm
import argparse
import numpy as np
from scipy.stats import wasserstein_distance

from utils.dataloader import get_dummyloaders
from model import BinaryTwoDimLSTMModel, BinaryLSTMModel, SentimentLSTM, BinaryTwoDimRNNModel
from utils.loss import *
import matplotlib.pyplot as plt
import math
import torch.nn.functional as F


# TODO: sanity check with standard Cross Entropy
# TODO: change calculation of Wasserstein loss
# TODO: simplify model architecture
# TODO: store trained model weights

# TODO: sanity check with standard Cross Entropy
# TODO: change calculation of Wasserstein loss
# TODO: simplify model architecture
# TODO: store trained model weights

def main(data, output_dir, lr, batch_size, pdrop, num_layers, hidden_size, module_type, epochs, id):
    datetime = dt.now().strftime('%Y-%m-%d_%H:%M:%S')
    writer = SummaryWriter(log_dir=f"runs/{output_dir}_{data}/id{id}_lr{str(lr)}_{str(datetime)}/")

def main(data, output_dir, lr, batch_size, pdrop, num_layers, hidden_size, module_type, epochs, id):
    datetime = dt.now().strftime('%Y-%m-%d_%H:%M:%S')
    writer = SummaryWriter(log_dir=f"runs/{output_dir}_{data}/id{id}_lr{str(lr)}_{str(datetime)}/")

    # get device info
    is_cuda = torch.cuda.is_available()
    if is_cuda:
        device = torch.device("cuda")
        print("GPU is available")
    else:
        device = torch.device("cpu")
        print("GPU not available, CPU used")

    if data == "dummy":
        print("Using dummy data")
        # get dataloaders
        train_loader, val_loader, vocab_size = get_dummyloaders(batch_size)

        # initialize model
        net = SentimentLSTM(vocab_size=vocab_size + 1,
                            hidden_size=256,
                            num_layers=num_layers,
                            output_size=1,
                            drop_prob=pdrop)
        net = net.to(device)

        # define loss function
        criterion = nn.BCELoss()
    elif data == "2d":
        print("TODO: set up custom dataloader")
        # get dataloaders
        # train_loader, val_loader, input_size = get_dummyloaders(batch_size)

        # ------ train data ------
        train_input_file = "data_generation/Data/one_sample_2d/train/Binary_Assembly_r" \
                           ":f8d732cc-1288-4c04-9999-4e0c52eefba8.npy"
        train_label_file = "data_generation/Data/one_sample_2d/train/Grid_Workspace_r" \
                           ":f8d732cc-1288-4c04-9999-4e0c52eefba8.npy"
        train_input = np.load(train_input_file, allow_pickle=True)
        train_label = np.load(train_label_file, allow_pickle=True)
        train_input, train_label = torch.from_numpy(train_input.astype('float32')).to(device), \
                       torch.from_numpy(train_label.astype('float32')).to(device)
        train_input, train_label = torch.unsqueeze(train_input, 0), torch.unsqueeze(train_label, 0)

        # transform labels into 2d space
        non_zero_indices = torch.nonzero(train_label)
        twodim_labels = train_label[:, :, :, non_zero_indices[0, -1]]
        non_zero_indices_two = torch.nonzero(twodim_labels)
        train_label = twodim_labels

        input_size = train_input.shape[-1]  # if input (12, 5) -> 12 modules = input length, 5 types = input size
        output_size = train_label.shape[-1]

        # ------ val data ------
        val_input_file = "data_generation/Data/one_sample_2d/val/Binary_Assembly_r" \
                         ":e5a6b457-602a-4c9b-8cc5-9734ec7099c1.npy"
        val_label_file = "data_generation/Data/one_sample_2d/val/Grid_Workspace_r" \
                         ":e5a6b457-602a-4c9b-8cc5-9734ec7099c1.npy"
        val_input = np.load(val_input_file, allow_pickle=True)
        val_label = np.load(val_label_file, allow_pickle=True)

        val_input = torch.from_numpy(val_input.astype('float32')).to(device)
        val_label = torch.from_numpy(val_label.astype('float32')).to(device)

        val_input = torch.unsqueeze(val_input, 0)
        val_label = torch.unsqueeze(val_label, 0)

        # transform labels into 2d space
        non_zero_val = torch.nonzero(val_label)
        twodim_val_labels = val_label[:, :, :, non_zero_val[0, -1]]
        non_zero_indices_two_val = torch.nonzero(twodim_val_labels)
        val_label = twodim_val_labels

        # define loss function
        criterion = nn.CrossEntropyLoss()
        #criterion = WassersteinLoss()
        #criterion = wasserstein_distance
        #criterion = JaccardLoss()

        # initialize model
        """net = BinaryTwoDimLSTMModel(input_size=input_size,
                              hidden_size=hidden_size,
                              num_layers=num_layers,
                              output_size=output_size,
                              drop_prob=pdrop,
                              mode=module_type)"""
        
        net = BinaryTwoDimRNNModel(input_size=input_size,
                              hidden_size=hidden_size,
                              num_layers=num_layers,
                              output_size=output_size,
                              drop_prob=pdrop,
                              mode=module_type)
        net = net.to(device)
    else:
        exit(0)

    # set optimizer
    optimizer = optim.Adam(net.parameters(), lr=lr)
    clip = 5.0  # gradient clipping

    # training loop
    for e in range(epochs):
        print(f"--------- Epoch {e + 1} ----------")
        net.train()

        print("---- TRAINING ----")
        # zero accumulated gradients
        net.zero_grad()

        # get the output from the model
        train_output = net(train_input)

        # calculate the loss and perform backprop
        #train_pred = train_output.squeeze().detach().numpy()
        #train_true = train_label.float().squeeze()
        #train_pred = torch.unsqueeze(train_output, 0)
        train_pred = train_output
        train_true = train_label
        #train_true = train_label.flatten().unsqueeze(0).float()
        #train_loss = criterion(train_pred, train_true) # In cross entropy, prediction is the first argument
        train_loss = F.binary_cross_entropy(torch.sigmoid(train_pred), train_true)
        #train_loss = torch.tensor(train_loss, requires_grad=True)
        train_loss.backward()

        # Log gradients and weights for debugging
        weights = []
        weight_layer_names = []
        for layer_name, param in net.named_parameters():
            if not param.requires_grad:
                raise ValueError(f"!!!{layer_name} requires gradient computation!!!")

            if 'weight' in layer_name:
                weights.append(param)
                weight_layer_names.append(layer_name)
                gradient = param.grad
                if type(gradient) is None:
                    raise TypeError(f"!!!!!The gradient of {layer_name} is a NoneType Object!!!!!")


        # `clip_grad_norm` helps prevent the exploding gradient problem in RNNs / LSTMs
        #nn.utils.clip_grad_norm_(net.parameters(), clip)
        optimizer.step()

        # log to tensorboard
        writer.add_scalar('Loss/train', train_loss, e)
        for name,weight in zip(weight_layer_names,weights):
            writer.add_histogram(f'{name}/weights', weight.data, e)
            writer.add_histogram(f'{name}/gradients', weight.grad, e)

        """
        for inputs, labels in tqdm(train_loader, desc="Training"):
            inputs, labels = inputs.to(device), labels.to(device)
            bs = inputs.size(0)

            # initialize hidden state
            h = net.init_hidden(bs)  # dynamic 'bs' instead of 'batch_size' due to last batch being smaller

            # Creating new variables for the hidden state, otherwise
            # we'd backprop through the entire training history
            h = tuple([each.data for each in h])

            # zero accumulated gradients
            net.zero_grad()

            # get the output from the model
            output, h = net(inputs, h)

            # calculate the loss and perform backprop
            loss = criterion(output.squeeze(), labels.float())
            loss.backward()
            # `clip_grad_norm` helps prevent the exploding gradient problem in RNNs / LSTMs
            nn.utils.clip_grad_norm_(net.parameters(), clip)
            optimizer.step()

            # log to tensorboard
            writer.add_scalar('Loss/train', loss, e)
        """

        # validation loop
        print("--- VALIDATION ---")
        with torch.no_grad():
            net.eval()

            val_output = net(val_input)
            #val_pred = val_output.squeeze().detach().numpy()
            #val_true = val_label.float().squeeze()
            #val_pred = torch.unsqueeze(val_output, 0)
            val_pred = val_output
            val_true = val_label
            #val_loss = criterion(val_true, val_pred)
            val_loss = F.binary_cross_entropy(torch.sigmoid(val_pred), val_true)
            val_loss = torch.tensor(val_loss)

            # log to tensorboard
            writer.add_scalar('Loss/val', val_loss, e)

    """
        for inputs, labels in tqdm(val_loader, desc="Validation"):
            inputs, labels = inputs.to(device), labels.to(device)
            bs = inputs.size(0)

            # initialize new hidden state
            val_h = net.init_hidden(bs)  # dynamic 'bs' instead of 'batch_size' due to last batch being smaller

            # Creating new variables for the hidden state, otherwise
            # we'd backprop through the entire training history
            val_h = tuple([each.data for each in val_h])

            output, val_h = net(inputs, val_h)
            val_loss = criterion(output.squeeze(), labels.float())

            # log to tensorboard
            writer.add_scalar('Loss/val', val_loss, e)  
        """        


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="2d", choices=["2d", "6d", "dummy"])
    parser.add_argument("--output_dir", type=str, default="train_results")
    parser.add_argument("--lr", type=float, default=5e-3, help="learning rate")
    parser.add_argument("--batch_size", type=int, default=32, help="batch size used for training and validation")
    parser.add_argument("--pdrop", type=float, default=0, help="Dropout probability used in LSTM layers")
    parser.add_argument("--num_layers", type=int, default=1, help="# of recurrent LSTM layers")
    parser.add_argument("--hidden_size", type=int, default=900, help="hidden size used in the LSTM model layers")
    parser.add_argument("--module_type", default="cnn", choices=["linear", "cnn"])
    parser.add_argument("--epochs", type=int, default=40, help="number of training epochs")
    parser.add_argument("--id", type=int, default=0, help="identifier for the current run")

    args = parser.parse_args()
    kwargs = vars(args)
    print(args)

    main(**kwargs)
