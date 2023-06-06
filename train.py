import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard.writer import SummaryWriter
from tqdm import tqdm
import argparse

from utils.dataloader import get_dummyloaders
from model import LSTMModel, SentimentLSTM

#TODO: store trained model weights


def main(data, output_dir, lr, batch_size, pdrop, num_layers, epochs, id):
    writer = SummaryWriter(log_dir=f"runs/{output_dir}_{data}/id{id}_lr{str(lr)}")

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
        net = SentimentLSTM(vocab_size=vocab_size+1,
                            hidden_size=256,
                            num_layers=num_layers,
                            output_size=1,
                            drop_prob=pdrop)
        net = net.to(device)

        # define loss function
        criterion = nn.BCELoss()
    else:
        print("TODO: set up custom dataloader")
        # get dataloaders
        train_loader, val_loader, input_size = get_dummyloaders(batch_size)

        # initialize model
        net = LSTMModel(input_size=input_size,
                        hidden_size=256,
                        num_layers=num_layers,
                        output_size=1,
                        drop_prob=pdrop)
        net = net.to(device)

        exit(0)

    # set optimizer
    optimizer = optim.Adam(net.parameters(), lr=lr)
    clip = 5  # gradient clipping

    # training loop
    for e in range(epochs):
        print(f"--------- Epoch {e-1} ----------")
        net.train()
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

        # validation loop
        net.eval()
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


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="dummy", choices=["2d", "6d", "dummy"])
    parser.add_argument("--output_dir", type=str, default="train_results")
    parser.add_argument("--lr", type=float, default=1e-4, help="learning rate")
    parser.add_argument("--batch_size", type=int, default=32, help="batch size used for training and validation")
    parser.add_argument("--pdrop", type=float, default=0.5, help="Dropout probability used in LSTM layers")
    parser.add_argument("--num_layers", type=int, default=2, help="# of recurrent LSTM layers")
    parser.add_argument("--epochs", type=int, default=30, help="number of training epochs")
    parser.add_argument("--id", type=int, default=0, help="identifier for the current run")

    args = parser.parse_args()
    kwargs = vars(args)
    print(args)

    main(**kwargs)
