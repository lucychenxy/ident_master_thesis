import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard.writer import SummaryWriter
from datetime import datetime as dt
from tqdm import tqdm
import argparse
import numpy as np
import pandas as pd
import json
from pathlib import Path

from utils.dataloader import get_dataloaders
from models import RobWSOccupancyNetwork
from utils.loss import CombinedLoss
from utils.rob_encodings import *


def main(output_dir, lr, batch_size, pdrop, combo_loss_scale, 
         num_layers, hidden_size, epochs, id):
    datetime = dt.now().strftime('%Y-%m-%d_%H:%M:%S')
    writer = SummaryWriter(log_dir=f"runs1/{output_dir}/id{id}_lr{str(lr)}_{str(datetime)}/")

    # get device info
    is_cuda = torch.cuda.is_available()
    if is_cuda:
        device = torch.device("cuda")
        print("GPU is available")
    else:
        device = torch.device("cpu")
        print("GPU not available, CPU used")


    # load rob encodings
    SAMPLE_ROBOT_FOLDER = Path(__file__).parent / 'data_generation' / 'RobotsGen' / 'sample_robot'
    with open(SAMPLE_ROBOT_FOLDER / 'sample_robs.json') as file:
        rob_list = json.load(file)
        sample_sg_rob = rob_list[0]
        rob_repr = assembly_encoding_from_parameterized(db=get_parameterized_db(), assembly_ids=sample_sg_rob)
        rob_repr = torch.from_numpy(rob_repr).to(device)
        rob_repr = rob_repr.unsqueeze(0).to(torch.float32)
    
    # TODO: Write the sampling process in a function
    # sample reachable points
    num_reachable_points = 2048
    df = pd.read_parquet(SAMPLE_ROBOT_FOLDER / 'robot_0_df.parquet')
    pos_rob_array = np.stack(df['cartesian_pos'].dropna())
    random_indices = np.random.choice(pos_rob_array.shape[0], size=3*num_reachable_points, replace=False)
    sampled_reachable_points = pos_rob_array[random_indices]
    reachable_points_train = sampled_reachable_points[:num_reachable_points]
    reachable_points_val = sampled_reachable_points[num_reachable_points:]

    # sample unreachable points
    num_unreachable_points = 2048
    unreachable_points = np.load(SAMPLE_ROBOT_FOLDER / 'unreachable.npz', allow_pickle=True)
    unreachable_points = unreachable_points['arr']
    random_indices = np.random.choice(unreachable_points.shape[0], size=3*num_unreachable_points, replace=False)
    sampled_unreachable_points = unreachable_points[random_indices]
    unreachable_points_train = sampled_unreachable_points[:num_unreachable_points]
    unreachable_points_val = sampled_unreachable_points[num_unreachable_points:]

    train_points = np.concatenate((reachable_points_train, unreachable_points_train), axis=0)
    train_points = torch.from_numpy(train_points).to(device).unsqueeze(0).to(torch.float32)
    train_occ = np.zeros(num_reachable_points+num_unreachable_points)
    train_occ[:num_reachable_points] = 1
    train_occ = torch.from_numpy(train_occ).to(device).unsqueeze(0)
    val_points = np.concatenate((reachable_points_val, unreachable_points_val), axis=0)
    val_points = torch.from_numpy(val_points).to(device).unsqueeze(0).to(torch.float32)
    val_occ = np.zeros(2*(num_reachable_points+num_unreachable_points))
    val_occ[:2*num_reachable_points] = 1
    val_occ = torch.from_numpy(val_occ).to(device).unsqueeze(0)

    lstm_config = {'embdddings_dim': rob_repr.shape[-1],
                   'lstm_hidden_size': hidden_size,
                   'lstm_num_layers': num_layers}
    ONet_confg = {'z_dim': 0,
                  'ONet_hidden_size': 256,
                  'ONet_n_block': 2
    }
    
    net = RobWSOccupancyNetwork(encoder_config=lstm_config, decoder_config=ONet_confg).to(device)
    criterion = nn.BCELoss()
    sigmoid = nn.Sigmoid()


    # set optimizer
    optimizer = optim.Adam(net.parameters(), lr=lr)
    # optimizer = optim.Adamax(net.parameters(), lr=lr)
    # clip = 5.0  # gradient clipping

    # training loop
    for e in range(epochs):
        print(f"--------- Epoch {e + 1} ----------")

        net.train()

        print("---- TRAINING ----")
        # zero accumulated gradients
        net.zero_grad()

        # get the output from the model
        train_pred = net(train_points, rob_repr).logits

        # calculate the loss and perform backprop
        train_true = train_occ.to(torch.float32)
        train_loss = criterion(sigmoid(train_pred), train_true)
        train_loss.backward()

        # Log gradients and weights for debugging
        weights = []
        weight_layer_names = []
        for layer_name, param in net.named_parameters():
            if not param.requires_grad:
                raise ValueError(f"{layer_name} requires gradient computation!")

            if 'weight' in layer_name:
                weights.append(param)
                weight_layer_names.append(layer_name)
                gradient = param.grad
                if type(gradient) is None:
                    raise TypeError(f"The gradient of {layer_name} is a NoneType Object!")
                #else:
                #    print(f"Gradient value: {gradient}")

        # `clip_grad_norm` helps prevent the exploding gradient problem in RNNs / LSTMs
        # nn.utils.clip_grad_norm_(net.parameters(), clip)
        optimizer.step()

        # log to tensorboard
        writer.add_scalar('Loss/train', train_loss, e)
        print(f'Loss: {train_loss}')
        for name, weight in zip(weight_layer_names, weights):
            writer.add_histogram(f'{name}/weights', weight.data, e)
            writer.add_histogram(f'{name}/gradients', weight.grad, e)

        # validation loop
        print("--- VALIDATION ---")
        with torch.no_grad():
            net.eval()

            val_pred = net(val_points, rob_repr).logits
            val_true = val_occ.to(torch.float32)
            val_loss = criterion(sigmoid(val_pred), val_true)
            # val_loss = torch.tensor(val_loss)

            # log to tensorboard
            writer.add_scalar('Loss/val', val_loss, e)
            print(f'Loss: {val_loss}')



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, default="train_results")
    parser.add_argument("--lr", type=float, default=5e-4, help="learning rate")
    parser.add_argument("--batch_size", type=int, default=1, help="batch size used for training and validation")
    parser.add_argument("--pdrop", type=float, default=0.5, help="Dropout probability used in LSTM layers")
    parser.add_argument("--combo_loss_scale", type=float, default=1, help="Scale factor for BCE in the combo loss")
    parser.add_argument("--num_layers", type=int, default=1, help="# of recurrent LSTM layers")
    parser.add_argument("--hidden_size", type=int, default=100, help="hidden size used in the LSTM model layers")
    parser.add_argument("--epochs", type=int, default=50, help="number of training epochs")
    parser.add_argument("--id", type=int, default=0, help="identifier for the current run")

    args = parser.parse_args()
    kwargs = vars(args)
    print(args)

    main(**kwargs)
