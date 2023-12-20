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
from sklearn.metrics import roc_auc_score,accuracy_score
from data_generation.RobotsGen.parameterized_modules import assembly_encoding_from_parameterized
from data_generation.Studies.generate_sample_robs import get_db
from models import RobWSOccupancyNetwork
from data_generation.display_sample_data_voxel_ws import displayPoints


def main(output_dir, lr, batch_size, pdrop, combo_loss_scale, 
         num_layers, hidden_size, epochs, id):
    POINTS_FACTOR = 2048
    datetime = dt.now().strftime('%Y-%m-%d_%H:%M:%S')
    writer = SummaryWriter(log_dir=f"runs1/{output_dir}/id{id}_lr{str(lr)}_{POINTS_FACTOR}_{str(datetime)}/")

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
        rob_repr = assembly_encoding_from_parameterized(db=get_db(), assembly_ids=sample_sg_rob)
        rob_repr = torch.from_numpy(rob_repr).to(device)
        rob_repr = rob_repr.unsqueeze(0).to(torch.float32)
    
    # TODO: Write the sampling process in a function
    # sample reachable points
    num_reachable_points = POINTS_FACTOR
    df = pd.read_parquet(SAMPLE_ROBOT_FOLDER / 'robot_0_df.parquet')
    pos_rob_array = np.stack(df['cartesian_pos'].dropna())
    pos_display = np.unique(np.round(pos_rob_array,2), axis=0)
    #displayPoints(pos_display[:30000])
    random_indices_train = np.random.choice(pos_rob_array.shape[0], size=num_reachable_points, replace=False)
    reachable_points_train = pos_rob_array[random_indices_train]
    val_indices = ~np.isin(np.arange(pos_rob_array.shape[0], dtype=int), random_indices_train)
    reachable_points_val = pos_rob_array[val_indices]
    #displayPoints(reachable_points_val)
    #reachable_points_train = sampled_reachable_points[:num_reachable_points]
    #reachable_points_val = sampled_reachable_points[num_reachable_points:]

    # sample unreachable points
    num_unreachable_points = POINTS_FACTOR
    unreachable_points = np.load(SAMPLE_ROBOT_FOLDER / 'unreachable.npz', allow_pickle=True)
    unreachable_points = unreachable_points['arr']
    random_indices_train = np.random.choice(unreachable_points.shape[0], size=num_unreachable_points, replace=False)
    unreachable_points_train = unreachable_points[random_indices_train]
    val_indices = ~np.isin(np.arange(unreachable_points.shape[0], dtype=int), random_indices_train)
    unreachable_points_val = unreachable_points[val_indices]
    #displayPoints(unreachable_points_val)

    train_points = np.concatenate((reachable_points_train, unreachable_points_train), axis=0)
    displayPoints(train_points)
    train_points = torch.from_numpy(train_points).to(device).unsqueeze(0).to(torch.float32)
    train_occ = np.zeros(num_reachable_points+num_unreachable_points)
    train_occ[:num_reachable_points] = 1
    train_occ = torch.from_numpy(train_occ).to(device).unsqueeze(0)
    val_points = np.concatenate((reachable_points_val, unreachable_points_val), axis=0)
    val_points_display = np.unique(np.round(val_points,2), axis=0)
    #displayPoints(val_points_display[:10000])
    
    val_points = torch.from_numpy(val_points).to(device).unsqueeze(0).to(torch.float32)
    val_occ = np.zeros(reachable_points_val.shape[0]+unreachable_points_val.shape[0])
    val_occ[:reachable_points_val.shape[0]] = 1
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
        all_layers = []
        all_layers_name = []
        for layer_name, param in net.named_parameters():
            all_layers.append(param)
            all_layers_name.append(layer_name)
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

        # TODO: delete after debugging
        # compare weights to debug (val loss varies when no optimization step)
            
        """if e == 0:
            params_from_first_e = []
            for i in range(len(all_layers)):
                params_from_first_e.append(all_layers[i].clone())
        else:
            for i in range(len(all_layers)):
                try:
                    assert(torch.equal(all_layers[i].data, params_from_first_e[i].data))
                except AssertionError:
                    print(f'The params of {all_layers_name[i]} are different from the first epoch')   """ 

        # validation loop
        print("--- VALIDATION ---")
        with torch.no_grad():
            net.eval()

            val_pred_logits = net(val_points, rob_repr).logits
            val_pred_bernoulli = net(val_points, rob_repr).sample().int().squeeze(0).cpu().numpy()
            val_true = val_occ.to(torch.float32)
            #print(torch.unique(val_true))
            #print(val_true.shape)
            #print(np.unique(val_true.cpu().numpy()))
            print(f'Logits: {val_pred_logits}')
            val_loss = criterion(sigmoid(val_pred_logits), val_true)
            val_acc = accuracy_score(val_true.cpu().numpy().squeeze(0), val_pred_bernoulli)
            val_auc = roc_auc_score(val_true.cpu().numpy().squeeze(0), val_pred_bernoulli)
            # val_loss = torch.tensor(val_loss)

            # log to tensorboard
            writer.add_scalar('Loss/val', val_loss, e)
            print(f'Loss: {val_loss}')
            writer.add_scalar('Metrics/acc', val_acc, e)
            print(f'Acc: {val_acc}')
            writer.add_scalar('Metrics/auc', val_auc, e)
            print(f'Auc: {val_auc}')
    




if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, default="train_results")
    parser.add_argument("--lr", type=float, default=5e-4, help="learning rate")
    parser.add_argument("--batch_size", type=int, default=1, help="batch size used for training and validation")
    parser.add_argument("--pdrop", type=float, default=0.5, help="Dropout probability used in LSTM layers")
    parser.add_argument("--combo_loss_scale", type=float, default=1, help="Scale factor for BCE in the combo loss")
    parser.add_argument("--num_layers", type=int, default=1, help="# of recurrent LSTM layers")
    parser.add_argument("--hidden_size", type=int, default=100, help="hidden size used in the LSTM model layers")
    parser.add_argument("--epochs", type=int, default=200, help="number of training epochs")
    parser.add_argument("--id", type=int, default=0, help="identifier for the current run")

    args = parser.parse_args()
    kwargs = vars(args)
    print(args)

    main(**kwargs)
