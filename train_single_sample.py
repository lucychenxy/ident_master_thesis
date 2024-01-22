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
#from data_generation.RobotsGen.parameterized_modules import assembly_encoding_from_parameterized
#from data_generation.Studies.generate_sample_robs import get_db
from utils.dataloader import *
from models import RobWSOccupancyNetwork
from data_generation.Studies.display_ws_funcs import displayPoints


def main(output_dir, lr, batch_size, pdrop, combo_loss_scale, 
         num_layers, hidden_size, epochs, id, debugging=False):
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


    # load data
    DATA_FOLDER = Path(__file__).parent / 'dataset' / 'only_o_j_3_6_DOF_v2' 
    with open(DATA_FOLDER/ 'train_robs.json') as file:
        train_rob_list = json.load(file)
    
    with open(DATA_FOLDER / 'map_uuid_to_rob.json') as file:
        rob_dict = json.load(file)
    with open(DATA_FOLDER / 'map_geom_to_robs.json') as file:
        rob_group_w_geom = json.load(file)
    
    train_loader, embed_dim = get_dataloaders(batch_size=1, data_dir=DATA_FOLDER / 'train',
                                   robot_list=train_rob_list[:2], device=device,
                                   sample=True, num_samples=(POINTS_FACTOR, POINTS_FACTOR), 
                                   ignore_self_colli=True)
    

    lstm_config = {'embdddings_dim': embed_dim,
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
        train_losses = []
        val_losses = []
        total_epoch_recalls = 0
        total_epoch_precisions = 0

        print("---- TRAINING ----")
        for inputs, eef_pos, labels, lengths in tqdm(train_loader, desc="Training"):
            net.zero_grad()
            inputs, eef_pos, labels = inputs.to(device), eef_pos.to(device), labels.to(device)
            

            outputs = net(eef_pos, inputs, lengths).logits
            train_loss = criterion(sigmoid(outputs), labels)
            train_losses.append(train_loss.item())

            train_loss.backward()
            optimizer.step()


        # log to tensorboard
        avg_train_loss = sum(train_losses) / len(train_losses)
        writer.add_scalar('Loss/train', avg_train_loss, e)
        print(f'Loss: {train_loss}')

        if debugging:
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
