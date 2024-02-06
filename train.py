import torch
import torch.nn as nn
import torch.optim as optim
import torch.multiprocessing as mp
from torch.utils.tensorboard.writer import SummaryWriter
from datetime import datetime as dt
from tqdm import tqdm
import argparse
import numpy as np
import pandas as pd
import json
import random
import math
from pathlib import Path
from sklearn.metrics import roc_auc_score, accuracy_score
from utils.dataloader import *
from utils.metrics import *
from models import RobWSOccupancyNetwork
from typing import Optional
from timeit import default_timer as timer


def main(output_dir, lr, batch_size, pdrop, combo_loss_scale, num_workers,
         num_layers, hidden_size, epochs, id, save_model_path, import_model_path:str,
         debugging=False):
    POINTS_FACTOR = 8192 #2048
    datetime = dt.now().strftime('%Y-%m-%d_%H:%M:%S')
    writer = SummaryWriter(log_dir=f"{output_dir}/id_{id}/{POINTS_FACTOR}_{str(datetime)}/")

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

    # select a group of geometry
    #rob_list_same_geom = set(rob_group_w_geom['i_0.3_l_0.5_0.5']) & set(train_rob_list)
    rob_train = random.sample(train_rob_list, int(0.85*len(train_rob_list)))
    rob_val = list(set(train_rob_list) - set(rob_train))
    
    train_loader, embed_dim = get_dataloaders(batch_size=batch_size, data_dir=DATA_FOLDER / 'train',
                                   robot_list=rob_train, rob_dict=rob_dict, device=device,
                                   sample=True, num_samples=(POINTS_FACTOR, POINTS_FACTOR), 
                                   ignore_self_colli=True, num_workers=num_workers)
    
    val_loader, embed_dim = get_dataloaders(batch_size=batch_size, data_dir=DATA_FOLDER / 'train',
                                   robot_list=rob_val, rob_dict=rob_dict,device=device, seed=42, 
                                   weight_boundary=0.25, sample=True, 
                                   num_samples=(2*POINTS_FACTOR, 2*POINTS_FACTOR), 
                                   ignore_self_colli=True, num_workers=num_workers)
    

    lstm_config = {'embdddings_dim': embed_dim,
                   'lstm_hidden_size': hidden_size,
                   'lstm_num_layers': num_layers}
    ONet_confg = {'z_dim': 0,
                  'ONet_hidden_size': 256,
                  'ONet_n_block': 4
    }
    
    net = RobWSOccupancyNetwork(encoder_config=lstm_config, decoder_config=ONet_confg).to(device)

    if import_model_path != 'None':
        net.load_state_dict(torch.load(import_model_path))
    # TODO: improve the loss function later
    criterion = nn.BCELoss()
    sigmoid = nn.Sigmoid()


    # set optimizer
    optimizer = optim.Adam(net.parameters(), lr=lr)
    # optimizer = optim.Adamax(net.parameters(), lr=lr)
    # clip = 5.0  # gradient clipping

    # training loop
    # initialize lowest validation loss
    lowest_val_loss = math.inf
    best_acc = 0
    folder = Path(save_model_path) / f"{id}-{dt.now().strftime('%Y-%m-%d_%H:%M:%S')}"
    Path(folder).mkdir(parents=True, exist_ok=True)

    for e in range(epochs):
        #start_epoch = timer()
        print(f"--------- Epoch {e + 1} ----------")

        net.train()
        train_losses = []
        val_losses = []
        total_aucs = 0
        total_accs = 0
        total_recall = 0
        total_precision = 0

        print("---- TRAINING ----")
        #start_processor = timer()
        for i, (inputs, eef_pos, labels, lengths) in enumerate(tqdm(train_loader, desc="Training")):
            #end_processor = timer()
            #if i == 0:
                #print(f'it takes {end_processor-start_processor}s to arrange multiprocessing')
            net.zero_grad()
            outputs = net(eef_pos, inputs, lengths).logits
            train_loss = criterion(sigmoid(outputs), labels)
            train_losses.append(train_loss.item())

            train_loss.backward()
            optimizer.step()


        # log to tensorboard
        avg_train_loss = sum(train_losses) / len(train_losses)
        writer.add_scalar('Loss/train', avg_train_loss, e)
        print(f'Loss: {avg_train_loss}')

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
                    

        # validation loop
        print("--- VALIDATION ---")
        with torch.no_grad():
            net.eval()
            for inputs, eef_pos, labels, lengths in tqdm(val_loader, desc="Validation"):
                outputs = net(eef_pos, inputs, lengths)
                val_loss = criterion(sigmoid(outputs.logits), labels)
                val_losses.append(val_loss.item())
                outputs_bernoulli = outputs.sample().int().cpu().numpy()
                #val_auc = roc_auc_score(labels.cpu().numpy().flatten(), outputs_bernoulli.flatten())
                val_acc = accuracy_score(labels.cpu().numpy().flatten(), outputs_bernoulli.flatten())

                #total_aucs += val_auc
                total_accs += val_acc
                

            # log to tensorboard
            avg_val_loss = sum(val_losses) / len(val_losses)
            writer.add_scalar('Loss/val', avg_val_loss, e)
            print(f'Loss: {round(avg_val_loss, 4)}')
            #avg_auc = total_aucs / len(val_loader)
            #writer.add_scalar('Metrics/auc', avg_auc, e)
            #print(f'Auc: {round(avg_auc, 4)}')
            avg_acc = total_accs / len(val_loader)
            writer.add_scalar('Metrics/acc', avg_acc, e)
            print(f'Acc: {round(avg_acc, 4)}')
            

            # save the model with the lowest val loss
            if avg_val_loss < lowest_val_loss:
                lowest_val_loss = avg_val_loss
                torch.save(net.state_dict(), folder / "model_low_loss.pth")
            if avg_acc > best_acc:
                best_acc = avg_acc
                torch.save(net.state_dict(), folder / "model_high_acc.pth")
        #end_epoch = timer()

        #print(f'It takes {end_epoch-start_epoch}s to train one epoch with {num_workers} workers')




if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, default="runs/train_results")
    parser.add_argument("--lr", type=float, default=1e-3, help="learning rate")
    parser.add_argument("--batch_size", type=int, default=16, help="batch size used for training and validation")
    parser.add_argument("--pdrop", type=float, default=0, help="Dropout probability used in LSTM layers")
    parser.add_argument("--combo_loss_scale", type=float, default=1, help="Scale factor for BCE in the combo loss")
    parser.add_argument("--num_layers", type=int, default=1, help="# of recurrent LSTM layers")
    parser.add_argument("--hidden_size", type=int, default=768, help="hidden size used in the LSTM model layers")
    parser.add_argument("--epochs", type=int, default=2, help="number of training epochs")
    parser.add_argument("--id", type=str, default='full', help="identifier for the current run")
    parser.add_argument("--num_workers", type=int, default=16, help="# of processors for dataloading")
    parser.add_argument("--save_model_path", type=str, default="trained_models")
    parser.add_argument("--debugging", type=bool, default=False)
    parser.add_argument("--import_model_path", type=str, default='None')

    args = parser.parse_args()
    kwargs = vars(args)
    print(args)

    # Set up multiprocessing for dataloaders
    mp.set_start_method('spawn')

    main(**kwargs)
