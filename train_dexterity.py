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
import copy


def main(output_dir, lr, batch_size, epochs, num_workers, num_samples, 
         num_layers, hidden_size, onet_hidden_size, onet_n_block,
         id, save_model_path, import_model_path:str, pretrained=True, 
         debugging=False, early_stopping=True, early_stopping_threshold=15):
    datetime = dt.now().strftime('%Y-%m-%d_%H:%M:%S')
    writer = SummaryWriter(log_dir=f"{output_dir}/id_{id}/{num_samples}_{str(datetime)}/")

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
    with open(DATA_FOLDER/ 'train_robs_clean.json') as file:
        train_rob_list = json.load(file)
    with open(DATA_FOLDER / 'map_uuid_to_rob.json') as file:
        rob_dict = json.load(file)
    with open(DATA_FOLDER / 'small_ws.json') as file:
        robs_w_small_ws = json.load(file)
    
    # data split
    normal_rob = list(set(train_rob_list) - set(robs_w_small_ws))
    rob_train = random.sample(normal_rob, int(0.9*len(normal_rob)))
    rob_val = list(set(normal_rob) - set(rob_train))

    train_set = ModRobWSDexDataset(data_dir=DATA_FOLDER, robot_list=rob_train, mode='train', dex_type='manip_idx',
                                     rob_dict=rob_dict, sample=True, num_samples=num_samples, augument=2,
                                     ignore_self_colli=True, seed=321)
    val_set = ModRobWSDexDataset(data_dir=DATA_FOLDER, robot_list=rob_val, mode='train', dex_type='manip_idx',
                                   rob_dict=rob_dict, sample=False, ignore_self_colli=True)
    embed_dim = train_set[0][0].shape[1]
    
    train_loader = get_dataloaders(dataset=train_set, batch_size=batch_size, num_workers=num_workers)
    
    val_loader = get_dataloaders(dataset=val_set, batch_size=1, num_workers=4)
    

    lstm_config = {'embdddings_dim': embed_dim,
                   'lstm_hidden_size': hidden_size,
                   'lstm_num_layers': num_layers}
    ONet_confg = {'z_dim': 0,
                  'ONet_hidden_size': onet_hidden_size,
                  'ONet_n_block': onet_n_block
    }
    
    net = RobWSOccupancyNetwork(encoder_config=lstm_config, decoder_config=ONet_confg)

    # net.get_submodule('decoder.conv_out')
    if import_model_path != 'None':
        if pretrained:
            pretrained_lstm_config = {'embdddings_dim': embed_dim,
                                      'lstm_hidden_size': hidden_size,
                                      'lstm_num_layers': num_layers}
            pretrained_ONet_config = {'z_dim': 0,
                  'ONet_hidden_size': onet_hidden_size,
                  'ONet_n_block': onet_n_block-2 # one block one the top of the frozen rb network
            }
            pretrained_rb_net = RobWSOccupancyNetwork(encoder_config=pretrained_lstm_config, 
                                                      decoder_config=pretrained_ONet_config)
            pretrained_rb_net.load_state_dict(torch.load(import_model_path))
            # loading parameters for some layers and freeze them
            net.encoder = copy.deepcopy(pretrained_rb_net.encoder)
            for param in net.encoder.parameters():
                param.requires_grad = False
            net.decoder.conv_p = copy.deepcopy(pretrained_rb_net.decoder.conv_p)
            for param in net.decoder.conv_p.parameters():
                param.requires_grad = False
            for i in range(len(pretrained_rb_net.decoder.blocks)):
                net.decoder.blocks[i] = copy.deepcopy(pretrained_rb_net.decoder.blocks[i])
                for param in net.decoder.blocks[i].parameters():
                    param.requires_grad = False
        else:
            net.load_state_dict(torch.load(import_model_path))
    
    net.to(device)
    criterion = nn.SmoothL1Loss(beta=0.2)

    # set optimizer
    optimizer = optim.Adam(net.parameters(), lr=lr)
    # optimizer = optim.Adamax(net.parameters(), lr=lr)
    # clip = 5.0  # gradient clipping

    # training loop
    # initialize lowest validation loss
    lowest_val_loss = math.inf
    lowest_mape = math.inf
    early_stopping_counter = 0
    folder = Path(save_model_path) / f"{id}-{dt.now().strftime('%Y-%m-%d_%H:%M:%S')}"
    Path(folder).mkdir(parents=True, exist_ok=True)

    for e in range(epochs):
        #start_epoch = timer()
        print(f"--------- Epoch {e + 1} ----------")

        net.train()
        train_losses = []
        val_losses = []
        mapes = []

        print("---- TRAINING ----")
        for i, (inputs, eef_pos, labels, lengths) in enumerate(tqdm(train_loader, desc="Training")):
            net.zero_grad()
            inputs=inputs.to(device)
            eef_pos=eef_pos.to(device)
            labels = labels.to(device)
            outputs = net(eef_pos, inputs, lengths).logits
            train_loss = criterion(outputs, labels)
            train_losses.append(train_loss.item())

            train_loss.backward()
            optimizer.step()

        # log to tensorboard
        avg_train_loss = sum(train_losses) / len(train_losses)
        writer.add_scalar('Loss/train', avg_train_loss, e)
        print(f'Loss: {avg_train_loss}')

        if debugging:
            # Log gradients and weights for debugging
            for layer_name, param in net.named_parameters():
                if 'weight' in layer_name:
                    if param.requires_grad == True:
                        gradient = param.grad
                        if type(gradient) is None:
                            raise TypeError(f"The gradient of {layer_name} is a NoneType Object!")
                        writer.add_histogram(f'{layer_name}/weights', param.data, e)
                        writer.add_histogram(f'{layer_name}/gradients', param.grad, e)
                    
        # validation loop
        print("--- VALIDATION ---")
        with torch.no_grad():
            net.eval()
            for inputs, eef_pos, labels, lengths in tqdm(val_loader, desc="Validation"):
                inputs=inputs.to(device)
                eef_pos=eef_pos.to(device)
                labels = labels.to(device)
                outputs = net(eef_pos, inputs, lengths).logits
                val_loss = criterion(outputs, labels)
                val_losses.append(val_loss.item())
                outputs_np = outputs.cpu().numpy() 
                labels_np = labels.cpu().numpy()    
                soft_mape = compute_soft_mape(labels_np, outputs_np) 
                mapes.append(soft_mape)      

            # log to tensorboard
            avg_val_loss = sum(val_losses) / len(val_losses)
            writer.add_scalar('Loss/val', avg_val_loss, e)
            print(f'Loss: {round(avg_val_loss, 4)}')
            avg_mape = sum(mapes) / len(mapes)
            writer.add_scalar('Metric/MAPE', avg_mape, e)
            print(f'MAPE: {round(avg_mape, 4)}')
            
            # save the model with the lowest val loss
            if avg_val_loss < lowest_val_loss:
                lowest_val_loss = avg_val_loss
                torch.save(net.state_dict(), folder / "model_low_loss.pth")
                early_stopping_counter = 0
            else:
                early_stopping_counter += 1
            
            if avg_mape < lowest_mape:
                lowest_mape = avg_mape
                torch.save(net.state_dict(), folder / "model_low_mape.pth")
            
            if early_stopping:
                if early_stopping_counter == early_stopping_threshold:
                    print('Early Stopping')
                    break

        #end_epoch = timer()

        #print(f'It takes {end_epoch-start_epoch}s to train one epoch with {num_workers} workers')
    return folder


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, default="runs/manip_idx_clean")
    parser.add_argument("--lr", type=float, default=0.0025, help="learning rate")
    parser.add_argument("--batch_size", type=int, default=32, help="batch size used for training and validation")
    parser.add_argument("--num_layers", type=int, default=1, help="# of recurrent LSTM layers")
    parser.add_argument("--hidden_size", type=int, default=512, help="hidden size used in the LSTM model layers")
    #onet_hidden_size, onet_n_block, num_samples
    parser.add_argument("--onet_hidden_size", type=int, default=128, help="hidden size used in the occupancy network (decoder)")
    parser.add_argument("--onet_n_block", type=int, default=6, help="number of ResNet blocks in the occupancy network (decoder)")
    parser.add_argument("--epochs", type=int, default=75, help="number of training epochs")
    parser.add_argument("--id", type=str, default='manip_idx', help="identifier for the type of dataset")
    parser.add_argument("--num_workers", type=int, default=16, help="# of processors for dataloading")
    parser.add_argument("--num_samples", type=int, default=30000, help="# of sampled posi / nega points in WS")
    parser.add_argument("--save_model_path", type=str, default="trained_models")
    parser.add_argument("--debugging", type=bool, default=False)
    parser.add_argument("--pretrained", type=bool, default=True)
    parser.add_argument("--early_stopping", type=bool, default=True)
    parser.add_argument("--early_stopping_threshold", type=int, default=15)
    parser.add_argument("--import_model_path", type=str, 
                        default='trained_models/reachability-2024-03-28_20:25:31/model_high_auc.pth', 
                        #'trained_models/full-2024-03-22_01:04:52/model_low_loss.pth'
                        help='when no imported model, please enter None!')

    args = parser.parse_args()
    kwargs = vars(args)
    print(args)

    # Set up multiprocessing for dataloaders
    mp.set_start_method('spawn')

    save_folder = main(**kwargs)

    with open(save_folder / 'settings.json', 'w') as file:
        json.dump(kwargs, file)