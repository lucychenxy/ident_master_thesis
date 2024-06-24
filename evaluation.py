import torch
import torch.nn as nn
import torch.multiprocessing as mp
from tqdm import tqdm
import argparse
import numpy as np
import json
from pathlib import Path
from sklearn.metrics import roc_auc_score, accuracy_score, r2_score
from utils.dataloader import *
from utils.metrics import *
from models import RobWSOccupancyNetwork
from timeit import default_timer as timer
import copy


def inference_single_sample_rb(device, net, inputs, pos, bernoulli=False, binarize=True, threshold=0.5):
    net.eval()
    sigmoid = nn.Sigmoid() 
    inputs = torch.from_numpy(inputs.astype('float32')).to(device)
    pos = torch.from_numpy(pos.astype('float32')).to(device)
    length = torch.tensor([inputs.size(0)])
    outputs = net(pos.unsqueeze(0), inputs.unsqueeze(0), length)
    with torch.no_grad():
        if binarize:
            if not bernoulli:
                logits = outputs.logits
                preds = sigmoid(logits).cpu().detach().numpy().flatten()
                preds[preds>=threshold]=1
                preds[preds<threshold]=0
            else:
                preds = outputs.sample().int().cpu().numpy().flatten()
        else:
            logits = outputs.logits
            preds = sigmoid(logits).cpu().detach().numpy().flatten()

    return preds


def inference_single_sample_dex(device, net, inputs, pos):
    net.eval()
    inputs = torch.from_numpy(inputs.astype('float32')).to(device)
    pos = torch.from_numpy(pos.astype('float32')).to(device)
    length = torch.tensor([inputs.size(0)])
    with torch.no_grad():
        outputs = net(pos.unsqueeze(0), inputs.unsqueeze(0), length)
        preds = outputs.logits.cpu().numpy().flatten()

    return preds


def main(mode, num_layers, hidden_size, onet_hidden_size, onet_n_block,
         model_folder:str):
    # get device info
    is_cuda = torch.cuda.is_available()
    if is_cuda:
        device = torch.device("cuda")
        print("GPU is available")
    else:
        device = torch.device("cpu")
        print("GPU not available, CPU used")
    #device = torch.device("cpu")

    # load data
    DATA_FOLDER = Path(__file__).parent / 'dataset' / 'only_o_j_3_6_DOF_v2' 
    with open(DATA_FOLDER/ 'test_robs_clean.json') as file:
        test_robs = json.load(file)
    with open(DATA_FOLDER / 'map_uuid_to_rob.json') as file:
        rob_dict = json.load(file)
    with open(DATA_FOLDER / 'map_n_joints_to_robs.json') as file:
        rob_group_w_n_j = json.load(file)

    rob_lists_joint = [
        sorted(list(set(test_robs) & set(rob_group_w_n_j['3 DOF']))),
        sorted(list(set(test_robs) & set(rob_group_w_n_j['4 DOF']))),
        sorted(list(set(test_robs) & set(rob_group_w_n_j['5 DOF']))),
        sorted(list(set(test_robs) & set(rob_group_w_n_j['6 DOF'])))
        ]
    datasets_joints = {}

    if mode=='reachability':
        for i, rob_list in enumerate(rob_lists_joint):
            dataset = ModRobWSRBDataset(data_dir=DATA_FOLDER, device=device, robot_list=rob_list, mode='test',
                                        rob_dict=rob_dict, sample=False, ignore_self_colli=True)
            datasets_joints[i+3] = dataset

    if mode == 'manip_idx':
        for i, rob_list in enumerate(rob_lists_joint):
            dataset = ModRobWSDexDataset(data_dir=DATA_FOLDER, robot_list=rob_list, mode='test', dex_type='manip_idx',
                                         rob_dict=rob_dict, sample=False, ignore_self_colli=True)
            datasets_joints[i+3] = dataset  

    embed_dim = 7  
    lstm_config = {'embdddings_dim': embed_dim,
                   'lstm_hidden_size': hidden_size,
                   'lstm_num_layers': num_layers}
    ONet_confg = {'z_dim': 0,
                  'ONet_hidden_size': onet_hidden_size,
                  'ONet_n_block': onet_n_block
    }
    net = RobWSOccupancyNetwork(encoder_config=lstm_config, decoder_config=ONet_confg).to(device)
    net.load_state_dict(torch.load(Path(model_folder) / 'model.pth'))
    sigmoid = nn.Sigmoid()

    preds = {}
    for n_joint, subdataset in datasets_joints.items():
        net.eval()
        dataloader = get_dataloaders(dataset=subdataset, batch_size=1, num_workers=2, shuffle=False)
        pred_label_tuples = []

        with torch.no_grad():
            for inputs, eef_pos, labels, lengths in tqdm(dataloader, desc=f"Test on robots with {n_joint} joints"):
                inputs = inputs.to(device)
                eef_pos = eef_pos.to(device)
                labels = labels.to(device)
                outputs = net(eef_pos, inputs, lengths).logits
                if mode=='reachability':
                    pred_numpy = sigmoid(outputs).cpu().numpy()
                else:
                    pred_numpy = outputs.cpu().numpy()
                labels_numpy = labels.cpu().numpy()

                pred_label_tuples.append((pred_numpy, labels_numpy))

        preds[n_joint] = pred_label_tuples

    results = {}
    if mode == 'reachability':
        thresholds = np.round(np.arange(0.1, 1, 0.1), 2)
        for n_joint, result_tuples in preds.items():
            results[n_joint] = {
                'aucs':[],
                'accs':{},
                'ious':{},
                'precisions':{},
                'recalls': {}
            }
            for threshold in thresholds:
                results[n_joint]['accs'][threshold] = []
                results[n_joint]['ious'][threshold] = []
                results[n_joint]['precisions'][threshold] = []
                results[n_joint]['recalls'][threshold] = []
            for (pred_ori, label) in result_tuples:
                auc = roc_auc_score(np.squeeze(label), np.squeeze(pred_ori))
                results[n_joint]['aucs'].append(auc)
                for threshold in thresholds:
                    pred = copy.deepcopy(pred_ori)
                    pred[pred>threshold] = 1
                    pred[pred<=threshold] = 0
                    acc = accuracy_score(np.squeeze(label), np.squeeze(pred))
                    results[n_joint]['accs'][threshold].append(acc)
                    recall = compute_pos_recall(label.flatten(), pred.flatten())
                    results[n_joint]['recalls'][threshold].append(recall)
                    precision = compute_precision(label.flatten(), pred.flatten())
                    results[n_joint]['precisions'][threshold].append(precision)
                    iou = compute_IoU(label.flatten(), pred.flatten())
                    results[n_joint]['ious'][threshold].append(iou)
    
    if mode == 'manip_idx':
        for n_joint, result_tuples in preds.items():
            results[n_joint] = []
            for (pred_ori, label) in result_tuples:
                r2 = r2_score(label.flatten(), pred_ori.flatten())
                results[n_joint].append(r2)

    return results


if __name__ == '__main__':
    model_folder_path = 'final_models/manip_idx'
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="manip_idx", help="# The problem to solve") # manip_idx
    parser.add_argument("--num_layers", type=int, default=1, help="# of recurrent LSTM layers")
    parser.add_argument("--hidden_size", type=int, default=512, help="hidden size used in the LSTM model layers")
    parser.add_argument("--onet_hidden_size", type=int, default=128, help="hidden size used in the occupancy network (decoder)")
    parser.add_argument("--onet_n_block", type=int, default=5, help="number of ResNet blocks in the occupancy network (decoder)")
    parser.add_argument("--model_folder", type=str, default=model_folder_path)

    args = parser.parse_args()
    kwargs = vars(args)
    print(args)

    # Set up multiprocessing for dataloaders
    mp.set_start_method('spawn')

    results = main(**kwargs)
    with open(Path(kwargs['model_folder']) / 'results.json', 'w') as file:
        json.dump(results, file)