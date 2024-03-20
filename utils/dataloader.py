import torch
#import pandas as pd
import pyarrow.parquet as pq
from torch.utils.data import DataLoader, Dataset
import numpy as np
from string import punctuation
from collections import Counter
from typing import Optional, Union
from timeit import default_timer as timer


class ModRobWSTrainDataset(Dataset):
    def __init__(self, data_dir, device, robot_list:Union[list,tuple], 
                 rob_dict:dict, sample:bool, num_samples:Optional[Union[list,tuple]]=None,
                 seed: Optional[int]=None, ignore_self_colli=True):
        # TODO: Add weight option for boundary later
        """
        num_samples[0]: num of positives to sample
        num_samples[1]: num of negatives to sample
        """
        self.data_dir = data_dir # dataset/only_o_j_3_6_DOF_v2
        self.device = device
        self.robot_list = robot_list
        self.ignore_self_colli = ignore_self_colli
        self.seed = seed
        self.robot_dict = rob_dict
        self.sample = sample
        if sample:
            self.num_selected_pos = num_samples[0]
            self.num_selected_neg = num_samples[1]

    def __len__(self):
        return len(self.robot_list)

    def __getitem__(self, item):
        # TODO: add processing of manip index
        input_name = self.data_dir / 'train' / f'input_embeddings_{self.robot_list[item]}.npy'
        df_name = self.data_dir / 'train_postprocessed' / f'ws_df_{self.robot_list[item]}.parquet'
        unrb_name = self.data_dir / 'train_postprocessed' / f'unrb_df_{self.robot_list[item]}.parquet'

        inputs = np.load(input_name, allow_pickle=True)
        ws_pq_file = pq.ParquetFile(df_name)
        cartesian_pos = ws_pq_file.read(columns=['cartesian_pos',]).to_pandas()
        unrb_pq_file = pq.ParquetFile(unrb_name)
        unrb = unrb_pq_file.read(columns=['positions', 'FN']).to_pandas()
        ws = np.stack(cartesian_pos['cartesian_pos'])
        unrb = np.stack(unrb['positions'][unrb['FN']==False])
        num_pos = ws.shape[0]
        num_neg = unrb.shape[0]

        if not self.ignore_self_colli:
            self_colli = ws_pq_file.read(columns=['self_colli',]).to_pandas()
            cartesian_pos=cartesian_pos[self_colli==0]


        if self.sample: 
            np.random.seed(self.seed)
            try:
                pos_ind = np.random.choice(num_pos, size=self.num_selected_pos, replace=False)
                pos_samples = ws[pos_ind]
                neg_ind = np.random.choice(num_neg, size=self.num_selected_neg, replace=False)
                neg_samples = unrb[neg_ind]
            except ValueError: # very few positive samples
                pos_samples = ws
                neg_ind = np.random.choice(num_neg, 
                                        size=self.num_selected_pos+self.num_selected_neg-num_pos, 
                                        replace=False)
                neg_samples = unrb[neg_ind]
        else:
            pos_samples = ws
            neg_samples = unrb

        samples_posi = np.concatenate((pos_samples, neg_samples), axis=0)
        samples_w_labels = np.concatenate((samples_posi, np.zeros((samples_posi.shape[0], 1))), axis=1)
        samples_w_labels[:pos_samples.shape[0], -1]=1
        
        # shuffle the points to ensure the randomness of the labels 
        np.random.shuffle(samples_w_labels)
        pos = samples_w_labels[:, :-1]
        labels = samples_w_labels[:, -1]

        inputs = torch.from_numpy(inputs.astype('float32')).to(self.device)
        pos = torch.from_numpy(pos.astype('float32')).to(self.device)
        labels = torch.from_numpy(labels.astype('float32')).to(self.device)
        rob_configs = self.robot_dict[self.robot_list[item]]

        return inputs, pos, labels, rob_configs 


class ModRobWSDatasetOri(Dataset):
    def __init__(self, data_dir, device, robot_list:Union[list,tuple], rob_dict:dict, 
                 sample:bool, num_samples:Optional[Union[list,tuple]], weight_boundary:Optional[float]=None,
                 seed: Optional[int]=None, ignore_self_colli=True):
        """
        num_samples[0]: num of positives to sample
        num_samples[1]: num of negatives to sample
        """
        self.data_dir = data_dir
        self.device = device
        self.robot_list = robot_list
        self.ignore_self_colli = ignore_self_colli
        self.sample = sample
        self.num_samples = num_samples
        self.seed = seed
        self.weight_boundary = weight_boundary
        self.robot_dict = rob_dict

    def __len__(self):
        return len(self.robot_list)

    def __getitem__(self, item):
        # TODO: add processing of manip index
        try:
            input_name = self.data_dir / f'input_embeddings_{self.robot_list[item]}.npy'
            df_name = self.data_dir / f'rob_df_{self.robot_list[item]}.parquet'
            unrb_name = self.data_dir / f'unreachable_points_{self.robot_list[item]}.npz'

            inputs = np.load(input_name, allow_pickle=True)
            pq_file = pq.ParquetFile(df_name)
            cartesian_pos = pq_file.read(columns=['cartesian_pos',]).to_pandas()
            unrb = np.load(unrb_name, allow_pickle=True)
            unrb = unrb['arr_0']
            ws = np.stack(cartesian_pos['cartesian_pos'])
            
        except FileNotFoundError: # post-processed data, self.data_dir = 'only_o_j_3_6_DOF_v2'
            input_name = self.data_dir / 'train' / f'input_embeddings_{self.robot_list[item]}.npy'
            ws_name = self.data_dir / 'train_postprocessed' /f'rob_ws_{self.robot_list[item]}.npz'
            unrb_name = self.data_dir / 'train_postprocessed' /f'unrb_{self.robot_list[item]}.npz'
            
            unrb = np.load(unrb_name, allow_pickle=True)
            unrb = unrb['arr']
            inputs = np.load(input_name, allow_pickle=True)
            ws = np.load(ws_name, allow_pickle=True)
            ws = ws['arr']
        
        num_pos_all = ws.shape[0]

        if not self.ignore_self_colli:
            self_colli = pq_file.read(columns=['self_colli',]).to_pandas()
            cartesian_pos=cartesian_pos[self_colli==0]

        if self.sample:
            np.random.seed(self.seed)
            num_pos_boundary = int(self.num_samples[0] * self.weight_boundary)
            num_pos = self.num_samples[0] - num_pos_boundary
            num_neg_boundary = int(self.num_samples[1] * self.weight_boundary)
            num_neg = self.num_samples[1] - num_neg_boundary
            try:
                pos_boundary_name = self.data_dir / f'pos_boundary_{self.robot_list[item]}.npz'
                pos_boundary = np.load(pos_boundary_name, allow_pickle=True)
                pos_boundary = pos_boundary['arr']
                neg_boundary_name = self.data_dir / f'neg_boundary_{self.robot_list[item]}.npz'
                neg_boundary = np.load(neg_boundary_name, allow_pickle=True)
                neg_boundary = neg_boundary['arr']
            except FileNotFoundError:
                pos_boundary_name = self.data_dir/ 'train' / f'pos_boundary_{self.robot_list[item]}.npz'
                pos_boundary = np.load(pos_boundary_name, allow_pickle=True)
                pos_boundary = pos_boundary['arr']
                neg_boundary_name = self.data_dir / 'train' / f'neg_boundary_{self.robot_list[item]}.npz'
                neg_boundary = np.load(neg_boundary_name, allow_pickle=True)
                neg_boundary = neg_boundary['arr']
            num_total = self.num_samples[0] + self.num_samples[1]
            
            try:
                pos_ind_normal = np.random.choice(num_pos_all, size=num_pos, replace=False)
                pos_samples_normal = ws[pos_ind_normal]
                pos_ind_boundary = np.random.choice(pos_boundary.shape[0], size=num_pos_boundary, replace=False)
                pos_samples_boundary = pos_boundary[pos_ind_boundary]
                pos_samples = np.concatenate((pos_samples_normal, pos_samples_boundary), axis=0)
            except ValueError: # very few boundary points
                pos_samples_boundary = pos_boundary
                pos_ind_normal = np.random.choice(num_pos_all, replace=False, 
                                                  size=(self.num_samples[0]-pos_boundary.shape[0]))
                pos_samples_normal = ws[pos_ind_normal]
                pos_samples = np.concatenate((pos_samples_normal, pos_samples_boundary), axis=0)

            try:
                neg_ind_normal = np.random.choice(unrb.shape[0], size=num_neg, replace=False)
                neg_samples_normal = unrb[neg_ind_normal]
                neg_ind_boundary = np.random.choice(neg_boundary.shape[0], size=num_neg_boundary, replace=False)
                neg_samples_boundary = neg_boundary[neg_ind_boundary]
                neg_samples = np.concatenate((neg_samples_normal, neg_samples_boundary), axis=0)
            except ValueError: # very few boundary points
                try:
                    neg_samples_boundary = neg_boundary
                    neg_ind_normal = np.random.choice(unrb.shape[0], replace=False,
                                                    size=(self.num_samples[1]-neg_boundary.shape[0]))
                    neg_samples_normal = unrb[neg_ind_normal]
                    neg_samples = np.concatenate((neg_samples_normal, neg_samples_boundary), axis=0)
                except ValueError: # few negative points
                    neg_samples = unrb
                    pos_ind = np.random.choice(num_pos_all, size=(num_total-unrb.shape[0]), replace=False)
                    pos_samples = ws[pos_ind]


            
            samples_posi = np.concatenate((pos_samples, neg_samples), axis=0)
            samples_w_labels = np.concatenate((samples_posi, np.zeros((samples_posi.shape[0], 1))), axis=1)
            samples_w_labels[:pos_samples.shape[0], -1]=1
        
        else:
            pos_points_pos = ws
            neg_points_pos = unrb
            samples_pos = np.concatenate((pos_points_pos, neg_points_pos), axis=0)
            samples_w_labels = np.concatenate((samples_pos, np.zeros((samples_pos.shape[0], 1))), axis=1)
            samples_w_labels[:num_pos_all, -1]=1
        
        # shuffle the points to ensure the randomness of the labels 
        np.random.shuffle(samples_w_labels)
        pos = samples_w_labels[:, :-1]
        labels = samples_w_labels[:, -1]

        inputs = torch.from_numpy(inputs.astype('float32')).to(self.device)
        pos = torch.from_numpy(pos.astype('float32')).to(self.device)
        labels = torch.from_numpy(labels.astype('float32')).to(self.device)
        rob_configs = self.robot_dict[self.robot_list[item]]

        return inputs, pos, labels, rob_configs 


def custom_collate_fn(batch):
    # Pad the variable-sized inputs to the maximum length in the batch
    max_length = max([embedd.size(0) for embedd, _, _, _ in batch])
    padded_inputs = []
    labels = []
    lengths = []
    eef_pos = []
    for input, pos, label, _ in batch:
        length = input.size(0)
        padded_input = torch.nn.functional.pad(input, (0, 0, 0, max_length - input.size(0)))
        padded_inputs.append(padded_input)
        eef_pos.append(pos)
        labels.append(label)
        lengths.append(length)

    padded_inputs = torch.stack(padded_inputs)
    eef_pos = torch.stack(eef_pos)
    labels = torch.stack(labels)
    lengths = torch.tensor(lengths)

    return padded_inputs, eef_pos, labels, lengths


def get_dataloaders(dataset, batch_size, num_workers=1):

    #data = ModRobWSDataset(data_dir=data_dir, device=device, robot_list=robot_list, rob_dict=rob_dict,
    #                       sample=sample, weight_boundary=weight_boundary,
                           #num_samples=num_samples, ignore_self_colli=ignore_self_colli, seed=seed)
    #embed_dim = data[0][0].size(1)

    # get dataloaders
    dataloader = DataLoader(dataset, shuffle=True, batch_size=batch_size, collate_fn=custom_collate_fn,
                              num_workers=num_workers, persistent_workers=True)
    
    return dataloader #, embed_dim