import torch
#import pandas as pd
import pyarrow.parquet as pq
from torch.utils.data import DataLoader, Dataset
import numpy as np
from string import punctuation
from collections import Counter
from typing import Optional, Union
from timeit import default_timer as timer


class ModRobWSDataset(Dataset):
    def __init__(self, data_dir, device, robot_list:Union[list,tuple], #rob_dict, 
                 sample:bool, num_samples:Optional[Union[list,tuple]], 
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

    def __len__(self):
        return len(self.robot_list)

    def __getitem__(self, item):
        # TODO: add processing of manip index
        input_name = self.data_dir / f'input_embeddings_{self.robot_list[item]}.npy'
        df_name = self.data_dir / f'rob_df_{self.robot_list[item]}.parquet'
        unrb_name = self.data_dir / f'unreachable_points_{self.robot_list[item]}.npz'

        inputs = np.load(input_name, allow_pickle=True)
        pq_file = pq.ParquetFile(df_name)
        cartesian_pos = pq_file.read(columns=['cartesian_pos',]).to_pandas()
        unrb = np.load(unrb_name, allow_pickle=True)
        unrb = unrb['arr_0']

        if not self.ignore_self_colli:
            self_colli = pq_file.read(columns=['self_colli',]).to_pandas()
            cartesian_pos=cartesian_pos[self_colli==0]

        if self.sample:
            np.random.seed(self.seed)
            try:
                pos_ind = np.random.choice(cartesian_pos.shape[0], size=self.num_samples[0], replace=False)
                pos_points_pos = np.stack(cartesian_pos['cartesian_pos'])[pos_ind]
                neg_ind = np.random.choice(unrb.shape[0], size=self.num_samples[1], replace=False)
                neg_points_pos = unrb[neg_ind]
            except ValueError: # if the sampling number is out of the range
                print(f'ERROR: There are {cartesian_pos.shape[0]} positives and {unrb.shape[0]} \
                      negatives in the database, but supposed to sample {self.num_samples[0]} positives \
                      and {self.num_samples[1]} negatives. Please change the sampling factor.')
                exit(0)
            
            samples_pos = np.concatenate((pos_points_pos, neg_points_pos), axis=0)
            samples_w_labels = np.concatenate((samples_pos, np.zeros((samples_pos.shape[0], 1))), axis=1)
            samples_w_labels[:self.num_samples[0], -1]=1
        
        else:
            pos_points_pos = np.stack(cartesian_pos['cartesian_pos'])
            neg_points_pos = unrb
            samples_pos = np.concatenate((pos_points_pos, neg_points_pos), axis=0)
            samples_w_labels = np.concatenate((samples_pos, np.zeros((samples_pos.shape[0], 1))), axis=1)
            samples_w_labels[:cartesian_pos.shape[0], -1]=1
        
        # shuffle the points to ensure the randomness of the labels 
        np.random.shuffle(samples_w_labels)
        pos = samples_w_labels[:, :-1]
        labels = samples_w_labels[:, -1]

        inputs = torch.from_numpy(inputs.astype('float32')).to(self.device)
        pos = torch.from_numpy(pos.astype('float32')).to(self.device)
        labels = torch.from_numpy(labels.astype('float32')).to(self.device)

        return inputs, pos, labels #, assembly['moduleOrder']


def custom_collate_fn(batch):
    # Pad the variable-sized inputs to the maximum length in the batch
    max_length = max([embedd.size(0) for embedd, _, _ in batch])
    padded_inputs = []
    labels = []
    lengths = []
    eef_pos = []
    for input, pos, label in batch:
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


def get_dataloaders(batch_size, data_dir, robot_list, device, sample:bool, 
                    num_samples:Optional[Union[list,tuple]], 
                    ignore_self_colli:Optional[bool], seed=None, num_workers=1):

    data = ModRobWSDataset(data_dir=data_dir, device=device, robot_list=robot_list, sample=sample, 
                           num_samples=num_samples, ignore_self_colli=ignore_self_colli, seed=seed)
    embed_dim = data[0][0].size(1)

    # get dataloaders
    dataloader = DataLoader(data, shuffle=True, batch_size=batch_size, collate_fn=custom_collate_fn,
                              num_workers=num_workers)
    
    return dataloader, embed_dim