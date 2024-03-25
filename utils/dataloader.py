import torch
import pandas as pd
import pyarrow.parquet as pq
from torch.utils.data import DataLoader, Dataset
import numpy as np
from string import punctuation
from collections import Counter
from typing import Optional, Union
from timeit import default_timer as timer


@staticmethod
def sampling_for_rb(ws_carte_pos, ws_boundary_idx, 
                    unrb_pos, unrb_boundary_idx, num_samples, 
                    boundary_weight, seed):
    if boundary_weight is None:
        boundary_weight = 0
    num_selected_boundary_p = int(num_samples * boundary_weight)

    # select positive boundary points
    pos_boundaries = ws_carte_pos[ws_boundary_idx!='False']
    #num_pos_boundary = pos_boundaries.shape[0]
    num_selected_pos_boundary = int(num_selected_boundary_p / 2)
    try:
        selected_pos_boundaries = pos_boundaries.sample(n=num_selected_pos_boundary, 
                                                        replace=False,
                                                        random_state=seed)
    except ValueError: # too few positive boundary points
        selected_pos_boundaries = pos_boundaries

    # select negative boundary points
    num_selected_neg_boundary = num_selected_boundary_p - selected_pos_boundaries.shape[0]
    neg_boundaries = unrb_pos[unrb_boundary_idx!='False']
    #num_neg_boundary = neg_boundaries.shape[0]
    try:
        #selected_ind = np.random.choice(a=num_neg_boundary, 
                                        #size=num_selected_neg_boundary,
                                        #replace=False)
        selected_neg_boundaries = neg_boundaries.sample(n=num_selected_neg_boundary, 
                                                        replace=False,
                                                        random_state=seed)
    except ValueError: # too few negative boundary points
        selected_neg_boundaries = neg_boundaries

    # select points from all the candidates in the pool
    num_selected_whole = num_samples - \
        selected_pos_boundaries.shape[0] - selected_neg_boundaries.shape[0]
    # select positive interior points
    num_selected_pos_whole = int(num_selected_whole / 2)
    #pos_all_p = ws_carte_pos#[ws_boundary_idx=='False']
    #num_pos_interior = pos_interior_p.shape[0]
    try:
        #selected_ind = np.random.choice(a=num_pos_interior, 
                                        #size=num_selected_pos_interior, 
                                        #replace=False)
        selected_pos_from_all_p = ws_carte_pos.sample(n=num_selected_pos_whole, 
                                                      replace=False,
                                                      random_state=seed)
    except ValueError:
        selected_pos_from_all_p = ws_carte_pos
            
    num_selected_neg_whole = num_selected_whole - selected_pos_from_all_p.shape[0]
    #neg_interior_p = unrb_pos#[unrb_df['boundary']=='False']
    #num_neg_interior = neg_interior_p.shape[0]
    try:
        #selected_ind = np.random.choice(a=num_neg_interior, 
                                        #size=num_selected_neg_interior, 
                                        #replace=False)
        selected_neg_from_all_p = unrb_pos.sample(n=num_selected_neg_whole, 
                                                  replace=False,
                                                  random_state=seed)
        selected_added_pos = pd.Series()
        selected_added_neg = pd.Series()
    except ValueError: # normally happens on small dataset
        try:
            selected_neg_from_all_p = unrb_pos
            num_added_pos = num_selected_neg_whole - selected_neg_from_all_p.shape[0]
            #selected_ind = np.random.choice(a=ws_carte_pos.shape[0], 
                                            #size=num_added_p, 
                                            #replace=False)
            selected_added_pos = ws_carte_pos.sample(n=num_added_pos, 
                                                     replace=False,
                                                     random_state=seed)
            selected_added_neg = pd.Series()
        except ValueError:
            selected_added_pos = ws_carte_pos
            num_added_neg = num_added_pos - ws_carte_pos.shape[0]
            selected_added_neg = unrb_pos.sample(n=num_added_neg, 
                                                 replace=False,
                                                 random_state=seed)

    pos_samples = pd.concat((selected_pos_boundaries, 
                             selected_pos_from_all_p, 
                             selected_added_pos), 
                             axis=0)
    neg_samples = pd.concat((selected_neg_boundaries, 
                             selected_neg_from_all_p, 
                             selected_added_neg), axis=0)
    assert((pos_samples.shape[0]+neg_samples.shape[0])==num_samples)

    pos_samples = np.stack(pos_samples)
    neg_samples = np.stack(neg_samples)
    samples_posi = np.concatenate((pos_samples, neg_samples), axis=0)
    samples_w_labels = np.concatenate((samples_posi, np.zeros((samples_posi.shape[0], 1))), axis=1)
    samples_w_labels[:pos_samples.shape[0], -1]=1
            
    # shuffle the points to ensure the randomness of the labels 
    np.random.shuffle(samples_w_labels)
    pos = samples_w_labels[:, :-1]
    labels = samples_w_labels[:, -1]

    return pos, labels

@staticmethod
def sampling_for_dex(samples:pd.DataFrame, num_samples, threshold, seed):
    """
    samples: a pandas dataframe that contains cartesian positions and dex indices
    """
    samples_high_dex = samples[samples['dex_indices']>threshold]
    samples_low_dex = samples[samples['dex_indices']<=threshold]

    # select points with high indices
    num_expected_high_dex = int(num_samples / 2)
    num_expected_low_dex = num_samples - num_expected_high_dex
    try:
        selected_high_dex = samples_high_dex.sample(n=num_expected_high_dex, random_state=seed)
    except ValueError: # too few high dex points
        selected_high_dex = samples_high_dex

    # select points with low indices
    try:
        selected_low_dex = samples_low_dex.sample(n=num_expected_low_dex, random_state=seed)
    except ValueError: # too few high dex points
        selected_low_dex = samples_low_dex

    try:
        assert((selected_high_dex.shape[0]+selected_low_dex.shape[0])==num_samples)
        added_samples = pd.DataFrame()
    except AssertionError:
        num_added_samples = num_samples - (selected_high_dex.shape[0]+selected_low_dex.shape[0])
        added_samples = samples.sample(n=num_added_samples, random_state=seed)
    
    selected_samples = pd.concat((selected_high_dex, selected_low_dex, added_samples))
    # shuffle
    selected_samples = selected_samples.sample(frac=1, random_state=seed)

    return selected_samples


class ModRobWSRBDataset(Dataset):
    def __init__(self, data_dir, device, mode:str, robot_list:Union[list,tuple], 
                 rob_dict:dict, sample:bool, num_samples:Optional[int]=None, 
                 augment:Optional[int]=None, boundary_weight: Optional[float]=0.5, 
                 seed: Optional[int]=None, ignore_self_colli=True):
        self.data_dir = data_dir # dataset/only_o_j_3_6_DOF_v2
        self.device = device
        self.robot_list = robot_list
        self.ignore_self_colli = ignore_self_colli
        self.seed = seed
        self.robot_dict = rob_dict
        self.sample = sample
        self.mode = mode
        if sample:
            self.num_samples = num_samples
            self.boundary_weight = boundary_weight
            self.augment = augment

    def __len__(self):
        return len(self.robot_list)

    def __getitem__(self, item):
        input_name = self.data_dir / f'{self.mode}' / f'input_embeddings_{self.robot_list[item]}.npy'
        df_name = self.data_dir / f'{self.mode}_postprocessed' / f'ws_df_{self.robot_list[item]}.parquet'
        unrb_name = self.data_dir / f'{self.mode}_postprocessed' / f'unrb_df_{self.robot_list[item]}.parquet'

        inputs = np.load(input_name, allow_pickle=True)
        ws_pq_file = pq.ParquetFile(df_name)
        ws_info_df = ws_pq_file.read(columns=['cartesian_pos', 'boundary']).to_pandas()
        unrb_pq_file = pq.ParquetFile(unrb_name)
        unrb_df = unrb_pq_file.read(columns=['positions', 'FN', 'boundary']).to_pandas()
        ws_carte_pos = ws_info_df['cartesian_pos']
        unrb = unrb_df['positions'][unrb_df['FN']==False]

        if not self.ignore_self_colli:
            self_colli = ws_pq_file.read(columns=['self_colli',]).to_pandas()
            ws_info_df=ws_info_df[self_colli==0]

        if self.sample: 
            if self.sample: 
                if self.augment is None: # No augmentation
                    pos, labels = sampling_for_rb(ws_carte_pos=ws_carte_pos,
                                    ws_boundary_idx=ws_info_df['boundary'],
                                    unrb_pos=unrb,
                                    unrb_boundary_idx=unrb_df['boundary'][unrb_df['FN']==False],
                                    num_samples=self.num_samples,
                                    boundary_weight=self.boundary_weight,
                                    seed=self.seed
                                    )
                else:
                    np.random.seed(self.seed)
                    seeds = np.random.randint(1, 1000, size=self.augment)
                    pos = []
                    labels = []
                    for seed in seeds:
                        indiv_pos, indiv_labels = sampling_for_rb(ws_carte_pos=ws_carte_pos,
                                    ws_boundary_idx=ws_info_df['boundary'],
                                    unrb_pos=unrb,
                                    unrb_boundary_idx=unrb_df['boundary'][unrb_df['FN']==False],
                                    um_samples=self.num_samples,
                                    boundary_weight=self.boundary_weight,
                                    seed=seed
                                    )
                        pos.append(indiv_pos)
                        labels.append(indiv_labels)
            
        else:
            pos_samples = ws_carte_pos
            neg_samples = unrb

            pos_samples = np.stack(pos_samples)
            neg_samples = np.stack(neg_samples)
            samples_posi = np.concatenate((pos_samples, neg_samples), axis=0)
            samples_w_labels = np.concatenate((samples_posi, 
                                               np.zeros((samples_posi.shape[0], 1))), 
                                               axis=1)
            samples_w_labels[:pos_samples.shape[0], -1]=1
            
            # shuffle the points to ensure the randomness of the labels 
            np.random.shuffle(samples_w_labels)
            pos = samples_w_labels[:, :-1]
            labels = samples_w_labels[:, -1]

        #inputs = torch.from_numpy(inputs.astype('float32')).to(self.device)
        #pos = torch.from_numpy(pos.astype('float32')).to(self.device)
        #labels = torch.from_numpy(labels.astype('float32')).to(self.device)
        rob_configs = self.robot_dict[self.robot_list[item]]

        return inputs, pos, labels, rob_configs 


class ModRobWSDexDataset(Dataset):
    def __init__(self, data_dir, mode:str, dex_type:str, robot_list:Union[list,tuple], 
                 rob_dict:dict, sample:bool, num_samples:Optional[int]=None, augument:Optional[int]=None,
                 seed: Optional[int]=None, ignore_self_colli=True):
        self.data_dir = data_dir # dataset/only_o_j_3_6_DOF_v2
        self.robot_list = robot_list
        self.ignore_self_colli = ignore_self_colli
        self.seed = seed
        self.robot_dict = rob_dict
        self.sample = sample
        self.mode = mode
        self.dex_type = dex_type
        if sample:
            self.num_samples = num_samples
            self.augument = augument

    def __len__(self):
        return len(self.robot_list)

    def __getitem__(self, item):
        input_name = self.data_dir / f'{self.mode}' / f'input_embeddings_{self.robot_list[item]}.npy'
        df_name = self.data_dir / f'{self.mode}_postprocessed' / f'ws_df_{self.robot_list[item]}.parquet'
        unrb_name = self.data_dir / f'{self.mode}_postprocessed' / f'unrb_df_{self.robot_list[item]}.parquet'

        inputs = np.load(input_name, allow_pickle=True)
        unrb_pq_file = pq.ParquetFile(unrb_name)
        unrb_df = unrb_pq_file.read(columns=['positions', 'FN']).to_pandas()
        unrb = unrb_df['positions'][unrb_df['FN']==False]

        ws_pq_file = pq.ParquetFile(df_name)
        if self.dex_type == 'manip_idx':
            ws_info_df = ws_pq_file.read(columns=['cartesian_pos', 'manip_index']).to_pandas()
            dex_max = ws_info_df['manip_index'].max()
            dex_min = ws_info_df['manip_index'].min()
            threshold = (dex_max+dex_min) / 2
            unrb_dummy_idx = pd.Series(-1, index=range(unrb.shape[0]))
            dex_indices = pd.concat((ws_info_df['manip_index'], unrb_dummy_idx), axis=0).reset_index(drop=True)
        ws_carte_pos = ws_info_df['cartesian_pos']
        # TODO: check the column names of the concat dataframe
        all_pos = pd.concat((ws_carte_pos, unrb), axis=0).reset_index(drop=True)
        samples = pd.DataFrame()
        samples['cartesian_pos'] = all_pos
        samples['dex_indices'] = dex_indices

        if not self.ignore_self_colli:
            self_colli = ws_pq_file.read(columns=['self_colli',]).to_pandas()
            ws_info_df=ws_info_df[self_colli==0]

        if self.sample: 
            if self.augument is None: # No augmentation
                selected_samples = sampling_for_dex(samples, self.num_samples, threshold, self.seed)
                pos = np.stack(selected_samples['cartesian_pos'])
                labels = np.stack(selected_samples['dex_indices'])
            else:
                np.random.seed(self.seed)
                seeds = np.random.randint(1, 1000, size=self.augument)
                pos = []
                labels = []
                for seed in seeds:
                    selected_samples = sampling_for_dex(samples, self.num_samples, threshold, seed)
                    sub_pos = np.stack(selected_samples['cartesian_pos'])
                    sub_labels = np.stack(selected_samples['dex_indices'])
                    pos.append(sub_pos)
                    labels.append(sub_labels)

        else:
            selected_samples = samples
            # shuffle
            selected_samples = selected_samples.sample(frac=1, random_state=self.seed)
            pos = np.stack(selected_samples['cartesian_pos'])
            labels = np.stack(selected_samples['dex_indices'])

        #inputs = torch.from_numpy(inputs.astype('float32'))
        #pos = torch.from_numpy(pos.astype('float32'))
        #labels = torch.from_numpy(labels.astype('float32'))
        rob_configs = self.robot_dict[self.robot_list[item]]

        # pos and labels can be either numpy array or a list of numpy array
        return inputs, pos, labels, rob_configs 


def custom_collate_fn(batch):
    # Pad the variable-sized inputs to the maximum length in the batch
    max_length = max([embedd.shape[0] for embedd, _, _, _ in batch])
    padded_inputs = []
    labels = []
    lengths = []
    eef_pos = []
    for input, pos, label, _ in batch:
        length = input.shape[0]
        input = torch.from_numpy(input.astype('float32'))
        padded_input = torch.nn.functional.pad(input, (0, 0, 0, max_length - input.shape[0]))
        if isinstance(pos, np.ndarray):
            padded_inputs.append(padded_input)
            # to avoid creating a tensor from a list of ndarrays at the end, 
            # which slows down the process a lot
            pos = torch.from_numpy(pos.astype('float32'))
            eef_pos.append(pos)
            label = torch.from_numpy(label.astype('float32'))
            labels.append(label)
            lengths.append(length)
        else: # augumented data, list of arrays
            for i, pos_array in enumerate(pos):
                padded_inputs.append(padded_input)
                pos_array = torch.from_numpy(pos_array.astype('float32'))
                eef_pos.append(pos_array)
                label_indiv = torch.from_numpy(label[i].astype('float32'))
                labels.append(label_indiv)
                lengths.append(length)


    padded_inputs = torch.stack(padded_inputs)
    eef_pos = torch.stack(eef_pos)
    labels = torch.stack(labels)
    lengths = torch.tensor(lengths)

    return padded_inputs, eef_pos, labels, lengths


def get_dataloaders(dataset, batch_size, num_workers=1):
    dataloader = DataLoader(dataset, shuffle=True, batch_size=batch_size, collate_fn=custom_collate_fn,
                              num_workers=num_workers, persistent_workers=True)
    
    return dataloader


# Deprecated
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