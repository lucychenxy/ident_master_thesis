import json
#import pandas as pd
import numpy as np
import multiprocessing as mp
import pyarrow.parquet as pq
from pathlib import Path
from sklearn.neighbors import NearestNeighbors
from functools import partial
from tqdm import tqdm


# TODO: For the case with self-collision
def load_samples(data_dir, robot_id):
    df_name = data_dir/ f'rob_df_{robot_id}.parquet'
    unrb_name = data_dir / f'unreachable_points_{robot_id}.npz'
    pq_file = pq.ParquetFile(df_name)
    cartesian_pos = pq_file.read(columns=['cartesian_pos',]).to_pandas()
    cartesian_pos = np.stack(cartesian_pos['cartesian_pos'])
    unrb = np.load(unrb_name, allow_pickle=True)
    unrb = unrb['arr_0']

    all_pos = np.concatenate((cartesian_pos, unrb))
    labels = np.zeros(all_pos.shape[0])
    labels[:cartesian_pos.shape[0]] = 1

    return cartesian_pos, unrb, all_pos, labels


def knn(n_nbrs, point_cloud):
    nbrs = NearestNeighbors(n_neighbors=n_nbrs, algorithm='ball_tree').fit(point_cloud)
    distances, indices = nbrs.kneighbors(point_cloud)
    
    return distances, indices


def detect_boundary_points(rb, unrb, labels, indices, n_nbrs, pos_th, neg_th, filter_factor=5):
    """
    filter_factor is to filter out misclfed unre points
    """
    nbrs_cls = labels[indices]
    count = nbrs_cls.sum(axis=1)
    count_rb_points = count[:rb.shape[0]]
    count_unrb_points = count[rb.shape[0]:]

    boundary_pos = rb[count_rb_points<=(n_nbrs-pos_th)] # more than <pos_th> nbs are unre
    boundary_neg = unrb[(count_unrb_points>=neg_th) & (count_unrb_points<(n_nbrs-filter_factor))] # more than <neg_th> neighbors are reachable & avoid misclf unre points

    return boundary_pos, boundary_neg


def detect_boundary_wrapper(rob_id, data_dir, n_nbrs, pos_th, neg_th):
    rb, unrb, all_pos, labels = load_samples(data_dir, rob_id)
    _, indices = knn(n_nbrs, all_pos)
    boundary_pos, boundary_neg = detect_boundary_points(rb, unrb, labels, indices, n_nbrs, pos_th, neg_th)
    np.savez(data_dir / f'pos_boundary_{rob_id}', arr=boundary_pos)
    np.savez(data_dir / f'neg_boundary_{rob_id}', arr=boundary_neg)


def detect_boundary_knn_mp(auto_mp: bool, numb_p: int, rob_list:list, setting:dict):
    # multiprocessing:
    print('starting MP')
    if auto_mp:
        numb_p = mp.cpu_count()
    """with mp.Pool(numb_p) as pool:
        results = tqdm(list(pool.map(partial(workspace_mp_wrapper, **generation_setting), rob_list), total=len(rob_list)))"""
    
    with mp.Pool(numb_p) as pool, tqdm(total=len(rob_list)) as pbar:
        partial_func = partial(detect_boundary_wrapper, **setting)
        
        # Use tqdm's imap_unordered for asynchronous progress tracking
        for _ in pool.imap_unordered(partial_func, rob_list):
            pbar.update(1)

    print('MP done')

if __name__ == '__main__':
    MAIN_FOLDER = Path(__file__).resolve().parent.parent
    DATA_FOLDER = MAIN_FOLDER / 'dataset' / f'only_o_j_3_6_DOF_v2' / 'train'
    with open(DATA_FOLDER.parent / 'train_robs.json', 'r') as file:
        TRAIN_ROB_IDS = json.load(file)

    setting = {
        'data_dir': DATA_FOLDER, 
        'n_nbrs': 50, 
        'pos_th': 3,
        'neg_th': 5
    }
    
    N_WORKER = 64
    detect_boundary_knn_mp(auto_mp=False, numb_p=N_WORKER, rob_list=TRAIN_ROB_IDS, setting=setting)