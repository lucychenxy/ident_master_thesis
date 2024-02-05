import json
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import pyarrow.parquet as pq
from pathlib import Path
from sklearn.neighbors import NearestNeighbors


def load_samples(data_dir, robot_id):
    df_name = data_dir/ f'rob_df_{robot_id}.parquet'
    unrb_name = data_dir / f'unreachable_points_{robot_id}.npz'
    pq_file = pq.ParquetFile(df_name)
    cartesian_pos = pq_file.read(columns=['cartesian_pos',]).to_pandas()
    cartesian_pos = np.stack(cartesian_pos['cartesian_pos'])
    print(f'The number of the pos points is {cartesian_pos.shape[0]}')
    unrb = np.load(unrb_name, allow_pickle=True)
    unrb = unrb['arr_0']
    print(f'The number of the neg points is {unrb.shape[0]}')

    all_pos = np.concatenate((cartesian_pos, unrb))
    labels = np.zeros(all_pos.shape[0])
    labels[:cartesian_pos.shape[0]] = 1

    return cartesian_pos, unrb, all_pos, labels


def knn(n_nbrs, point_cloud):
    nbrs = NearestNeighbors(n_neighbors=n_nbrs, algorithm='ball_tree').fit(point_cloud)
    distances, indices = nbrs.kneighbors(point_cloud)
    
    return distances, indices


def decide_boundary(rb, unrb, labels, indices, n_nbrs, pos_th, neg_th, filter_factor=5):
    """
    filter_factor is to filter out misclfed unre points
    """
    nbrs_cls = labels[indices]
    count = nbrs_cls.sum(axis=1)
    count_rb_points = count[:rb.shape[0]]
    count_unrb_points = count[rb.shape[0]:]

    boundary_pos = rb[count_rb_points<=(n_nbrs-pos_th)] # more than <pos_th> nbs are unre
    boundary_neg = unrb[(count_unrb_points>=neg_th) & (count_unrb_points<(n_nbrs-filter_factor))] # more than <neg_th> neighbors are reachable & avoid misclf unre points
    print(boundary_pos.shape)
    print(boundary_neg.shape)

    return boundary_pos, boundary_neg


if __name__ == '__main__':
    MAIN_FOLDER = Path(__file__).resolve().parent.parent
    DATA_FOLDER = MAIN_FOLDER / 'dataset' / f'only_o_j_3_6_DOF_v2' / 'train'
    