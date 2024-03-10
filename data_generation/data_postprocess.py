"""
Steps for data postprocessing
1. homogenize the reachable WS
2. Use KNN to detect boundary
3. Generate points around the boundary using gaussian noise
4. Implemented IK on new generated points
5. Filter out suspected FN with KNN
"""

import json
import pandas as pd
import numpy as np
import pyarrow.parquet as pq
from pathlib import Path
from tqdm import tqdm
from data_gen_pddf import round_to_customer_unit, ws_by_ik, compute_cartesian_manip
from sklearn.neighbors import NearestNeighbors
from typing import Union


def load_samples(data_dir, robot_id):
    df_name = data_dir/ f'rob_df_{robot_id}.parquet'
    unrb_name = data_dir / f'unreachable_points_{robot_id}.npz'
    ws_df = pd.read_parquet(df_name)
    cartesian_pos = np.stack(ws_df['cartesian_pos'])
    unrb = np.load(unrb_name, allow_pickle=True)
    unrb = unrb['arr_0']

    all_pos = np.concatenate((cartesian_pos, unrb))
    labels = np.zeros(all_pos.shape[0])
    labels[:cartesian_pos.shape[0]] = 1

    return cartesian_pos, unrb, ws_df


def ws_even_distrb(rb: Union[pd.DataFrame, np.array], unit=0.075):
    if isinstance(rb, pd.DataFrame):
        rb_rounded = round_to_customer_unit(np.stack(rb['cartesian_pos']), unit)
    else:
        rb_rounded = round_to_customer_unit(rb, unit)
        list_rb_pos = [np.array(row) for row in rb]
        rb = pd.DataFrame()
        rb['cartesian_pos'] = list_rb_pos

    rb['rounded_x'] = rb_rounded[:,0]
    rb['rounded_y'] = rb_rounded[:,1]
    rb['rounded_z'] = rb_rounded[:,2]
    even_rb = rb.groupby(['rounded_x', 'rounded_y', 'rounded_z']).sample(n=1, random_state=42)

    return even_rb['cartesian_pos']


def knn(n_nbrs, obj_points, ref_points):
    nbrs = NearestNeighbors(n_neighbors=n_nbrs, algorithm='ball_tree').fit(ref_points)
    _, indices = nbrs.kneighbors(obj_points)
    
    return indices


def detect_boundary_points(rb, unrb, labels, indices, n_nbrs, pos_th, neg_th, filter_factor=5):
    """
    filter_factor is to filter out misclfed unre points
    """
    nbrs_cls = labels[indices]
    count = nbrs_cls.sum(axis=1)
    count_rb_points = count[:rb.shape[0]]
    count_unrb_points = count[rb.shape[0]:]

    # more than <pos_th> nbs are unre
    boundary_pos_ind = count_rb_points<=(n_nbrs-pos_th)
    # more than <neg_th> neighbors are reachable & avoid misclf unre points 
    boundary_neg_ind = (count_unrb_points>=neg_th) & (count_unrb_points<(n_nbrs-filter_factor))
    boundary_pos = rb[boundary_pos_ind] 
    boundary_neg = unrb[boundary_neg_ind] 

    return boundary_pos, boundary_neg, boundary_pos_ind, boundary_neg_ind


def detect_boundary_wrapper(rb:np.array, unrb:np.array, n_nbrs, pos_th, neg_th):
    all_pos = np.concatenate((rb, unrb), axis=0)
    indices = knn(n_nbrs, all_pos, all_pos)
    labels = np.zeros(all_pos.shape[0])
    labels[:rb.shape[0]] = 1
    boundary_pos, boundary_neg, boundary_pos_ind, boundary_neg_ind \
        = detect_boundary_points(rb, unrb, labels, indices, n_nbrs, pos_th, neg_th)
    
    return boundary_pos, boundary_neg, boundary_pos_ind, boundary_neg_ind


def find_fn(labels, indices, n_nbrs, filter_factor=5):
    """
    filter_factor is to filter out misclfed unre points
    """
    nbrs_cls = labels[indices]
    count_rb = nbrs_cls.sum(axis=1)
    filter_idx = count_rb>=(n_nbrs-filter_factor)

    return filter_idx


def unrb_sanitation(n_nbrs:int, unrb:np.array, rb:np.array, filter_factor=5):
    all_points = np.concatenate((rb, unrb), axis=0)
    labels = np.zeros(all_points.shape[0])
    labels[:rb.shape[0]]=1
    indices = knn(n_nbrs, unrb, all_points)
    fns_ind = find_fn(labels, indices, n_nbrs, filter_factor)

    return fns_ind


def data_post_processing(robot, rob_id, n_nbrs, source_dir, save_dir=None):
    # load ws
    cartesian_pos, unrb, ws_df = load_samples(data_dir=source_dir, robot_id=rob_id)
    ws_df = ws_df.reset_index()
    list_unrb_pos = [np.array(row) for row in unrb]
    unrb_df = pd.DataFrame()
    unrb_df['positions'] = list_unrb_pos
    
    # homogenize ws
    even_ws_pos_df = ws_even_distrb(rb=cartesian_pos)
    even_ws_df = ws_df.loc[even_ws_pos_df.index]
    assert(np.all(np.stack(even_ws_pos_df)==np.stack(even_ws_df['cartesian_pos'])))
    even_ws_np = np.stack(even_ws_pos_df)

    # detect boundary
    boundary_pos, boundary_neg, boundary_pos_ind, boundary_neg_ind = \
        detect_boundary_wrapper(rb=even_ws_np, unrb=unrb, n_nbrs=n_nbrs, pos_th=3, neg_th=5)
    even_ws_df['boundary'] = boundary_pos_ind
    unrb_df['boundary'] = boundary_neg_ind

    # sample random points around boundarys
    boundarys = np.concatenate((boundary_pos, boundary_neg), axis=0)
    rnd = np.random.normal(loc=0, scale=0.1, size=boundarys.shape)
    new_points = boundarys + rnd

    # implement ik
    new_rbs, new_rb_inds, _ = ws_by_ik(robot=robot, obj_points=new_points, 
                         manip_func=compute_cartesian_manip, reference_points_df=ws_df, verborse=True)
    new_unrbs = np.delete(new_points, new_rb_inds, axis=0)
    # add the info of new points to the existing dataframe
    new_rbs['boundary'] = ['rnd'] * new_rbs.shape[0]
    list_new_unrbs = [np.array(row) for row in new_unrbs]
    new_unrbs_df = pd.DataFrame()
    new_unrbs_df['positions'] = list_new_unrbs
    new_unrbs_df['boundary'] = ['rnd'] * len(list_new_unrbs)
    u_ws_df = pd.concat((even_ws_df, new_rbs), axis=0)
    u_unrb_df = pd.concat((unrb_df, new_unrbs_df), axis=0)
    
    # find suspected FN
    fns_ind = unrb_sanitation(n_nbrs=n_nbrs, rb=np.stack(u_ws_df['cartesian_pos']),
                              unrb=np.stack(u_unrb_df['positions']))
    u_unrb_df['FN'] = fns_ind

    return u_ws_df, u_unrb_df


if __name__ == '__main__':
    MAIN_FOLDER = Path(__file__).resolve().parent.parent
    DATA_FOLDER = MAIN_FOLDER / 'dataset' / 'only_o_j_3_6_DOF_v2'
    SAVE_FOLDER = DATA_FOLDER / 'train_postprocessed'
    SAVE_FOLDER.mkdir(exist_ok=True)
    N_NBRS = 50

    # load ws
    with open(DATA_FOLDER / 'hp_tuning_train.json') as file:
        train_rob = json.load(file)
    for rob_id in tqdm(train_rob):
        df_name = DATA_FOLDER / 'train' / f'rob_df_{rob_id}.parquet'
        unrb_name = DATA_FOLDER / 'train' / f'unreachable_points_{rob_id}.npz'
        pq_file = pq.ParquetFile(df_name)
        cartesian_pos = pq_file.read(columns=['cartesian_pos',]).to_pandas()
        unrb = np.load(unrb_name, allow_pickle=True)
        unrb = unrb['arr_0']

        # even-distributed reachable points
        if cartesian_pos['cartesian_pos'].shape[0]>100000:
            reduced_rb = ws_even_distrb(cartesian_pos)
            save_rb = np.stack(reduced_rb)
        else:
            save_rb = np.stack(cartesian_pos['cartesian_pos'])

        # filter out FN
        unrb_filtered_ind = unrb_sanitation(n_nbrs=N_NBRS, unrb=unrb, rb=save_rb)
        unrb_filtered = unrb[np.logical_not(unrb_filtered_ind)]

        np.savez(SAVE_FOLDER / f'rob_ws_{rob_id}.npz', arr=save_rb)
        np.savez(SAVE_FOLDER / f'unrb_{rob_id}.npz', arr=unrb_filtered)
        
        

        
