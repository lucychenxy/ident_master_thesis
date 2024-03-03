import json
import pandas as pd
import numpy as np
import pyarrow.parquet as pq
from pathlib import Path
from tqdm import tqdm
from data_gen_pddf import round_to_customer_unit
from sklearn.neighbors import NearestNeighbors

def knn(n_nbrs, unrb, all_points):
    nbrs = NearestNeighbors(n_neighbors=n_nbrs, algorithm='ball_tree').fit(all_points)
    _, indices = nbrs.kneighbors(unrb)
    
    return indices

def find_fn(labels, indices, n_nbrs, filter_factor=5):
    """
    filter_factor is to filter out misclfed unre points
    """
    nbrs_cls = labels[indices]
    count_rb = nbrs_cls.sum(axis=1)
    filter_idx = count_rb>=(n_nbrs-filter_factor)

    return filter_idx

def ws_even_distrb(rb:pd.DataFrame, unit=0.075):
    rb_rounded = round_to_customer_unit(np.stack(rb['cartesian_pos']), unit)
    #list_rb_rounded = [np.array(row) for row in rb_rounded]
    rb['rounded_x'] = rb_rounded[:,0]
    rb['rounded_y'] = rb_rounded[:,1]
    rb['rounded_z'] = rb_rounded[:,2]
    even_rb = rb.groupby(['rounded_x', 'rounded_y', 'rounded_z']).sample(n=1, random_state=42)

    return even_rb['cartesian_pos']
    

def unrb_sanitation(n_nbrs:int, unrb:np.array, rb:np.array, filter_factor=5):
    all_points = np.concatenate((rb, unrb), axis=0)
    labels = np.zeros(all_points.shape[0])
    labels[:rb.shape[0]]=1
    indices = knn(n_nbrs, unrb, all_points)
    fns_ind = find_fn(labels, indices, n_nbrs, filter_factor)

    return fns_ind

if __name__ == '__main__':
    # load WS
    MAIN_FOLDER = Path(__file__).resolve().parent.parent
    DATA_FOLDER = MAIN_FOLDER / 'dataset' / 'only_o_j_3_6_DOF_v2'
    SAVE_FOLDER = DATA_FOLDER / 'train_postprocessed'
    SAVE_FOLDER.mkdir(exist_ok=True)
    N_NBRS = 50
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
        
        

        
