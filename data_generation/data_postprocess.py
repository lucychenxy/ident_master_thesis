"""
Steps of data postprocessing for train set
1. homogenize the reachable WS
2. Use KNN to detect boundary
3. Generate points around the boundary using gaussian noise
4. Implemented IK on new generated points
5. Filter out suspected FN with KNN
"""

import json
import time
import pandas as pd
import numpy as np
import multiprocessing as mp
from pathlib import Path
from tqdm import tqdm
from data_gen_pddf import round_to_customer_unit, ws_by_ik, compute_cartesian_manip
from sklearn.neighbors import NearestNeighbors
from typing import Union, Callable
from timor.Module import ModulesDB, ModuleAssembly
from functools import partial
from RobotsGen.parameterized_modules import get_parameterized_db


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


def ws_even_distrb(rb: Union[pd.DataFrame, np.ndarray], unit=0.075):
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


def detect_boundary_points_fns(rb, unrb, labels, indices, n_nbrs, pos_th, neg_th, filter_factor=5):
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
    fn_ind = (count_unrb_points>=(n_nbrs-filter_factor))
    boundary_pos = rb[boundary_pos_ind] 
    boundary_neg = unrb[boundary_neg_ind] 

    return boundary_pos, boundary_neg, boundary_pos_ind, boundary_neg_ind, fn_ind


def detect_boundary_wrapper(rb:np.ndarray, unrb:np.ndarray, 
                            n_nbrs, pos_th, neg_th, fn_factor=5):
    all_pos = np.concatenate((rb, unrb), axis=0)
    indices = knn(n_nbrs, all_pos, all_pos)
    labels = np.zeros(all_pos.shape[0])
    labels[:rb.shape[0]] = 1
    boundary_pos, boundary_neg, boundary_pos_ind, boundary_neg_ind, fn_ind_homo \
        = detect_boundary_points_fns(rb, unrb, labels, indices, n_nbrs, 
                                     pos_th, neg_th, filter_factor=fn_factor)
    
    return boundary_pos, boundary_neg, boundary_pos_ind, boundary_neg_ind, fn_ind_homo


def find_fn(labels, indices, n_nbrs, filter_factor=5):
    """
    filter_factor is to filter out misclfed unre points
    """
    nbrs_cls = labels[indices]
    count_rb = nbrs_cls.sum(axis=1)
    filter_idx = count_rb>=(n_nbrs-filter_factor)

    return filter_idx


def unrb_sanitation(n_nbrs:int, unrb:np.ndarray, rb:np.ndarray, filter_factor=5):
    all_points = np.concatenate((rb, unrb), axis=0)
    labels = np.zeros(all_points.shape[0])
    labels[:rb.shape[0]]=1
    indices = knn(n_nbrs, unrb, all_points)
    fns_ind = find_fn(labels, indices, n_nbrs, filter_factor)

    return fns_ind


def data_post_processing(robot, rob_id, n_nbrs, source_dir, ws_unit=0.075):
    # load ws
    cartesian_pos, unrb, ws_df = load_samples(data_dir=source_dir, robot_id=rob_id)
    ws_df = ws_df.reset_index()
    list_unrb_pos = [np.array(row) for row in unrb]
    unrb_df = pd.DataFrame()
    unrb_df['positions'] = list_unrb_pos
    
    # homogenize ws
    if (ws_df.shape[0]+unrb_df.shape[0])<=90000: # small ws
        even_ws_pos_df = ws_even_distrb(rb=cartesian_pos, unit=ws_unit-0.025)
    else:
        even_ws_pos_df = ws_even_distrb(rb=cartesian_pos, unit=ws_unit)
    even_ws_df = ws_df.loc[even_ws_pos_df.index]
    assert(np.all(np.stack(even_ws_pos_df)==np.stack(even_ws_df['cartesian_pos'])))
    even_ws_np = np.stack(even_ws_pos_df)

    # detect boundary and fn in homogenized ws
    boundary_pos, boundary_neg, boundary_pos_ind, boundary_neg_ind, fns_ind_homo = \
        detect_boundary_wrapper(rb=even_ws_np, unrb=unrb, n_nbrs=n_nbrs, 
                                pos_th=3, neg_th=5, fn_factor=5)
    even_ws_df['boundary'] = boundary_pos_ind
    unrb_df['boundary'] = boundary_neg_ind

    # sample random points around boundarys
    boundarys = np.concatenate((boundary_pos, boundary_neg), axis=0)
    rnd = np.random.normal(loc=0, scale=0.1, size=boundarys.shape)
    new_points = boundarys + rnd

    # implement ik
    new_rbs, new_rb_inds, _ = ws_by_ik(robot=robot, obj_points=new_points, 
                         manip_func=compute_cartesian_manip, reference_points_df=ws_df,
                         max_iter=100, covergence_thd=1e-8)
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
    fns_ind = unrb_sanitation(n_nbrs=n_nbrs, 
                              rb=np.stack(u_ws_df['cartesian_pos']),
                              unrb=np.stack(u_unrb_df['positions']), 
                              filter_factor=5)
    u_unrb_df['FN'] = fns_ind

    return u_ws_df, u_unrb_df


def postprocess_mp_wrapper(rob_config:dict, 
                           ws_unit:float,
                           source_path:Path, 
                           storeData:bool, 
                           store_path:Path,
                           ):
    
    rob_id = rob_config['id']
    db = ModulesDB.from_json_string(rob_config['static_db'], package_dir=None)
    asmb = ModuleAssembly.from_serial_modules(db=db, module_chain=rob_config['topo'])
    pin_rob = asmb.robot
    u_ws_df, u_unrb_df = data_post_processing(robot=pin_rob, 
                                              rob_id=rob_id,
                                              n_nbrs=50,
                                              source_dir=source_path,
                                              ws_unit=ws_unit)

    # saving:
    if storeData:
        # to avoid ArrowInvalid error
        u_ws_df['boundary'] = u_ws_df['boundary'].astype(str)
        u_unrb_df['boundary'] = u_unrb_df['boundary'].astype(str)
        u_ws_df.to_parquet(store_path / f'ws_df_{rob_id}.parquet')
        u_unrb_df.to_parquet(store_path / f'unrb_df_{rob_id}.parquet')


def postprocess_mp(auto_mp: bool, numb_p: int,  rob_list:list, generation_setting:dict):
    # multiprocessing:
    print('starting MP')
    if auto_mp:
        numb_p = mp.cpu_count()
    
    with mp.Pool(numb_p) as pool, tqdm(total=len(rob_list)) as pbar:
        partial_func = partial(postprocess_mp_wrapper, **generation_setting)
        
        # Use tqdm's imap_unordered for asynchronous progress tracking
        for _ in pool.imap_unordered(partial_func, iterable=rob_list):
            pbar.update(1)

    print('MP done')


def general_mp(auto_mp: bool, numb_p: int, func:Callable, iter_obj:Union[list, tuple], settings:dict):
    # multiprocessing:
    print('starting MP')
    if auto_mp:
        numb_p = mp.cpu_count()
    
    with mp.Pool(numb_p) as pool, tqdm(total=len(iter_obj)) as pbar:
        partial_func = partial(func, **settings)
        
        # Use tqdm's imap_unordered for asynchronous progress tracking
        for _ in pool.imap_unordered(partial_func, iter_obj):
            pbar.update(1)

    print('MP done')


if __name__ == '__main__':
    MAIN_FOLDER = Path(__file__).resolve().parent.parent
    DATA_FOLDER = MAIN_FOLDER / 'dataset' / 'only_o_j_3_6_DOF_v2'
    SAVE_FOLDER = DATA_FOLDER / 'train_postprocessed'
    SAVE_FOLDER.mkdir(exist_ok=True)
    N_NBRS = 50
    N_WORKER = 64
    DB = get_parameterized_db(straight_joint=False)
    STORE_DATA = True
    WS_UNIT = 0.075

    # load robot ids
    with open(DATA_FOLDER / 'train_robs_clean.json', 'r') as file:
        TRAIN_ROB_IDS = json.load(file)
    with open(DATA_FOLDER / 'test_robs_clean.json', 'r') as file:
        TEST_ROB_IDS = json.load(file)
    with open(DATA_FOLDER / 'map_uuid_to_rob.json') as file:
        ROB_DICT = json.load(file)
    with open(DATA_FOLDER / 'second_run_cand.json') as file:
        SMALL_WS = json.load(file)

    TO_PROCESSED_ROBS = SMALL_WS
    #'256ecfe9-afab-4500-b469-3404aa6a2cc5',]
    #'ce095d43-c995-457d-8cd7-bb9b1cef5b8e'

    i_link = DB.by_id['I1']
    l_link = DB.by_id['L1']

    post_p_settings = {
        'storeData': STORE_DATA, 
        'store_path': SAVE_FOLDER,  
        'source_path': DATA_FOLDER / 'train',
        'ws_unit': WS_UNIT
    }

    rob_config_list = []
    for rob_id in tqdm(TO_PROCESSED_ROBS):
        i_length = ROB_DICT[rob_id]['i_length']
        l_length1 = ROB_DICT[rob_id]['l_lengths'][0]
        l_length2 = ROB_DICT[rob_id]['l_lengths'][1]
        i_link.resize((i_link.radius, i_length))
        l_link.resize((l_link.radius, l_length1, l_length2))
        # DB should be transferred in a static form to ensure data safety during multiprocessing
        static_db = DB.to_json_string()
        #generation_setting.update({"static_parameterized_db": static_db})

        rob_config = {'topo':ROB_DICT[rob_id]['topo'],
                      'id': rob_id,
                      'static_db': static_db}
        rob_config_list.append(rob_config)

    start_time = time.time()
    general_mp(auto_mp=False, 
                numb_p=N_WORKER, 
                func=postprocess_mp_wrapper,
                iter_obj=rob_config_list, 
                settings=post_p_settings) 

    total_time = time.time() - start_time
    print(f'Data postprocessing takes {round(total_time,2)}s')
        
        

        
