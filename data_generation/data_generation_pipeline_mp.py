import json
import time
from data_generation_pipeline_mp_helper import workspace_gen_mp
from RobotsGen.parameterized_modules import get_parameterized_db
from datetime import datetime as dt
from pathlib import Path
from tqdm import tqdm


DATASET_FOLDER = Path(__file__).resolve().parent.parent / 'dataset' / 'only_o_j_3_6_DOF_v2'
OOD_DATA_FOLDER = Path(__file__).resolve().parent.parent / 'dataset' / 'ood_data'
DB = get_parameterized_db(straight_joint=False)
STORE_DATA = True
mode = 'ood_n_geom' #'train' 'ood_n_geom' 'ood_n_topo' 'ood_n_geom_topo'
n_worker = 16

with open(DATASET_FOLDER / 'train_robs_clean.json', 'r') as file:
    TRAIN_ROB_IDS = json.load(file)
with open(DATASET_FOLDER / 'test_robs_clean.json', 'r') as file:
    TEST_ROB_IDS = json.load(file)
with open(DATASET_FOLDER / 'map_uuid_to_rob.json') as file:
    ROB_DICT = json.load(file)

if mode == 'train':
    store_path = DATASET_FOLDER / 'train'
    sampling_factor_ik = 0.5
    obj_robs = TRAIN_ROB_IDS
elif mode == 'test':
    store_path = DATASET_FOLDER / 'test'
    sampling_factor_ik = 1
    obj_robs = TEST_ROB_IDS
elif mode == 'ood_n_geom':
    store_path = OOD_DATA_FOLDER / 'n_geometry' / 'samples'
    ROB_DICT = {}
    with open(store_path.parent / 'ood_n_geo_uuid_maps.json', 'r') as file:
        uuid_maps = json.load(file)
        for uuid_map in uuid_maps:
            ROB_DICT.update(uuid_map)
    sampling_factor_ik = 1
    obj_robs = ROB_DICT.keys()
elif mode == 'ood_n_topo':
    store_path = OOD_DATA_FOLDER / 'n_topology' / 'samples'
    ROB_DICT = {}
    with open(store_path.parent / 'uuid_rob_map.json', 'r') as file:
        uuid_map = json.load(file)
        ROB_DICT.update(uuid_map)
    with open(store_path.parent / 'uuid_rob_redundant.json', 'r') as file:
        uuid_map = json.load(file)
        ROB_DICT.update(uuid_map)
    
    sampling_factor_ik = 1
    obj_robs = ROB_DICT.keys()

# ----- start generation process -----
i_link = DB.by_id['I1']
l_link = DB.by_id['L1']

generation_setting = {
     'storeData': STORE_DATA, 
     'store_path': store_path,  
     'num_config_max': 300000,
     'sampling_factor_ik': sampling_factor_ik
}

rob_config_list = []
for rob_id in tqdm(obj_robs):
    i_length = ROB_DICT[rob_id]['i_length']
    l_length1 = ROB_DICT[rob_id]['l_lengths'][0]
    l_length2 = ROB_DICT[rob_id]['l_lengths'][1]
    i_link.resize((i_link.radius, i_length))
    l_link.resize((l_link.radius, l_length1, l_length2))
    if 'joint_lengths' in ROB_DICT[rob_id]:
            o_joint = DB.by_id['J1']
            joint_lengths = ROB_DICT[rob_id]['joint_lengths']
            o_joint.resize((o_joint.radius, joint_lengths[0], joint_lengths[1]))

    # DB should be transferred in a static form to ensure data safety during multiprocessing
    static_db = DB.to_json_string()

    rob_config = {'topo':ROB_DICT[rob_id]['topo'],
                  'id': rob_id,
                  'static_db': static_db}
    rob_config_list.append(rob_config)

start_time = time.time()
workspace_gen_mp(auto_mp=False, 
                 numb_p=n_worker, # about 600 samples in each geom group: ~500 for train, ~100 for test
                 rob_list=rob_config_list, 
                 generation_setting=generation_setting) 

total_time = time.time() - start_time
print(f'{mode} set generation takes {round(total_time,2)}s')
