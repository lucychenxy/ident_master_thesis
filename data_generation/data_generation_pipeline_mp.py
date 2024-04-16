import json
import time
from data_generation_pipeline_mp_helper import workspace_gen_mp
from RobotsGen.parameterized_modules import get_parameterized_db
from datetime import datetime as dt
from pathlib import Path
from tqdm import tqdm


DATASET_FOLDER = Path(__file__).resolve().parent.parent / 'dataset' / 'only_o_j_3_6_DOF_v2'
DB = get_parameterized_db(straight_joint=False)
STORE_DATA = True
mode = 'test' #'train'
n_worker = 64

with open(DATASET_FOLDER / 'train_robs_clean.json', 'r') as file:
    TRAIN_ROB_IDS = json.load(file)
with open(DATASET_FOLDER / 'test_robs_clean.json', 'r') as file:
    TEST_ROB_IDS = json.load(file)
with open(DATASET_FOLDER / 'map_uuid_to_rob.json') as file:
    ROB_DICT = json.load(file)
with open(DATASET_FOLDER / 'map_geom_to_robs.json') as file:
    GEOM_MAP_ROB = json.load(file)

if mode == 'train':
    store_path = DATASET_FOLDER / 'train'
    sampling_factor_ik = 0.5
elif mode == 'test':
    store_path = DATASET_FOLDER / 'test'
    sampling_factor_ik = 1

# ----- start generation process -----
i_link = DB.by_id['I1']
l_link = DB.by_id['L1']

generation_setting = {
     'storeData': STORE_DATA, 
     'store_path': store_path,  
     'num_config_max': 300000,
     'sampling_factor_ik': sampling_factor_ik
}
start_time = time.time()
for geom_group, rob_ids in tqdm(list(GEOM_MAP_ROB.items())):
    print(f'Generating samples from group {geom_group}')
    i_length = ROB_DICT[rob_ids[0]]['i_length']
    l_length1 = ROB_DICT[rob_ids[0]]['l_lengths'][0]
    l_length2 = ROB_DICT[rob_ids[0]]['l_lengths'][1]
    i_link.resize((i_link.radius, i_length))
    l_link.resize((l_link.radius, l_length1, l_length2))
    # DB should be transferred in a static form to ensure data safety during multiprocessing
    static_db = DB.to_json_string()
    generation_setting.update({"static_parameterized_db": static_db})

    if mode == 'train':
        robs = list(set(rob_ids) & set(TRAIN_ROB_IDS))
    elif mode == 'test':
        robs = list(set(rob_ids) & set(TEST_ROB_IDS))

    
    rob_list = []
    for id in robs:
        rob_config = {'topo':ROB_DICT[id]['topo'],
                      'id': id}
        rob_list.append(rob_config)

    workspace_gen_mp(auto_mp=False, 
                     numb_p=n_worker, # about 600 samples in each geom group: ~500 for train, ~100 for test
                     rob_list=rob_list, 
                     generation_setting=generation_setting) 

total_time = time.time() - start_time
print(f'{mode} set generation takes {round(total_time,2)}s')
