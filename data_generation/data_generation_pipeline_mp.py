import json
import time
from data_generation_pipeline_mp_helper import workspace_gen_mp
from itertools import repeat
from RobotsGen.parameterized_modules import get_parameterized_db
from datetime import datetime as dt
from pathlib import Path
from tqdm import tqdm


DATASET_FOLDER = Path(__file__).resolve().parent.parent / 'dataset' / 'only_o_j_3_6_DOF_v2'
with open(DATASET_FOLDER / 'train_robs.json', 'r') as file:
    TRAIN_ROB_IDS = json.load(file)
with open(DATASET_FOLDER / 'test_robs.json', 'r') as file:
    TEST_ROB_IDS = json.load(file)
with open(DATASET_FOLDER / 'map_uuid_to_rob.json') as file:
    ROB_DICT = json.load(file)
with open(DATASET_FOLDER / 'map_geom_to_robs.json') as file:
    GEOM_MAP_ROB = json.load(file)
DB = get_parameterized_db(straight_joint=False)
STORE_DATA = True

test_run_folder = DATASET_FOLDER / 'test_run'
test_run_folder.mkdir(exist_ok=True)

# ----- generate train set -----
i_link = DB.by_id['I1']
l_link = DB.by_id['L1']

generation_setting = {
     'storeData': STORE_DATA, 
     'store_path': DATASET_FOLDER / 'train', 
     #'store_path': test_run_folder, 
     'num_config_max': 300000
}
start_time = time.time()
for geom_group, rob_ids in tqdm(list(GEOM_MAP_ROB.items())):
    print(f'Generating samples from group {geom_group}')
    i_length = ROB_DICT[rob_ids[0]]['i_length']
    l_length1 = ROB_DICT[rob_ids[0]]['l_lengths'][0]
    l_length2 = ROB_DICT[rob_ids[0]]['l_lengths'][1]
    i_link.resize((i_link.radius, i_length))
    l_link.resize((l_link.radius, l_length1, l_length2))
    static_db = DB.to_json_string()
    generation_setting.update({"static_parameterized_db": static_db})

    train_robs = [id for id in rob_ids if id in TRAIN_ROB_IDS]
    #assert(set(train_robs)!=set(rob_ids))
    #test_robs = set([id for id in rob_ids if id in TEST_ROB_IDS])
    #assert((set(train_robs)|test_robs)==set(rob_ids))
    #assert((set(train_robs)&test_robs)==set())
    rob_list = []
    for id in train_robs:
        rob_config = {'topo':ROB_DICT[id]['topo'],
                      'id': id}
        rob_list.append(rob_config)
    workspace_gen_mp(auto_mp=False, 
                     numb_p=128, # about 600 samples in each geom group
                     rob_list=rob_list, 
                     generation_setting=generation_setting) 

total_time = time.time() - start_time
print(f'Training set generation takes {round(total_time,2)}s')

# TODO: generate test set
