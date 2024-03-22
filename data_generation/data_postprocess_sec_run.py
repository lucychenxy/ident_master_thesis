"""
Finer homogenized workspaces for robot with small volume workspace:
has less then 8000 postive points after first run of the post-processing
"""
from data_postprocess import *


MAIN_FOLDER = Path(__file__).resolve().parent.parent
DATA_FOLDER = MAIN_FOLDER / 'dataset' / 'only_o_j_3_6_DOF_v2'
SAVE_FOLDER = DATA_FOLDER / 'train_postprocessed'
SAVE_FOLDER.mkdir(exist_ok=True)
N_NBRS = 50
N_WORKER = 64
DB = get_parameterized_db(straight_joint=False)
STORE_DATA = True
WS_UNIT = 0.05

# load robot ids
with open(DATA_FOLDER / 'map_uuid_to_rob.json') as file:
    ROB_DICT = json.load(file)
with open(DATA_FOLDER / 'small_ws_pos_8000.json') as file:
    SMALL_RB_LIST = json.load(file)

i_link = DB.by_id['I1']
l_link = DB.by_id['L1']

generation_setting = {
        'storeData': STORE_DATA, 
        'store_path': SAVE_FOLDER,  
        'source_path': DATA_FOLDER / 'train',
        'ws_unit': WS_UNIT
}

# generate static db for each rob
rob_config_list = []
start_time = time.time()
for rob_id in SMALL_RB_LIST:
    i_length = ROB_DICT[rob_id]['i_length']
    l_length1 = ROB_DICT[rob_id]['l_lengths'][0]
    l_length2 = ROB_DICT[rob_id]['l_lengths'][1]
    i_link.resize((i_link.radius, i_length))
    l_link.resize((l_link.radius, l_length1, l_length2))
    # DB should be transferred in a static form to ensure data safety during multiprocessing
    static_db = DB.to_json_string()

    rob_config = {'id': rob_id,
                  'topo': ROB_DICT[rob_id]['topo'],
                  'static_db': static_db}
    rob_config_list.append(rob_config)

print(f'Generating rob config list with static db takes {round(time.time()-start_time, 2)}s')

start_time = time.time()
postprocess_mp(auto_mp=False, 
               numb_p=N_WORKER,
               rob_list=rob_config_list, 
               generation_setting=generation_setting) 

print(f'Second-run post processing takes {round(time.time()-start_time, 2)}s')