import json
import numpy as np
from pathlib import Path

def select_rob_with_invalid_manip_idx(source_folder, target_folder=None, save=True):
    with open(source_folder / 'robot_names.json') as file:
            robot_list = json.load(file)
    #robot_list = json.load(source_folder / 'robot_names.json')
    singular_rob_list = []
    versatile_rob_list = []
    for i, robot_id in enumerate(robot_list):
        ws_file = source_folder / f'Grid_Workspace_r:{robot_id}.npz'
        ws_grid = np.load(ws_file, allow_pickle=True)
        ws_grid = ws_grid['arr_0']

        if -1 in ws_grid:
            singular_rob_list.append(robot_id)
        else:
            versatile_rob_list.append(robot_id)

        if i%10000 == 0:
             print(f'Progress {i/10000}%')
    
    if save:
        with open(target_folder / 'singular_robs.json', 'w') as file:
                json.dump(singular_rob_list, file)
        with open(target_folder / 'versatile_robs.json', 'w') as file:
                json.dump(versatile_rob_list, file)

    return singular_rob_list, versatile_rob_list


if __name__ == '__main__':
    DATA_DIR = Path(__file__).resolve().parent / 'robots_mio' / 'Data_2023-07-01_20:06:06_r:1000000_s:1030301'
    #DATA_DIR = Path(__file__).resolve().parent / 'robots_10k' / 'Data_2023-07-01_19:23:58_r:10000_s:1030301'
    TARGET_LIST_DIR = Path(__file__).resolve().parent / 'robots_manip_split_mio'
    #TARGET_LIST_DIR = Path(__file__).resolve().parent / 'robots_manip_split_10k'

    if not TARGET_LIST_DIR.exists():
        TARGET_LIST_DIR.mkdir()
    
    singular_rob_list, versatile_rob_list = select_rob_with_invalid_manip_idx(DATA_DIR, TARGET_LIST_DIR)    
    print (len(singular_rob_list))
    print(len(versatile_rob_list))