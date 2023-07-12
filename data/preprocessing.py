import json
import numpy as np
from pathlib import Path


def select_rob_with_valid_manip_idx(source_folder, target_folder):
    with open(source_folder / 'robot_names.json') as file:
        robot_list = json.load(file)
    
    num_robs = len(robot_list)
    singular_rob_list = []
    nan_rob_list = []
    versatile_rob_list = []
    for i, robot_id in enumerate(robot_list):
        ws_file = source_folder / f'Grid_Workspace_r:{robot_id}.npz'
        ws_grid = np.load(ws_file, allow_pickle=True)
        ws_grid = ws_grid['arr_0']

        if -1 in ws_grid:
            singular_rob_list.append(robot_id)

        elif np.any(np.isnan(ws_grid)):
            nan_rob_list.append(robot_id)
        else:
            versatile_rob_list.append(robot_id)

        if i%(round(num_robs/100)) == 0:
            print(f'Progress {round(i/round(num_robs/100))}%')
    
    
    with open(target_folder / 'singular_robs.json', 'w') as file:
        json.dump(singular_rob_list, file)
    with open(target_folder / 'nan_robs.json', 'w') as file:
        json.dump(nan_rob_list, file)
    with open(target_folder / 'versatile_robs.json', 'w') as file:
        json.dump(versatile_rob_list, file)


def create_robot_dict(source_folder, target_folder):
    #source_folder = Path(__file__).resolve().parent / 'robots_mio' / 'robots_mio'
    with open(source_folder / 'robot_names.json') as file:
        robot_list = json.load(file)
    
    num_robs = len(robot_list)
    
    num_module_3 = []
    num_module_4 = []
    num_module_5 = []
    num_module_6 = []
    num_module_7 = []
    num_module_8 = []
    num_module_9 = []
    num_module_10 = []
    num_module_11 = []
    num_module_12 = []

    num_joint_1 = []
    num_joint_2 = []
    num_joint_3 = []
    num_joint_4 = []
    num_joint_5 = []
    num_joint_6 = []

    rob_dict = {
        'module_3': num_module_3,
        'module_4': num_module_4,
        'module_5': num_module_5, 
        'module_6': num_module_6,
        'module_7': num_module_7,
        'module_8': num_module_8,
        'module_9': num_module_9,
        'module_10': num_module_10,
        'module_11': num_module_11,
        'module_12': num_module_12,

        'joint_1': num_joint_1,
        'joint_2': num_joint_2,
        'joint_3': num_joint_3,
        'joint_4': num_joint_4,
        'joint_5': num_joint_5,
        'joint_6': num_joint_6,
    }

    for i, robot_id in enumerate(robot_list):
        assembly_file = source_folder / f'Assembly_r:{robot_id}.pickle'
        assembly = np.load(assembly_file, allow_pickle=True)

        # group according to num of modules
        num_module = len(assembly['moduleOrder'])
        rob_dict[f'module_{num_module}'].append(robot_id)

        # group according to num of joints
        nJoints = 0
        for module in assembly['moduleOrder']:
            if 'J' in module:
                nJoints += 1

        rob_dict[f'joint_{nJoints}'].append(robot_id)

        if i%(round(num_robs/100)) == 0:
            print(f'Progress {round(i/round(num_robs/100))}%')

    rob_summary = {
        'module_3': len(num_module_3),
        'module_4': len(num_module_4),
        'module_5': len(num_module_5), 
        'module_6': len(num_module_6),
        'module_7': len(num_module_7),
        'module_8': len(num_module_8),
        'module_9': len(num_module_9),
        'module_10': len(num_module_10),
        'module_11': len(num_module_11),
        'module_12': len(num_module_12),

        'joint_1': len(num_joint_1),
        'joint_2': len(num_joint_2),
        'joint_3': len(num_joint_3),
        'joint_4': len(num_joint_4),
        'joint_5': len(num_joint_5),
        'joint_6': len(num_joint_6),
    }

    with open(target_folder / 'rob_dict.json', 'w') as file:
        json.dump(rob_dict, file)

    with open(target_folder / 'rob_summary.json', 'w') as file:
        json.dump(rob_summary, file)


def create_even_distribute_subsets(num, target_folder, source_file=None):
    """
    1 joint: 10%
    2 joint: 10%
    3 joint: 20%
    4 joint: 20%
    5 joint: 20%
    6 joint: 20%
    """
    subset_list_train = []
    subset_list_test = []
    num_list = [num*0.1, num*0.1, num*0.2, num*0.2, num*0.2, num*0.2]
    if source_file is None:
        source_file = Path(__file__).resolve().parent / 'robots_mio_info' / 'rob_dict.json'
    
    with open(source_file) as file:
        robot_dict = json.load(file)

    for i, num in enumerate(num_list):
        # randomly selected robots from robots with a certain number of joints
        num = int(num)
        pool = robot_dict[f'joint_{i+1}']
        selected_ind = np.random.choice(np.arange(len(pool)), size=num, replace=False)

        # ensure train set and test set have completely different samples
        for idx in selected_ind[:int(num*0.8)]:
            subset_list_train.append(pool[idx])
        for idx in selected_ind[int(num*0.8):]:
            subset_list_test.append(pool[idx])
        
        print(f'Samples with joint {i+1} are added')

    with open(target_folder / 'train.json', 'w') as file:
        json.dump(subset_list_train, file)

    with open(target_folder / 'test.json', 'w') as file:
        json.dump(subset_list_test, file)


if __name__ == '__main__':
    #DATA_DIR = Path(__file__).resolve().parent / 'robots_mio' / 'robots_mio'
    DATA_DIR = Path(__file__).resolve().parent / 'robots_10k'
    TARGET_LIST_DIR = Path(__file__).resolve().parent / 'robots_10k_info'
    #TARGET_LIST_DIR = Path(__file__).resolve().parent / 'robots_mio_info'

    if not TARGET_LIST_DIR.exists():
        TARGET_LIST_DIR.mkdir()
    
    #select_rob_with_valid_manip_idx(DATA_DIR, TARGET_LIST_DIR)    
    #create_robot_dict(DATA_DIR, TARGET_LIST_DIR)

    TARGET_SUBSET_2K= Path(__file__).resolve().parent / 'robots_mio_subset' / 'robots_2k'

    if not TARGET_SUBSET_2K.exists():
        TARGET_SUBSET_2K.mkdir(parents=True)
        
    create_even_distribute_subsets(2000, TARGET_SUBSET_2K)