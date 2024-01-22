import uuid
import time
import json
import random
import itertools
from pathlib import Path
from parameterized_modules import *


def count_joint(module_ids):
    n_j = 0
    for id in module_ids:
        if 'J' in id:
            n_j += 1
    
    return n_j


def gen_rob_topology_only_o_j(storage_folder):
    """
    - only 1 I-Link, 1 L-link, 1 O-Joint in the db
    - 3-6 DOF robs
        3-4 DOF: (J-L_Group) * (n_dof-1) + J; L group contains 0-2 link(s)
        5-6 DOF: (J-L_Group) * (n_dof-1) + J; L group contains 0-1 link
    """
    STORAGE_FOLDER = storage_folder

    start_time = time.time()
    group_3_dof = [['J1','I1',], ['J1','L1',], ['J1',], 
                   ['J1','I1', 'I1'], ['J1','I1','L1'], ['J1','L1','I1']]
    group_4_dof = [('J1','I1',), ('J1','L1',), ('J1',), ('J1','I1','L1')]
    group_5_6_dof = [('J1','I1',), ('J1','L1',), ('J1',)]

    all_3_dof_asmbs = []
    for group in itertools.product(group_3_dof, repeat=2):
        module_list = [item for subgroup in group for item in subgroup]
        asmb = ['B',] + module_list + ['J1','eef']
        all_3_dof_asmbs.append(asmb)
        asmb_w_l = ['B', 'L1'] + module_list + ['J1','eef']
        all_3_dof_asmbs.append(asmb_w_l)

    all_4_dof_asmbs = []
    for group in itertools.product(group_4_dof, repeat=3):
        module_list = [item for subgroup in group for item in subgroup]
        asmb = ['B',] + module_list + ['J1','eef']
        all_4_dof_asmbs.append(asmb)
        asmb_w_l = ['B', 'L1'] + module_list + ['J1','eef']
        all_4_dof_asmbs.append(asmb_w_l)

    all_5_dof_asmbs = []
    all_6_dof_asmbs = []
    for num in range(4,6):
        for group in itertools.product(group_5_6_dof, repeat=num):
            module_list = [item for subgroup in group for item in subgroup]
            asmb = ['B',] + module_list + ['J1','eef']
            if num == 4:
                asmb_w_l = ['B', 'L1'] + module_list + ['J1','eef']
                all_5_dof_asmbs.append(asmb)
                all_5_dof_asmbs.append(asmb_w_l)
            if num == 5:
                all_6_dof_asmbs.append(asmb)

    total_time = time.time() - start_time
    
    
    asmb_list = all_3_dof_asmbs + all_4_dof_asmbs + all_5_dof_asmbs + all_6_dof_asmbs
    info_topo = {
                '3 DOF': len(all_3_dof_asmbs),
                '4 DOF': len(all_4_dof_asmbs),
                '5 DOF': len(all_5_dof_asmbs),
                '6 DOF': len(all_6_dof_asmbs),
                'time(s)': round(total_time, 4)
                }
    print(f"num of 3-dof topo is {len(all_3_dof_asmbs)}\n \
            num of 4-dof topo is {len(all_4_dof_asmbs)}\n \
            num of 5-dof topo is {len(all_5_dof_asmbs)}\n \
            num of 6-dof topo is {len(all_6_dof_asmbs)}\n")
    
    with open(STORAGE_FOLDER / 'asmb_topo_list.json', 'w') as file:
        json.dump(asmb_list, file)
    with open(STORAGE_FOLDER / 'info_num_topo.json', 'w') as file:
        json.dump(info_topo, file)

    return asmb_list

def rob_creation(topo_list:list, lengths_i_link:list, lengths_l_link:list, save_folder, info_topo:dict=None):
    """
    - geometry configuration
    - distribute uuid
    - map of uuid to dict containing geometry and topology of a rob
    - map of #joints to list of uuids
    - map of geom config to lists of uuid
    """

    map_uuid_to_rob = {} # map 1
    map_geom_to_robs = {} # map 2
    map_n_joints_to_robs = {} # map 3
    

    if info_topo is not None:
        num_3_dof = info_topo['3 DOF']
        num_4_dof = info_topo['4 DOF']
        num_5_dof = info_topo['5 DOF']
        num_6_dof = info_topo['6 DOF']

    for length_i in lengths_i_link:
        for lengths_l in lengths_l_link:
            map_geom_to_robs.update({f'i_{length_i}_l_{lengths_l[0]}_{lengths_l[1]}': []}) # New geom
            for i, topo in enumerate(topo_list):
                rob_uuid = str(uuid.uuid4())
                # map 1
                map_uuid_to_rob.update({rob_uuid: {
                    'topo': topo,
                    'i_length': length_i,
                    'l_lengths': lengths_l
                }})

                # map 2
                map_geom_to_robs[f'i_{length_i}_l_{lengths_l[0]}_{lengths_l[1]}'].append(rob_uuid)

                # map 3
                if info_topo is not None:
                    if i<num_3_dof:
                        num_j = 3
                    elif i<(num_3_dof + num_4_dof):
                        num_j = 4
                    elif i<(num_3_dof + num_4_dof + num_5_dof):
                        num_j = 5
                    elif i<(num_3_dof + num_4_dof + num_5_dof + num_6_dof):
                        num_j = 6
                else:
                    num_j = count_joint(topo)

                try:
                    map_n_joints_to_robs[f'{num_j} DOF'].append(rob_uuid)
                except: # first rob of with a certain DOF
                    map_n_joints_to_robs.update({f'{num_j} DOF': []})
                    map_n_joints_to_robs[f'{num_j} DOF'].append(rob_uuid)
        
    # use assertion for verification:
    test_num_dof = random.choice([3,4,5,6])
    for rob_id in map_n_joints_to_robs[f'{test_num_dof} DOF']:
        topology = map_uuid_to_rob[rob_id]['topo']
        num_joint = count_joint(topology)
        assert(num_joint==test_num_dof)

    test_i_length = random.choice(lengths_i_link)
    test_l_lenghts = random.choice(lengths_l_link)
    test_geom = f'i_{test_i_length}_l_{test_l_lenghts[0]}_{test_l_lenghts[1]}'
    for rob_id in map_geom_to_robs[test_geom]:
        i_length = map_uuid_to_rob[rob_id]['i_length']
        l_lenghts = map_uuid_to_rob[rob_id]['l_lengths']
        assert(i_length==test_i_length)
        assert(l_lenghts==test_l_lenghts)

    with open(save_folder / 'map_uuid_to_rob.json', 'w') as file:
        json.dump(map_uuid_to_rob, file)

    with open(save_folder / 'map_geom_to_robs.json', 'w') as file:
        json.dump(map_geom_to_robs, file)

    with open(save_folder / 'map_n_joints_to_robs.json', 'w') as file:
        json.dump(map_n_joints_to_robs, file)


def train_test_split(j_ids_map:dict, nums_test_samples:dict, save_folder):
    """
    The input should be a rob dict categorized by num of joints
    """
    try:
        assert(len(j_ids_map)==len(nums_test_samples))
    except AssertionError:
        raise ValueError(f'The dataset has {len(j_ids_map)} joint groups, \
                         but only {len(nums_test_samples)} sample factors')
    
    train_rob_ids = set()
    test_rob_ids = set()
    for n_joint, ids in j_ids_map.items():
        test_size = nums_test_samples[n_joint]
        test_rob_ids_joint = random.sample(ids, test_size)
        all_ids_joint= set(ids)
        test_rob_ids_joint = set(test_rob_ids_joint)
        # ensure there is no repeated sampling
        assert(len(test_rob_ids_joint)==test_size)
        train_rob_ids_joint = all_ids_joint - test_rob_ids_joint
        train_rob_ids = train_rob_ids | train_rob_ids_joint
        test_rob_ids = test_rob_ids | test_rob_ids_joint
    
    train_rob_ids = tuple(train_rob_ids)
    test_rob_ids = tuple(test_rob_ids)

    with open(save_folder / 'train_robs.json', "w") as file:
        json.dump(train_rob_ids, file)
    with open(save_folder / 'test_robs.json', "w") as file:
        json.dump(test_rob_ids, file)


def gen_encoding(rob_ids, id_rob_map, db, save_folder):
    """
    The links and joints in the db should be parameterized modules
    So far only for db with 1 I-link, 1 L-link, and 1 O-joint
    """
    i_link = db.by_id['I1']
    l_link = db.by_id['L1']

    start_time = time.time()
    for rob_id in rob_ids:
        rob_topo = id_rob_map[rob_id]['topo']
        i_length = id_rob_map[rob_id]['i_length']
        l_lengths = id_rob_map[rob_id]['l_lengths']
        i_link.resize((i_link.radius, i_length))
        l_link.resize((l_link.radius, l_lengths[0], l_lengths[1]))

        embeddings = assembly_encoding_from_parameterized(db, assembly_ids=rob_topo)

        # use assertion to make sure correct encodings
        for i, module in enumerate(rob_topo):
            if 'I' in module:
                assert(embeddings[i][6]==i_length)
                assert(embeddings[i][2]==1)
            if 'L' in module:
                assert(embeddings[i][6]==l_lengths[0])
                assert(embeddings[i][7]==l_lengths[1])
                assert(embeddings[i][1]==1)

        file_path = save_folder / f'input_embeddings_{rob_id}.npy'
        np.save(file_path, embeddings)

    total_time = round((time.time() - start_time), 2)
    print(f'It costs {total_time}s to generate {len(rob_ids)} robot embeddings')
        

if __name__ == '__main__':
    #asmb_list = gen_rob_topology_only_o_j()
    lengths_i_link = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]
    lengths_l_link = [(0.3, 0.7), (0.5, 0.5), (0.8, 0.4)]

    MAIN_FOLDER = Path(__file__).resolve().parent.parent.parent
    STORAGE_FOLDER = MAIN_FOLDER / 'dataset' / 'only_o_j_3_6_DOF'
    #rob_creation(topo_list=asmb_list, 
    #             lengths_i_link=lengths_i_link, 
    #             lengths_l_link=lengths_l_link,
    #             save_folder=STORAGE_FOLDER)

    with open(STORAGE_FOLDER / 'map_n_joints_to_robs.json', 'r') as file:
        j_map = json.load(file)

    num_test_samples = {'3 DOF': 200, '4 DOF': 400, '5 DOF': 400, '6 DOF': 1000}
    #train_test_split(j_map, num_test_samples, STORAGE_FOLDER)

    with open(STORAGE_FOLDER / 'train_robs.json') as file:
        train_rob_ids = json.load(file)

    with open(STORAGE_FOLDER / 'test_robs.json') as file:
        test_rob_ids = json.load(file)
    
    with open(STORAGE_FOLDER / 'map_uuid_to_rob.json') as file:
        rob_dict = json.load(file)

    TRAIN_FOLDER = STORAGE_FOLDER / 'train'
    TRAIN_FOLDER.mkdir(exist_ok=True)
    db = get_parameterized_db(straight_joint=False)
    #gen_encoding(rob_ids=train_rob_ids, id_rob_map=rob_dict, save_folder=TRAIN_FOLDER, db=db)

    TEST_FOLDER = STORAGE_FOLDER / 'test'
    TEST_FOLDER.mkdir(exist_ok=True)
    gen_encoding(rob_ids=test_rob_ids, id_rob_map=rob_dict, save_folder=TEST_FOLDER, db=db)
