import json
import random
from datetime import datetime as dt
from pathlib import Path

DATA_FOLDER = Path(__file__).resolve().parent.parent.parent \
    / 'dataset' / 'only_o_j_3_6_DOF_v2'

with open(DATA_FOLDER / 'map_geom_to_robs.json') as file:
    geom_group = json.load(file)
with open(DATA_FOLDER / 'map_n_joints_to_robs.json') as file:
    joint_group = json.load(file)
with open(DATA_FOLDER / 'map_uuid_to_rob.json') as file:
    uuid_rob_map = json.load(file)
with open(DATA_FOLDER / 'train_robs.json') as file:
    train_robs = json.load(file)


for n_dof in range(3,7):
    STORAGE_FOLDER = Path(__file__).resolve().parent / 'selected_robs' / f'dof_{n_dof}'
    STORAGE_FOLDER.mkdir(exist_ok=True, parents=True)
    while True:
        selected_rob_spec_dof = random.choice(joint_group[f'{n_dof} DOF'])
        # ensure the selected rob is in the train set
        if selected_rob_spec_dof in train_robs:
            break

    # Same Topo different Geos
    rob_spec_DOF_topo = uuid_rob_map[selected_rob_spec_dof]['topo']
    same_topo_robs = [rob_id for rob_id, configs in uuid_rob_map.items() \
                    if ('topo', rob_spec_DOF_topo) in configs.items()]
    while True:
        selected_rob_w_diff_geom = random.choice(same_topo_robs)
        if (selected_rob_w_diff_geom!=selected_rob_spec_dof) and \
            (selected_rob_w_diff_geom in train_robs):
            break

    # Same Geo different Topo
    rob_i_length = uuid_rob_map[selected_rob_spec_dof]['i_length']
    rob_l_lengths = uuid_rob_map[selected_rob_spec_dof]['l_lengths']
    same_geom_robs = [rob_id for rob_id, configs in uuid_rob_map.items() \
                    if (('i_length', rob_i_length) in configs.items()) and \
                        (('l_lengths', rob_l_lengths) in configs.items())]

    robs_spec_DOF_set = set(joint_group[f'{n_dof} DOF'])
    same_geom_robs = set(same_geom_robs)
    same_geom_robs_spec_dof = robs_spec_DOF_set & same_geom_robs

    while True:
        selected_rob_w_diff_topo = random.choice(list(same_geom_robs_spec_dof))
        if (selected_rob_w_diff_topo != selected_rob_spec_dof) and \
            (selected_rob_w_diff_topo in train_robs):
            break

    # Verification
    print(uuid_rob_map[selected_rob_spec_dof])
    print(uuid_rob_map[selected_rob_w_diff_geom])
    print(uuid_rob_map[selected_rob_w_diff_topo])

    selected_robs_spec_dof = [selected_rob_spec_dof, 
                        selected_rob_w_diff_geom, 
                        selected_rob_w_diff_topo]

    with open(STORAGE_FOLDER / f"robs_{dt.now().strftime('%Y-%m-%d_%H:%M:%S')}.json", 'w') as file:
        json.dump(selected_robs_spec_dof, file)
