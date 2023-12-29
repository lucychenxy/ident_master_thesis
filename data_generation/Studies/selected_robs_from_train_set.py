import json
import random
from pathlib import Path

DATA_FOLDER = Path(__file__).resolve().parent.parent.parent \
    / 'dataset' / 'only_o_j_3_6_DOF'

STORAGE_FOLDER = Path(__file__).resolve().parent

with open(DATA_FOLDER / 'map_geom_to_robs.json') as file:
    geom_group = json.load(file)
with open(DATA_FOLDER / 'map_n_joints_to_robs.json') as file:
    joint_group = json.load(file)
with open(DATA_FOLDER / 'map_uuid_to_rob.json') as file:
    uuid_rob_map = json.load(file)
with open(DATA_FOLDER / 'train_robs.json') as file:
    train_robs = json.load(file)

# ----- 4 DOF -----
while True:
    selected_rob_4_dof = random.choice(joint_group['4 DOF'])
    # ensure the selected rob is in the train set
    if selected_rob_4_dof in train_robs:
        break

# Same Topo different Geos
rob_4_DOF_topo = uuid_rob_map[selected_rob_4_dof]['topo']
same_topo_robs = [rob_id for rob_id, configs in uuid_rob_map.items() \
                  if ('topo', rob_4_DOF_topo) in configs.items()]
while True:
    selected_rob_w_diff_geom_4_dof = random.choice(same_topo_robs)
    if (selected_rob_w_diff_geom_4_dof!=selected_rob_4_dof) and \
        (selected_rob_w_diff_geom_4_dof in train_robs):
        break

# Same Geo different Topo
rob_4_DOF_i_length = uuid_rob_map[selected_rob_4_dof]['i_length']
rob_4_DOF_l_lengths = uuid_rob_map[selected_rob_4_dof]['l_lengths']
same_geom_robs = [rob_id for rob_id, configs in uuid_rob_map.items() \
                  if (('i_length', rob_4_DOF_i_length) in configs.items()) and \
                      (('l_lengths', rob_4_DOF_l_lengths) in configs.items())]

robs_4_DOF_set = set(joint_group['4 DOF'])
same_geom_robs = set(same_geom_robs)
same_geom_robs_4_DOF = robs_4_DOF_set & same_geom_robs

while True:
    selected_rob_w_diff_topo_4_DOF = random.choice(list(same_geom_robs_4_DOF))
    if (selected_rob_w_diff_topo_4_DOF != selected_rob_4_dof) and \
        (selected_rob_w_diff_topo_4_DOF in train_robs):
        break

# Verification
print(uuid_rob_map[selected_rob_4_dof])
print(uuid_rob_map[selected_rob_w_diff_geom_4_dof])
print(uuid_rob_map[selected_rob_w_diff_topo_4_DOF])

selected_robs_4_dof = [selected_rob_4_dof, 
                       selected_rob_w_diff_geom_4_dof, 
                       selected_rob_w_diff_topo_4_DOF]

with open(STORAGE_FOLDER / 'selected_robs_4_dof_train_set.json', 'w') as file:
    json.dump(selected_robs_4_dof, file)

    
# ----- 6 DOF -----
while True:
    selected_rob_6_dof = random.choice(joint_group['6 DOF'])
    # ensure the selected rob is in the train set
    if selected_rob_6_dof in train_robs:
        break

# Same Topo different Geos
rob_6_DOF_topo = uuid_rob_map[selected_rob_6_dof]['topo']
same_topo_robs = [rob_id for rob_id, configs in uuid_rob_map.items() \
                  if ('topo', rob_6_DOF_topo) in configs.items()]
while True:
    selected_rob_w_diff_geom_6_dof = random.choice(same_topo_robs)
    if (selected_rob_w_diff_geom_6_dof!=selected_rob_6_dof) and \
        (selected_rob_w_diff_geom_6_dof in train_robs):
        break

# Same Geo different Topo
rob_6_DOF_i_length = uuid_rob_map[selected_rob_6_dof]['i_length']
rob_6_DOF_l_lengths = uuid_rob_map[selected_rob_6_dof]['l_lengths']
same_geom_robs_6_DOF = [rob_id for rob_id, configs in uuid_rob_map.items() \
                  if (('i_length', rob_6_DOF_i_length) in configs.items()) and \
                      (('l_lengths', rob_6_DOF_l_lengths) in configs.items())]

robs_6_DOF_set = set(joint_group['6 DOF'])
same_geom_robs_6_DOF = set(same_geom_robs_6_DOF)
same_geom_robs_6_DOF = robs_6_DOF_set & same_geom_robs_6_DOF

while True:
    selected_rob_w_diff_topo_6_DOF = random.choice(list(same_geom_robs_6_DOF))
    if (selected_rob_w_diff_topo_6_DOF != selected_rob_6_dof) and \
        (selected_rob_w_diff_topo_6_DOF in train_robs):
        break

# Verification
print(uuid_rob_map[selected_rob_6_dof])
print(uuid_rob_map[selected_rob_w_diff_geom_6_dof])
print(uuid_rob_map[selected_rob_w_diff_topo_6_DOF])

selected_robs_6_dof = [selected_rob_6_dof, 
                       selected_rob_w_diff_geom_6_dof, 
                       selected_rob_w_diff_topo_6_DOF]

with open(STORAGE_FOLDER / 'selected_robs_6_dof_train_set.json', 'w') as file:
    json.dump(selected_robs_6_dof, file)