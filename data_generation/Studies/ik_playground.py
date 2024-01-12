"""
Sample robot: 3e9f6910-f1dc-454f-be69-ec54b006312d
topo: 'B', 'J1', 'L1', 'J1', 'I1', 'J1', 'I1', 'J1', 'L1', 'J1', 'I1', 'J1', 'eef'
geometry: 'i_length': 0.9, 'l_lengths': [0.3, 0.7]
"""


import numpy as np
import pandas as pd
import json
import time
from pathlib import Path
from timor.utilities.tolerated_pose import ToleratedPose, Transformation
from timor.task import Tolerance
from timor.utilities.dtypes import IKMeta

DATA_GEN_FOLDER = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(DATA_GEN_FOLDER))
from RobotsGen.parameterized_modules import *

DATA_FOLDER = DATA_GEN_FOLDER.parent / 'dataset' / 'only_o_j_3_6_DOF' / 'train'
ROB_ID = '3e9f6910-f1dc-454f-be69-ec54b006312d'
with open(DATA_FOLDER.parent / 'map_uuid_to_rob.json') as file:
    rob_dict = json.load(file)

# Build Robot
RADIUS = 0.05
rob_topo = rob_dict[ROB_ID]['topo']
rob_i_length = rob_dict[ROB_ID]['i_length']
rob_l_lengths = rob_dict[ROB_ID]['l_lengths']
db = get_parameterized_db(straight_joint=False)
i_link = db.by_id['I1']
l_link = db.by_id['L1']
joint = db.by_id['J1']
i_link.resize((RADIUS, rob_i_length))
l_link.resize ((RADIUS, rob_l_lengths[0], rob_l_lengths[1]))
joint.resize((RADIUS, 0.35, 0.5))
robot = convert_assembly_list_to_pin_rob(rob_topo, db)

ws_df = pd.read_parquet(DATA_FOLDER / f'rob_df_{ROB_ID}.parquet')
unreachable_points = np.load(DATA_FOLDER / f'unreachable_points_{ROB_ID}.npz', allow_pickle=True)
unreachable_points = unreachable_points['arr_0']

detected_points = np.stack(ws_df['cartesian_pos'].dropna())
joint_configs = ws_df['joint_space'][ws_df['self_colli']==0].reset_index(drop=True)
orientations =  np.stack(ws_df['roto_axis'].dropna())
# For broadcasting
detected_points_reshaped = detected_points.T.reshape(1,3,-1).astype(np.float32)
unreachable_points_reshaped = unreachable_points[:,:,np.newaxis].astype(np.float32)
# To compute the euclidean distances between each unreachable points 
# and its closest detected reachable point
print('Start to compute distance')
start_time = time.time()
# For the trial code to test functionality, 
# I just take 50000 points here as example to avoid extremly long computation time
# TODO: for loop to split the unreachable points array to avoid extremly large array when broadcasting
#distances = np.linalg.norm(unreachable_points_reshaped[:50000] - detected_points_reshaped, axis=1, ord=2)
np.random.seed(4321)
selected_unre_p_ind = np.random.choice(np.arange(unreachable_points.shape[0]), size=50000, replace=False)
selected_unre_p = unreachable_points_reshaped[selected_unre_p_ind]
distances = np.linalg.norm(selected_unre_p - detected_points_reshaped, axis=1, ord=2)
total_time = time.time()-start_time
print(f'It takes {round(total_time,2)}s to compute the closest distance for 50000 unreachable points')
closest_dist = np.min(distances, axis=1)
closest_point_ids = np.argmin(distances, axis=1)
ik_order = np.argsort(closest_dist)
assert(closest_dist[ik_order[0]]==np.min(closest_dist))

tolerance = Tolerance.CartesianSpheric(r=(0, 0.01))
#print(tolerance)
num_ok = 0
start_time = time.time()
for i in range(50000):
    most_possible_misclf_point = np.squeeze(selected_unre_p[ik_order[i]].astype(np.float32))
    #print(f'unreachable points {most_possible_misclf_point}')
    its_closest_point = detected_points[closest_point_ids[ik_order[i]]].astype(np.float32)
    assert((np.linalg.norm(most_possible_misclf_point-its_closest_point,ord=2)-closest_dist[ik_order[i]])<1e-4)
    #q_init = joint_configs.loc[closest_point_ids[ik_order[i]]]
    q_init = robot.random_configuration()
    orientation = orientations[closest_point_ids[ik_order[i]]]
    init_tcp = np.concatenate((orientation, most_possible_misclf_point))
    robot.update_configuration(q_init)
    tcp_pose = robot.fk().projection.cartesian
    """ try :
        assert(np.all((np.round(tcp_pose,3).astype(np.float32)-its_closest_point)<1e-2))
    except AssertionError:
        print(np.round(tcp_pose,3).astype(np.float32))
        print(its_closest_point)"""
    tcp = Transformation.from_translation(most_possible_misclf_point)
    #tcp = Transformation.from_roto_translation_vector(init_tcp)
    t_pose = ToleratedPose(tcp, tolerance=tolerance)
    error_mask = [True, True, True, False, False, False]
    ik_meta = IKMeta(dof=6, max_iter=30)
    ik_q, ok = robot.ik_jacobian(t_pose, info = ik_meta, q_init=q_init, error_term_mask=error_mask, convergence_threshold=1e-4)
    if ok:
        print(f'point {most_possible_misclf_point} is misclassified')
        print(f'Its closest point is {its_closest_point}')
        print(f'the distance between it and its closest point is {closest_dist[ik_order[i]]}')
        robot.update_configuration(ik_q)
        print(f'The found tcp position by ik is {robot.fk().projection.cartesian}')
        num_ok+=1
    
total_time = time.time() - start_time
print(f'The number of misclassified points is {num_ok}')
print(f'It costs {np.round(total_time,2)}s to compute ik of 50000 points')
    