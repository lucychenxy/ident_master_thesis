import timor
import time
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pinocchio as pin
import math
from tqdm import tqdm
from pathlib import Path
from timeit import default_timer as timer
from timor.Robot import PinRobot
from RobotsGen.parameterized_modules import convert_assembly_list_to_pin_rob
from Studies.generate_sample_robs import get_db
from datetime import datetime as dt
from timor.utilities import prebuilt_robots
from timor.utilities.tolerated_pose import ToleratedPose, Transformation
from timor.task import Tolerance
from timor.utilities.dtypes import IKMeta
from utils import round_to_customer_unit


def convert_coordi_array_to_set(coordis:np.array):
    list_coordis = [row for row in coordis]

    return set(map(tuple, list_coordis))


def compute_cartesian_manip(robot: PinRobot) -> float:
    # use frame Jacobian instead of joint Jacobian in pinocchio to compute the velocity of tcp
    J = pin.computeFrameJacobian(robot.model, robot.data, robot.q, robot.tcp) 
    J = J[:3, :]  # cartesian_manip for robots with dof smaller than 6
    manip = np.sqrt(np.linalg.det(J @ J.T))

    if math.isnan(manip):
        manip = 0

    return manip

def compute_6d_manip(robot: PinRobot) -> float:
    # use frame Jacobian instead of joint Jacobian in pinocchio to compute the velocity of tcp
    J = pin.computeFrameJacobian(robot.model, robot.data, robot.q, robot.tcp) 
    manip = np.sqrt(np.linalg.det(J @ J.T))

    if math.isnan(manip):
        manip = 0

    return manip


def compute_expo_avg(num, num_prev, avg, factor=0.8):
    avg = factor * (num-num_prev) + (1-factor) * (avg)
    num_prev = num

    return avg, num_prev


def ws_gen(robot, num_config_max=200000, num_config_unit=20000, cartesian_manip = True, ik=False, 
           save = True, sav_folder = None, verbose=False, seed=None):
    columns = ['joint_space', 'roto_axis', 'cartesian_pos', 'self_colli', 'manip_index']
    rob_df = pd.DataFrame(columns=columns)

    # ----- STEP 1: FK -----
    start_time_fk = time.time()
    joint_space = []
    roto_axis = []
    cartesian_pos = []
    self_colli = []
    manip_idx = []
    avg_incr_grids = 0
    num_grid_previous = 0

    if verbose:
        config_iter_obj = tqdm(range(int(num_config_max)), desc='Generating configs')
    else: 
        config_iter_obj = range(int(num_config_max))

    if seed is None:
        rng = None
    else:
        rng = np.random.default_rng(seed=seed) 
    
    for config_idx in config_iter_obj:
        # Compute exponential average
        if (config_idx+1) % num_config_unit == 0:
            pure_cartesian_pos = np.stack([x for x in cartesian_pos if not isinstance(x, float)])
            grid_cartesian_pos = np.unique(np.round(pure_cartesian_pos, 1), axis=0)
            num_grid = grid_cartesian_pos.shape[0]
            avg_incr_grids, num_grid_previous = compute_expo_avg(num_grid, num_grid_previous, avg_incr_grids)
            
            if avg_incr_grids < (num_config_unit*0.1):
                break
        
        random_c = robot.random_configuration(rng=rng)
        # round figures to reduce memory cost when saving files in parquet.
        random_c = np.round(random_c,3)
        robot.update_configuration(random_c)
        joint_space.append(random_c)
            
        if not robot.has_self_collision():
            robFk = robot.fk()
            eef = robFk.projection.roto_translation_vector
            # To save memory
            eef = eef.astype(np.float32)

            roto_axis.append(eef[:3])
            cartesian_pos.append(eef[3:])
            self_colli.append(0)
            if cartesian_manip:
                manip_idx.append(compute_cartesian_manip(robot))
            else:
                manip_idx.append(np.round(robot.manipulability_index(), 3))


        else:  
            roto_axis.append(float('nan'))
            cartesian_pos.append(float('nan'))
            self_colli.append(1)
            manip_idx.append(float('nan'))

    rob_df['joint_space'] = joint_space
    rob_df['roto_axis'] = roto_axis
    rob_df['cartesian_pos'] = cartesian_pos
    rob_df['self_colli'] = self_colli
    rob_df['manip_index'] = manip_idx

    del joint_space, roto_axis, cartesian_pos, self_colli, manip_idx

    # ----- STEP 2: Add unreachable points -----

    # determine the bounding box of the WS
    pos_rob_array = np.stack(rob_df['cartesian_pos'].dropna())
    # TODO: need a more precise rounding otherwise the self-collsion region around origin cannot be detected
    pos_rob_array = np.round(pos_rob_array, 1).astype(np.float16)
    pos_rob_array = np.unique(pos_rob_array, axis=0)
    maxs = np.max(pos_rob_array, axis=0)
    mins = np.min(pos_rob_array, axis=0)
    
    x_range = np.arange(mins[0]-0.2, maxs[0]+0.3, 0.1)  # Range for x
    y_range = np.arange(mins[1]-0.2, maxs[1]+0.3, 0.1)  # Range for y
    z_range = np.arange(mins[2]-0.2, maxs[2]+0.3, 0.1)  # Range for z

    # Create grids for x and y coordinates
    x, y, z = np.meshgrid(x_range, y_range, z_range)

    # Stack x and y grids to form the 3D array
    grid_coordis = np.stack((x, y, z), axis=-1).reshape(-1,3)
    grid_coordis = np.round(grid_coordis, 1).astype(np.float16) #To avoid numerical issue
    
    # To find the unreachable points
    grid_coordis_list = convert_coordi_array_to_set(grid_coordis)
    pos_rob_list = convert_coordi_array_to_set(pos_rob_array)
    unreachable = grid_coordis_list-pos_rob_list
    unreachable = np.stack([np.array(arr) for arr in unreachable]).astype(np.float16)

    total_time_fk = time.time() - start_time_fk
    time_logging = [total_time_fk,]

    # For individual analysis
    if verbose:
        print(f'The total time for generating ws with \
              {int(config_idx+1)} configs using fk is {round(total_time_fk, 2)}s')

    # ----- STEP 3: IK (only for test samples) -----
    # TODO: IK 


    if save:
        rob_df.to_parquet(sav_folder / 'robot_df.parquet', compression='gzip') # , compression='gzip'
        np.savez(sav_folder / 'unreachable.npz', arr=unreachable)

    return rob_df, unreachable, time_logging


def ws_gen_train_set(robot, num_config_max=200000, num_config_unit=20000, cartesian_manip = True,
           save = True, sav_folder = None, verbose=False, seed=None):
    columns = ['joint_space', 'roto_axis', 'cartesian_pos', 'self_colli', 'manip_index']
    rob_df = pd.DataFrame(columns=columns)

    # ----- STEP 1: FK -----
    start_time_fk = time.time()
    joint_space = []
    roto_axis = []
    cartesian_pos = []
    self_colli = []
    manip_indices = []
    avg_incr_grids = 0
    num_grid_previous = 0

    if verbose:
        config_iter_obj = tqdm(range(int(num_config_max)), desc='Generating configs')
    else: 
        config_iter_obj = range(int(num_config_max))

    if seed is None:
        rng = None
    else:
        rng = np.random.default_rng(seed=seed)

    manip_func = {True: compute_cartesian_manip,
                  False: compute_6d_manip
                }
    
    for config_idx in config_iter_obj:
        # Compute exponential average
        if (config_idx+1) % num_config_unit == 0:
            pure_cartesian_pos = np.stack(cartesian_pos)
            grid_cartesian_pos = np.unique(np.round(pure_cartesian_pos, 1), axis=0)
            num_grid = grid_cartesian_pos.shape[0]
            avg_incr_grids, num_grid_previous = compute_expo_avg(num_grid, num_grid_previous, avg_incr_grids)
            
            if avg_incr_grids < (num_config_unit * 0.1):
                break
        
        random_c = robot.random_configuration(rng=rng)
        # round figures to reduce memory cost when saving files in parquet.
        random_c = np.round(random_c,3)
        robot.update_configuration(random_c)
        joint_space.append(random_c)
            
        robFk = robot.fk()
        eef = robFk.projection.roto_translation_vector
        # To save memory
        eef = eef.astype(np.float32)

        roto_axis.append(eef[:3])
        cartesian_pos.append(eef[3:])
        self_colli.append(robot.has_self_collision())
        manip_indices.append(manip_func[cartesian_manip](robot).astype(np.float32))

    rob_df['joint_space'] = joint_space
    rob_df['roto_axis'] = roto_axis
    rob_df['cartesian_pos'] = cartesian_pos
    rob_df['self_colli'] = self_colli
    rob_df['manip_index'] = manip_indices

    del joint_space, roto_axis, cartesian_pos, self_colli, manip_indices

    total_time_fk = time.time() - start_time_fk
    time_logging = [total_time_fk,]

    # For individual analysis
    if verbose:
        print(f'The total time for generating ws with \
              {int(config_idx+1)} configs using fk is {round(total_time_fk, 2)}s')

    # ----- STEP 2: interpolate unreachable candidates -----

    # determine the bounding box of the WS
    GRID_UNIT = 0.05
    pos_rob_array = np.stack(rob_df['cartesian_pos'][rob_df['self_colli']==0])
    pos_rob_array = round_to_customer_unit(pos_rob_array, GRID_UNIT) #np.round(pos_rob_array, 1)
    pos_rob_array = np.round(np.unique(pos_rob_array, axis=0), 2).astype(np.float16)
    maxs = np.max(pos_rob_array, axis=0)
    mins = np.min(pos_rob_array, axis=0)
    
    x_range = np.arange(mins[0]-0.2, maxs[0]+0.3, GRID_UNIT)  # Range for x
    y_range = np.arange(mins[1]-0.2, maxs[1]+0.3, GRID_UNIT)  # Range for y
    z_range = np.arange(mins[2]-0.2, maxs[2]+0.3, GRID_UNIT)  # Range for z

    # Create grids for x and y coordinates
    x, y, z = np.meshgrid(x_range, y_range, z_range)

    # Stack x and y grids to form the 3D array
    grid_coordis = np.stack((x, y, z), axis=-1).reshape(-1,3)
    grid_coordis = np.round(grid_coordis, 2).astype(np.float16) #To avoid numerical issue
    
    # To find the unreachable points
    grid_coordis_list = convert_coordi_array_to_set(grid_coordis)
    pos_rob_list = convert_coordi_array_to_set(pos_rob_array)
    unreachable_candidates = grid_coordis_list-pos_rob_list
    unreachable_candidates = np.stack([np.array(arr) for arr in unreachable_candidates]).astype(np.float16)

    del grid_coordis, grid_coordis_list, pos_rob_array, pos_rob_list


    # ----- STEP 3: IK -----
    """
    randomly sample 100k points from unreachable_candidate, 
    implement ik with random config initialization to alleviate misclassification
    """
    if seed is not None:
        np.random.seed(seed)
    selected_unre_p_ind = np.random.choice(np.arange(unreachable_candidates.shape[0]), size=50000, replace=False)
    selected_unre_p = unreachable_candidates[selected_unre_p_ind]

    tolerance = Tolerance.CartesianSpheric(r=(0, 0.01))
    start_time = time.time()
    misclf_ind = []
    num_ok = 0
    num_fk = rob_df.shape[0]
    for i in range(50000):
        q_init = robot.random_configuration()
        robot.update_configuration(q_init)
        #tcp_pose = robot.fk().projection.cartesian
        """ try :
            assert(np.all((np.round(tcp_pose,3).astype(np.float32)-its_closest_point)<1e-2))
        except AssertionError:
            print(np.round(tcp_pose,3).astype(np.float32))
            print(its_closest_point)"""
        tcp = Transformation.from_translation(selected_unre_p[i])
        t_pose = ToleratedPose(tcp, tolerance=tolerance)
        error_mask = [True, True, True, False, False, False]
        ik_meta = IKMeta(dof=6, max_iter=30)
        ik_q, ok = robot.ik_jacobian(t_pose, info = ik_meta, q_init=q_init, error_term_mask=error_mask, convergence_threshold=1e-4)
        if ok:
            print(f'point {selected_unre_p[i]} is misclassified')
            #print(f'Its closest point is {its_closest_point}')
            #print(f'the distance between it and its closest point is {closest_dist[ik_order[i]]}')
            robot.update_configuration(ik_q)
            print(f'The found tcp position by ik is {robot.fk().projection.cartesian}')
            misclf_ind.append(i)
            # TODO: edit the logging later to accelerate
            robot.update_configuration(np.round(ik_q, 3))
            robot_config = {
                'joint_space': np.round(ik_q, 3),
                'roto_axis': robot.fk().projection.axis_angles3,
                'cartesian_pos': robot.fk().projection.cartesian,
                'self_colli': robot.has_self_collision(),
                'manip_index': manip_func[cartesian_manip](robot).astype(np.float32)
            }
            rob_df.loc[num_fk+num_ok] = robot_config

            num_ok += 1            
        
    total_time = time.time() - start_time
    print(f'The number of misclassified points is {num_ok}')
    print(f'It costs {np.round(total_time,2)}s to compute ik of 50000 points')

    # delete the misclassified points in the unreachable candidates
    unreachable = np.delete(selected_unre_p, misclf_ind, axis=0)

    if save:
        rob_df.to_parquet(sav_folder / 'robot_df_w_ik.parquet', compression='gzip') # , compression='gzip'
        np.savez(sav_folder / 'unreachable_w_ik.npz', arr=unreachable)

    return rob_df, unreachable

if __name__ == '__main__':
    PATH_SAMPLE = Path(__file__).parent / 'RobotsGen' / 'sample_robot'
    with open(PATH_SAMPLE / 'sample_robs.json') as file:
        rob_list = json.load(file)
    db = get_db() #get_parameterized_db()
    sample_robot = convert_assembly_list_to_pin_rob(rob_list[1], db)

    ws_gen_train_set(sample_robot, num_config_max=200000, sav_folder=PATH_SAMPLE, 
           verbose=True, cartesian_manip=True, seed=321)
    
    #ws_gen(sample_robot, num_config_max=300000, sav_folder=PATH_SAMPLE, 
    #       verbose=True, cartesian_manip=True, seed=321)
    