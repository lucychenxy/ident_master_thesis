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


def compute_euclidean_dist(point, pivot):
    return np.linalg.norm(point - pivot, ord=2)


def find_neighbors(point, points_table: pd.DataFrame, threshold=0.3):
    neighbors = points_table[(abs(points_table['x']-point[0])<threshold)&\
                             (abs(points_table['y']-point[1])<threshold) &\
                             (abs(points_table['z']-point[2])<threshold)]
    
    return neighbors


def ws_by_fk(robot, num_config_max, manip_func, early_stopping = True,  
          num_config_unit_ratio=0.1, stop_criterion_ratio = 0.1, verbose=False, seed=None):
    columns = ['joint_space', 'roto_axis', 'cartesian_pos', 'self_colli', 'manip_index']
    rob_df = pd.DataFrame(columns=columns)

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
    
    for config_idx in config_iter_obj:        
        random_c = robot.random_configuration(rng=rng)
        # round figures to reduce memory cost when saving files in parquet.
        random_c = np.round(random_c,3).astype(np.float32)
        robot.update_configuration(random_c)
        joint_space.append(random_c)
            
        robFk = robot.fk()
        eef = robFk.projection.roto_translation_vector
        # To save memory
        eef = eef.astype(np.float32)
        roto_axis.append(eef[:3])
        cartesian_pos.append(eef[3:])
        self_colli.append(robot.has_self_collision())
        try: 
            manip_indices.append(manip_func(robot).astype(np.float32))
        except AttributeError: #manip=0
            print(manip_func(robot))
            manip_indices.append(manip_func(robot))

        if early_stopping:
            num_config_unit = int(num_config_max * num_config_unit_ratio)
            # Compute exponential average
            if (config_idx+1) % num_config_unit == 0:
                pure_cartesian_pos = np.stack(cartesian_pos)
                grid_cartesian_pos = np.unique(np.round(pure_cartesian_pos, 1), axis=0)
                num_grid = grid_cartesian_pos.shape[0]
                avg_incr_grids, num_grid_previous = compute_expo_avg(num_grid, num_grid_previous, avg_incr_grids)
                
                if avg_incr_grids < (num_config_unit * stop_criterion_ratio):
                    if verbose:
                        print(f'SUFFICIENT COVERAGE: less than {stop_criterion_ratio*100}% new grids \
                              for {num_config_unit} new generated configs')
                    break

    rob_df['joint_space'] = joint_space
    rob_df['roto_axis'] = roto_axis
    rob_df['cartesian_pos'] = cartesian_pos
    rob_df['self_colli'] = self_colli
    rob_df['manip_index'] = manip_indices

    total_time_fk = time.time() - start_time_fk

    # For individual analysis
    if verbose:
        print(f'The total time for generating ws with \
              {int(config_idx+1)} configs using fk is {round(total_time_fk, 2)}s')
        
    return rob_df, total_time_fk


def ws_by_ik(robot, obj_points, manip_func, random_init=False, reference_points_df=None, 
             eps=0.01, max_iter=50, covergence_thd=1e-5, verborse=False):
    """
    When random_init is True, The reference_points should be given as a pd.DataFrame
    """
    columns = ['joint_space', 'roto_axis', 'cartesian_pos', 'self_colli', 'manip_index']
    reachable_points_df = pd.DataFrame(columns=columns)
    joint_space = []
    roto_axis = []
    cartesian_pos = []
    self_colli = []
    manip_indices = []
    tolerance = Tolerance.CartesianSpheric(r=(0, eps))

    start_time = time.time()
    reachable_points_ind = []
    num_ok = 0

    if reference_points_df is not None:
        reference_points_pos = reference_points_df['cartesian_pos']
        point_cloud_array = np.stack(reference_points_pos)
        points_table = pd.DataFrame(columns=['x', 'y', 'z'])
        points_table['x'] = point_cloud_array[:,0]
        points_table['y'] = point_cloud_array[:,1]
        points_table['z'] = point_cloud_array[:,2]
        points_table.index = reference_points_df.index

    if verborse:
        point_iter_obj = tqdm(obj_points)
    else:
        point_iter_obj = obj_points

    for i, point in enumerate(point_iter_obj):
        if random_init:
            q_init = robot.random_configuration()
            tcp = Transformation.from_translation(point)
        else:
            neighbors = find_neighbors(point=point, points_table=points_table)
            if neighbors.empty:
                continue

            candidates = reference_points_pos[neighbors.index]
            distance = candidates.apply(compute_euclidean_dist, args=(point,))
            closest_point_idx = distance.index[distance.argmin()]
            q_init = reference_points_df['joint_space'].loc[closest_point_idx]
            orientation = reference_points_df['roto_axis'].loc[closest_point_idx]
            tcp = Transformation.from_roto_translation_vector(np.concatenate((orientation, point)))
        
        t_pose = ToleratedPose(tcp, tolerance=tolerance)
        error_mask = [True, True, True, False, False, False]
        ik_meta = IKMeta(dof=robot.dof, max_iter=max_iter)
        ik_q, ok = robot.ik_jacobian(t_pose, info = ik_meta, q_init=q_init, 
                                     error_term_mask=error_mask, 
                                     convergence_threshold=covergence_thd)
        if ok:
            ik_q = np.round(ik_q, 3).astype(np.float32)
            robot.update_configuration(ik_q)
            reachable_points_ind.append(i)
            joint_space.append(ik_q)
            
            robFk = robot.fk()
            eef = robFk.projection.roto_translation_vector
            # To save memory
            eef = eef.astype(np.float32)
            roto_axis.append(eef[:3])
            cartesian_pos.append(eef[3:])
            self_colli.append(robot.has_self_collision())
            try: 
                manip_indices.append(manip_func(robot).astype(np.float32))
            except AttributeError: #manip=0
                print(manip_func(robot))
                manip_indices.append(manip_func(robot))
            num_ok += 1   

        
    reachable_points_df['joint_space'] = joint_space
    reachable_points_df['roto_axis'] = roto_axis
    reachable_points_df['cartesian_pos'] = cartesian_pos
    reachable_points_df['self_colli'] = self_colli
    reachable_points_df['manip_index'] = manip_indices       
        
    total_time = time.time() - start_time
    if verborse:
        print(f'The number of misclassified points is {num_ok}')
        print(f'It costs {np.round(total_time,2)}s to compute ik of {obj_points.shape[0]} points')

    return reachable_points_df, reachable_points_ind, total_time


def interpolate_unreachable_candidates(detected_points:np.array, precision):
    # gridize the detected points and determine the bounding box of the WS
    pos_rob_array = round_to_customer_unit(detected_points, precision) 
    pos_rob_array = np.round(np.unique(pos_rob_array, axis=0), 2).astype(np.float16)
    maxs = np.max(pos_rob_array, axis=0)
    mins = np.min(pos_rob_array, axis=0)
    
    x_range = np.arange(mins[0]-0.2, maxs[0]+0.3, precision)  # Range for x
    y_range = np.arange(mins[1]-0.2, maxs[1]+0.3, precision)  # Range for y
    z_range = np.arange(mins[2]-0.2, maxs[2]+0.3, precision)  # Range for z

    # Create grids for x and y coordinates
    x, y, z = np.meshgrid(x_range, y_range, z_range)

    # Stack x and y grids to form the 3D array
    grid_coordis = np.stack((x, y, z), axis=-1).reshape(-1,3)
    grid_coordis = np.round(grid_coordis, 2).astype(np.float16) #To avoid numerical issue
    
    # To find the unreachable points
    grid_coordis_list = convert_coordi_array_to_set(grid_coordis)
    pos_rob_list = convert_coordi_array_to_set(pos_rob_array)
    unreachable_candidates = grid_coordis_list-pos_rob_list
    unreachable_candidates = np.stack(list(unreachable_candidates)).astype(np.float16)

    return unreachable_candidates


def ws_gen(robot, num_config_max=200000, cartesian_manip = True,
           ik = True, num_ik = 100000, save = True, sav_folder = None, 
           verbose=False, seed=None):
    if cartesian_manip:
        manip_func = compute_cartesian_manip
    else:
        manip_func = compute_6d_manip
    # ----- STEP 1: FK -----
    rob_df_fk, time_fk = ws_by_fk(robot=robot, num_config_max=num_config_max, 
                               manip_func=manip_func, seed=seed, verbose=verbose)

    # ----- STEP 2: interpolate unreachable candidates -----
    GRID_UNIT = 0.05
    rob_pos_array = np.stack(rob_df_fk['cartesian_pos'][rob_df_fk['self_colli']==0])
    unreachable_candidates = interpolate_unreachable_candidates(detected_points=rob_pos_array, precision=GRID_UNIT)


    # ----- STEP 3: IK -----
    """
    randomly sample 100k points from unreachable_candidate, 
    implement ik after finding its nearest neighbor to have sound unreachable points
    """
    if ik: 
        if seed is not None:
            np.random.seed(seed)
        if unreachable_candidates.shape[0]>num_ik:
            selected_unre_p_ind = np.random.choice(np.arange(unreachable_candidates.shape[0]), size=num_ik, replace=False)
            obj_points = unreachable_candidates[selected_unre_p_ind]
        else:
            obj_points = unreachable_candidates
        colli_free_points = rob_df_fk[rob_df_fk['self_colli']==0]

        misclf_points_df, misclf_ind, time_ik = ws_by_ik(robot=robot, obj_points=obj_points, 
                                                         manip_func=manip_func, random_init=False, 
                                                         reference_points_df=colli_free_points, verborse=verbose)
        rob_df = pd.concat([rob_df_fk, misclf_points_df])
        # delete the misclassified points in the unreachable candidates
        unreachable = np.delete(obj_points, misclf_ind, axis=0)

    else:
        rob_df = rob_df_fk
        unreachable=unreachable_candidates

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

    ws_gen(sample_robot, num_config_max=200000, sav_folder=PATH_SAMPLE, 
           num_ik=100000, verbose=True, cartesian_manip=True, seed=321)
    
    #ws_gen(sample_robot, num_config_max=300000, sav_folder=PATH_SAMPLE, 
    #       verbose=True, cartesian_manip=True, seed=321)
    