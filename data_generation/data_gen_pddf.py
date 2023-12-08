import timor
import time
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pinocchio as pin
from pathlib import Path
from timeit import default_timer as timer
from timor.Robot import PinRobot
from fk_sampling_helper import deliberate_configuration_sampling
from RobotsGen.robot_gen_random import random_unique_generate_robots_2d_optim
from datetime import datetime as dt
from timor.utilities import prebuilt_robots
from utils import *

PATH_SAMPLE = Path(__file__).parent / 'RobotsGen' / 'sample_robot'

# Define a small tolerance for comparison
tolerance = 1e-5  # You can adjust this value based on your precision needs

# Function to calculate Euclidean distance between points
def euclidean_distance(p1, p2):
    return np.linalg.norm(p1 - p2)

def data_gen(robot, num_config=300000, save = True, sav_folder = None):
    columns = ['joint_space', 'roto_axis', 'cartesian_pos', 'self_colli', 'manip_index']
    rob_df = pd.DataFrame(columns=columns)

    # Step 1: FK
    factor = num_config / 100
    start_time_fk = time.time()
    joint_space = []
    roto_axis = []
    cartesian_pos = []
    self_colli = []
    manip_idx = []
    for i in range(int(num_config)):
        random_c = robot.random_configuration()
        robot.update_configuration(random_c)

        joint_space.append(random_c)
            
        if not robot.has_self_collision():
            robFk = robot.fk()
            #print(np.round(robFk.projection.cartesian, 3)) # roto_translation_vector, cartesian
            eef = np.round(robFk.projection.roto_translation_vector, 3)

            roto_axis.append(eef[:3])
            cartesian_pos.append(eef[3:])
            self_colli.append(0)
            manip_idx.append(robot.manipulability_index())


        else:  
            roto_axis.append(float('nan'))
            cartesian_pos.append(float('nan'))
            self_colli.append(1)
            manip_idx.append(float('nan'))

        if (i+1) % factor == 0:
            print(f'Progress {int((i+1)/factor)} %')

    rob_df['joint_space'] = joint_space
    rob_df['roto_axis'] = roto_axis
    rob_df['cartesian_pos'] = cartesian_pos
    rob_df['self_colli'] = self_colli
    rob_df['manip_index'] = manip_idx
    #print(rob_df)

    del joint_space, roto_axis, cartesian_pos, self_colli, manip_idx

    total_time_fk = time.time() - start_time_fk
    print(f'The total time for sampling {int(num_config)} configs using fk is {round(total_time_fk, 2)}s')

    # Step 2: Add unreachable points
    pos_rob_array = np.stack(rob_df['cartesian_pos'].dropna())
    pos_rob_array = np.round(pos_rob_array, 1)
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
    grid_coordis = np.round(grid_coordis, 1) #To avoid numerical issue

    # To find the unreachable points
    unreachable_idx = ~np.isin(grid_coordis, pos_rob_array).all(axis=1)
    unreachable = grid_coordis[unreachable_idx]

    #unreachable_idx = np.all(np.stack([euclidean_distance(coord, pos) > tolerance for coord in grid_coordis for pos in pos_rob_array]), axis=0)
    #unreachable = grid_coordis[unreachable_idx]

    if save:
        #rob_df.to_parquet(sav_path)
        rob_df.to_parquet(sav_folder / 'robot_0_df.parquet', compression='gzip')
        np.savez(sav_folder / 'unreachable.npz', arr=unreachable)


if __name__ == '__main__':
    with open(PATH_SAMPLE / 'sample_robs.json') as file:
        rob_list = json.load(file)
    db = get_parameterized_db()
    sample_robot = convert_assembly_list_to_pin_rob(rob_list[0], db)

    data_gen(sample_robot, num_config=300000, sav_folder=PATH_SAMPLE)

    """
    x_range = np.arange(-2, 2.1, 0.1)  # Range for axis 0
    y_range = np.arange(-2, 2.1, 0.1)  # Range for axis 1
    z_range = np.arange(-2, 2.1, 0.1)  # Range for axis 1

    # Create grids for x and y coordinates
    x, y, z = np.meshgrid(x_range, y_range, z_range)

    # Stack x and y grids to form the 2D array
    result_array = np.stack((x, y, z), axis=-1)

    # Print the resulting 2D array
    print(result_array.reshape(-1,3))

    # Example data (replace these with your arrays)
    a = np.array([[1, 2, 3],
                [4, 5, 6],
                [7, 8, 9]])

    b = np.array([[4, 5, 6],
                [7, 8, 9],
                [10, 11, 12]])

    # Check which coordinates in b are not in a
    not_in_a = ~np.isin(b, a).all(axis=1)

    # Get the coordinates in b that are not in a
    coordinates_not_in_a = b[not_in_a]

    # Print the coordinates in b that are not in a
    print(coordinates_not_in_a)
    """
    