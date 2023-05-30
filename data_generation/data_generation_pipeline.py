from datetime import datetime as dt
from timeit import default_timer as timer
import os
from voxel_workspace_data_gen_fk import fk_voxel_workspace


# Settings:
# Robot settings:
robot_type = '2d'  # '3d'

# Data generation settings:
numb_robots = 10  # number of robot assemblies to generate
min_val = -2  # minimum value of grid coordinate
max_val = 2  # maximum value of grid coordinate
d = 32  # resolution
r_factor = 10  # d * d * d * r random samples will be generated
ignore_self_collisions = True
with_manip_index = True
visualisation = True  # show workspace visualisation
saving = False  # save to file
base_path = "./Data/dev_data/"
info = True  # display information about process

# Implementation:
# Information about data generation process
start_timer = None
if info:
    start_timer = timer()

numb_voxels = d * d * d

# File structure preparation:
root_folder_name = f"Data_{dt.now().strftime('%Y-%m-%d_%H:%M:%S')}_r:{numb_robots}_s:{numb_voxels}"
data_path = base_path + root_folder_name
if not os.path.exists(data_path):
    os.mkdir(data_path)

for r_cnt in range(0, numb_robots):
    # TODO: create/select named robot
    robot = None
    fn_w = f"Grid_Workspace_{robot._name}_{dt.now().strftime('%Y-%m-%d_%H:%M:%S')}_scale:_{numb_voxels}.npy"
    fn_a = f"Assembly_{robot._name}_{dt.now().strftime('%Y-%m-%d_%H:%M:%S')}_scale:_{numb_voxels}.npy"
    fk_voxel_workspace(
        robot=robot,
        min_val=min_val,
        max_val=max_val,
        resolution=d,
        r_factor=r_factor,
        ignore_self_collisions=ignore_self_collisions,
        with_manip_index=with_manip_index,
        visualisation=visualisation,
        saving=saving,
        file_name=fn_w,
        info=info
    )

# Information about data generation process
if info:
    end_timer = timer()
    print(f"Overall execution time: {end_timer - start_timer}s")
    print(f"for {numb_robots} {robot_type} robots")
