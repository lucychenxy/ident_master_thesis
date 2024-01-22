from datetime import datetime as dt
from timeit import default_timer as timer
import os
from data_generation.archive_data_generation.voxel_workspace_data_gen_fk import fk_voxel_workspace
from data_generation.archive_data_generation.robot_gen_random import generate_robots
import uuid
import numpy as np
import json
from input_encoding_helper import assembly_to_binary_encoding


# Settings:
storeData = True

# Robot settings:
robot_type = '2d'  # '3d'
numb_robots = 20  # number of robot assemblies to generate
num_config = 0
nModule_min = 3
nModule_max = 12
nJoint_max = 6
nJoint_min = 1
link_sizes = [.2, .3]
rob_vis = False
rob_save = False

# Workspace generation settings:
min_val = -2  # minimum value of grid coordinate
max_val = 2  # maximum value of grid coordinate
d = 30  # resolution
r_factor = 5  # d * d * d * r random samples will be generated
ignore_self_collisions = True
with_manip_index = False
visualisation = False  # show workspace visualisation
saving = False  # save to file
base_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Data", "dev_data")
info = True  # display information about process

# Implementation:
# Information about data generation process
start_timer = None
if info:
    start_timer = timer()

numb_voxels = d * d * d
generated_robots = []

# File structure preparation:
root_folder_name = f"Data_{dt.now().strftime('%Y-%m-%d_%H:%M:%S')}_r:{numb_robots}_s:{numb_voxels}"
data_path = os.path.join(base_path, root_folder_name)
if not os.path.exists(data_path):
    os.mkdir(data_path)

assemblies = []

# generate robots:
if robot_type == '2d':
    assemblies, modulesDB = generate_robots(robot_type, numb_robots, nModule_min, nModule_max,
                                            nJoint_min, nJoint_max, link_sizes, visual=rob_vis, save=rob_save)
elif robot_type == '3d':
    # TODO: implementation for 3d robot generation
    raise ValueError("Only 2d robots implemented yet!")
else:
    raise ValueError("Only 2d robots implemented yet!")

# generate workspace data
for r_cnt, assembly in enumerate(assemblies):
    # TODO: create/select named robot
    print(f"Generating workspace for assembly {r_cnt}...")
    robot = assembly.to_pin_robot()
    robot._name = str(uuid.uuid4())
    generated_robots.append(robot._name)
    ws = fk_voxel_workspace(
        robot=robot,
        min_val=min_val,
        max_val=max_val,
        resolution=d,
        r_factor=r_factor,
        ignore_self_collisions=ignore_self_collisions,
        with_manip_index=with_manip_index,
        visualisation=visualisation,
        saving=False,
        file_name="",
        info=info
    )

    # saving:
    if storeData:
        fn_a = f"Assembly_r:{robot._name}.npy"
        fn_w = f"Grid_Workspace_r:{robot._name}.npy"
        fn_b = f"Binary_Assembly_r:{robot._name}.npy"
        np.save(os.path.join(data_path, fn_a), assembly.to_json_data())
        bn_assembly = assembly_to_binary_encoding(assembly=assembly, db=modulesDB)
        np.save(os.path.join(data_path, fn_b), bn_assembly)
        np.save(os.path.join(data_path, fn_w), ws)

# Save settings within folder
settings_file_path = os.path.join(data_path, "settings.txt")
with open(settings_file_path, "w") as settings_file:
    parameter_string = f"rob: {numb_robots}\nmax_j: {nJoint_max}\nres: {d}"
    settings_file.write(parameter_string)

robots_file_path = os.path.join(data_path, "robot_names.json")
with open(robots_file_path, "w") as robots_file:
    json.dump(generated_robots, robots_file)

# Information about data generation process
if info:
    end_timer = timer()
    print(f"Overall execution time: {end_timer - start_timer}s")
    print(f"for {numb_robots} {robot_type} robots")
