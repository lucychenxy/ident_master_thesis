"""
    generates r different robots, with at least min_j joints and at most max_j joints.
    for each robot the workspace will be randomly sampled with s samples
    the moduleDB can be specified with modules
"""
import time
from datetime import datetime as dt
import timor
import numpy as np
# from timor import ModulesDB
# from timor.utilities.file_locations import get_module_db_files
from timor.utilities.prebuilt_robots import random_assembly
from random import randrange
import os
from automatic_data_generation_helper import GeometricPrimitivesRevoluteOnly

# Parameters:
base_path = "./Data/dev_data/"
r = 10
min_j = 2
max_j = 6
s = 500
modules = GeometricPrimitivesRevoluteOnly()
# modules = ModulesDB.from_file(*get_module_db_files('geometric_primitive_modules'))
# modules = ModulesDB.from_file(*get_module_db_files('IMPROV'))
visual = True  # with visualization
sleepLength = 0.01  # time between configuration updates in seconds

# Implementation:
root_folder_name = f"Data_{dt.now().strftime('%Y-%m-%d_%H:%M:%S')}_r:{r}_s:{s}"
data_path = base_path + root_folder_name
if not os.path.exists(data_path):
    os.mkdir(data_path)

for r_cnt in range(0, r):
    numb_j = randrange(min_j, max_j)
    assembly = random_assembly(numb_j, modules)
    robot = assembly.to_pin_robot()
    robot._name = f"rob_n:{r_cnt}_j:{numb_j}"
    viz = None
    if visual:
        viz = robot.visualize()
        viz.updatePlacements(timor.visualization.VISUAL)
    cntr = 0
    data = []
    fn_w = f"Workspace_{robot._name}_{dt.now().strftime('%Y-%m-%d_%H:%M:%S')}_samples:_{s}.npy"
    fn_a = f"Assembly_{robot._name}_{dt.now().strftime('%Y-%m-%d_%H:%M:%S')}_samples:_{s}.npy"
    while cntr < s:
        random_c = robot.random_configuration()
        robot.update_configuration(random_c)
        if robot.has_self_collision():
            pass
        else:
            if visual:
                viz.updatePlacements(timor.visualization.VISUAL)
            robFk = robot.fk()
            data.append(robFk.projection.roto_translation_vector)
            if visual:
                timor.utilities.visualization.place_arrow(viz=viz, name=str(cntr), placement=robFk)
                time.sleep(sleepLength)
            cntr += 1
    np_data = np.asarray(data)
    np.save(data_path + "/" + fn_w, np_data)
    np.save(data_path + "/" + fn_a, assembly.to_json_data())

# Save settings within folder
settings_file_path = data_path + "/" + "settings.txt"
with open(settings_file_path, "w") as settings_file:
    parameter_string = f"r: {r}\nmin_j: {min_j}\nmax_j: {max_j}\ns: {s}"
    settings_file.write(parameter_string)
