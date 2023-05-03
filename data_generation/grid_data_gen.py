import time
from datetime import  datetime as dt
import timor
from timor.utilities import prebuilt_robots
import numpy as np

"""
    generate grid based data of robot configurations
"""

robot = prebuilt_robots.get_six_axis_modrob()

data_store_base_path = "./Data/dev_data/"
file_name = f"Workspace_{robot.name}_{dt.now().strftime('%Y-%m-%d_%H:%M:%S')}"

data = []

viz = robot.visualize()
random_c = robot.random_configuration()
viz.updatePlacements(timor.visualization.VISUAL)

# Data generation:
# TODO: implement grid based scanning of 6D Workspace

np.asarray(data).tofile(fid=data_store_base_path+file_name)
