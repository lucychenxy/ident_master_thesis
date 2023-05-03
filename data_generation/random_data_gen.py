import time
from datetime import  datetime as dt
import timor
from timor.utilities import prebuilt_robots
import numpy as np

"""
    generate random data of robot configurations using random configuration
"""

robot = prebuilt_robots.get_six_axis_modrob()  # set robot
number_of_samples = 10  # set desired number of valid configurations to generate
visual = True  # with visualization
sleepLength = 5  # time between configuration updates in seconds

data_store_base_path = "./Data/dev_data/"
file_name = f"Workspace_{robot.name}_{dt.now().strftime('%Y-%m-%d_%H:%M:%S')}_samples:_{number_of_samples}.npy"
fn = data_store_base_path + file_name

data = []

random_c = robot.random_configuration()
viz = None
if visual:
    viz = robot.visualize()
    viz.updatePlacements(timor.visualization.VISUAL)

# Data generation:
n = 0
while n < number_of_samples:
    random_c = robot.random_configuration()
    robot.update_configuration(random_c)
    if robot.has_self_collision():
        continue
    else:
        if visual:
            viz.updatePlacements(timor.visualization.VISUAL)
        robFk = robot.fk()
        data.append(robFk.projection.roto_translation_vector)
        n += 1
        if visual:
            # robFk.visualize(viz, str(n))
            print(type(robFk))
            timor.utilities.visualization.place_arrow(viz=viz, name="test")
            time.sleep(sleepLength)


np_data = np.asarray(data)
print(np_data)
np.save(fn, np_data)
