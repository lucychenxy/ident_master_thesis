import time
import timor
from timor.utilities import prebuilt_robots
import numpy as np

"""
    get TCP 6d pose
"""

robot = prebuilt_robots.get_six_axis_modrob()
viz = robot.visualize()
random_c = robot.random_configuration()
viz.updatePlacements(timor.visualization.VISUAL)
print(robot.fk())
time.sleep(5)
np_pose = np.asarray([
    [0, 1, 0 , 0],
    [-1, 0, 0, 0],
    [0, 0, 1, 0],
    [0, 0, 0, 1]
])
nominal_pose = timor.utilities.transformation.Transformation(np_pose)
new_pose = timor.utilities.tolerated_pose.ToleratedPose(nominal_pose)

erg = robot.ik(new_pose)
print(erg[0])
print(erg[1])

robot.update_configuration(erg[0])
viz.updatePlacements(timor.visualization.VISUAL)
print(robot.fk())

