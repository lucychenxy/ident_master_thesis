import time
import timor
from timor.utilities import prebuilt_robots

"""
    Create random configurations of sample robot "six-axis-modrob" till self-collision (incl. vis)
"""

robot = prebuilt_robots.get_six_axis_modrob()

viz = robot.visualize()
while not robot.has_self_collision():
    random_c = robot.random_configuration()
    robot.update_configuration(random_c)
    viz.updatePlacements(timor.visualization.VISUAL)
    print(robot.configuration)
    time.sleep(2)
