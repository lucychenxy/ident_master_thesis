import time
import timor
from datetime import datetime as dt
import numpy as np
from timor import ModuleAssembly, ModulesDB
from timor.utilities.file_locations import get_module_db_files

"""
    Module id's in improv_modules:
        bodies: 4, 5, 6, 7, 8, 14, 15
        joints: 21, 22, 23, 29
        base: 1
        eef: 12
"""
# improv_modules = ModulesDB.from_file(*get_module_db_files('IMPROV'))
# improv_modules.debug_visualization()
# one_joint_assembly = ModuleAssembly.from_serial_modules(improv_modules, ('1', '22', '8', '12'))

"""
    Module id's in atomicModules:
        prismatic: J1,
        revolute: J2,
        base: base
        eef: eef
        bodies: i_15, i_30, i_45, l_15, l30, l45
"""
atomic_modules = ModulesDB.from_file(*get_module_db_files('geometric_primitive_modules'))
# atomic_modules = ModulesDB.from_file("./AtomicModules/modules.json", None)  # load created by robot_factory_2d

simple_joint_assembly = ModuleAssembly.from_serial_modules(atomic_modules,
                                                           ['base', 'J2', 'l_15', 'i_15', 'J2', 'l_15', 'eef'])
simple_joint_robot = simple_joint_assembly.to_pin_robot()
simple_joint_robot._name = "simple-2-joint"
robot = simple_joint_robot

# robot = prebuilt_robots.get_six_axis_modrob()  # set robot
number_of_samples = 100  # set desired number of valid configurations to generate
visual = True  # with visualization
sleepLength = 0.1  # time between configuration updates in seconds

data_store_base_path = "./Data/dev_data/"
file_name = f"Workspace_{robot._name}_{dt.now().strftime('%Y-%m-%d_%H:%M:%S')}_samples:_{number_of_samples}.npy"
assembly_file_name = f"Assembly_{robot._name}_{dt.now().strftime('%Y-%m-%d_%H:%M:%S')}_samples:_{number_of_samples}.npy"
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
            timor.utilities.visualization.place_arrow(viz=viz, name=str(n), placement=robFk)
            time.sleep(sleepLength)

# saving:
np_data = np.asarray(data)
print(np_data)
np.save(fn, np_data)
np.save(data_store_base_path + assembly_file_name, simple_joint_assembly.to_json_data())
