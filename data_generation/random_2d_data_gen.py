import time
import timor
from timor import ModuleAssembly, ModulesDB
from timor.utilities.file_locations import get_module_db_files

improv_modules = ModulesDB.from_file(*get_module_db_files('IMPROV'))
atomic_modules = ModulesDB.from_file(*get_module_db_files('ATOMIC'))
# improv_modules.debug_visualization()
atomic_modules.debug_visualization()

"""
    Modules:
        bodies: 4, 5, 6, 7, 8, 14, 15
        joints: 21, 22, 23, 29
"""
# one_joint_assembly = ModuleAssembly.from_serial_modules(improv_modules, ('1', '22', '8', '1'))
# one_joint_robot = one_joint_assembly.to_pin_robot()
# one_joint_robot._name = "one-joint"
# robot = one_joint_robot
#
# viz = robot.visualize()
# viz.updatePlacements(timor.visualization.VISUAL)
#
# time.sleep(5)
#
# n = 0
# while n < 10:
#     random_c = robot.random_configuration()
#     robot.update_configuration(random_c)
#     if robot.has_self_collision():
#         continue
#     else:
#         print(n)
#         viz.updatePlacements(timor.visualization.VISUAL)
#         robFk = robot.fk()
#         n += 1
#         time.sleep(0.2)
