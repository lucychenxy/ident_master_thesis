import sys
import math
import pinocchio as pin
from pathlib import Path
from timor.Robot import PinRobot
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from RobotsGen.parameterized_modules import *

def compute_cartesian_manip(robot: PinRobot) -> float:
    #print(type(robot.model.frames[robot.tcp].parent))
    #print(robot.joints)
    print(robot.tcp)
    print(robot.parents)
    print(robot.model.frames[robot.tcp].parent)
    J = pin.computeJointJacobian(robot.model, robot.data, robot.q, robot.model.frames[robot.tcp].parent) #robot.model.frames[robot.tcp].parent
    J = J[:3, :]  # cartesian_manip
    manip = np.sqrt(np.linalg.det(J @ J.T))
    if math.isnan(manip):
        manip = 0

    return manip

asmb_3_dof = ('B', 'J1', 'I1', 'J1', 'I1', 'J1', 'eef')
asmb_4_dof = ('B', 'J1', 'J1', 'L1', 'J1', 'I1', 'J1', 'eef')
asmb_5_dof = ('B', 'J1', 'I1', 'J1', 'J1', 'I1', 'J1', 'J1', 'eef')
asmb_6_dof = ('B', 'J1', 'I1', 'J1', 'L1', 'J1', 'L1', 'J1', 'I1', 'J1', 'I1', 'J1', 'eef')

db = get_parameterized_db(straight_joint=False)

rob_3_dof = convert_assembly_list_to_pin_rob(asmb_3_dof, db)
rob_4_dof = convert_assembly_list_to_pin_rob(asmb_4_dof, db)
rob_5_dof = convert_assembly_list_to_pin_rob(asmb_5_dof, db)
rob_6_dof = convert_assembly_list_to_pin_rob(asmb_6_dof, db)

ROB = rob_4_dof
NUM_CONFIG = 1000
rng = np.random.default_rng(seed=42)

for i in range(NUM_CONFIG):
    random_c = ROB.random_configuration(rng=rng)
    ROB.update_configuration(random_c)
    if not ROB.has_self_collision():
        manip = compute_cartesian_manip(ROB)