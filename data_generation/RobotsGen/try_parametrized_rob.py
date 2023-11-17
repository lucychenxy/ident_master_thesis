import numpy as np
import timor
import time
from timor import parameterized, AtomicModule, Body, Connector, Geometry, ModuleAssembly, ModulesDB, ModuleHeader, Transformation
from timor.utilities import spatial, visualization
from timor.utilities.prebuilt_robots import random_assembly

num_rob = 10
r = .05 
l1 = parameterized.ParameterizedOrthogonalLink({'ID': 'L1', 'name': 'Parameterized L link'}, lengths=(0.4, 0.1), radius=r, limits=[(0, 0.08), (.1, 2), (.1, 1.8)])
l2 = parameterized.ParameterizedCylinderLink({'ID': 'L2', 'name': 'L2'}, length=.5, radius=r, limits=[(0, 0.08), (.3, 2)])
l3 = parameterized.ParameterizedCylinderLink({'ID': 'L3', 'name': 'L3'}, length=.3, radius=r, limits=[(0, 0.08), (.3, 1)])
j1 = parameterized.ParameterizedOrthogonalJoint({'ID': 'J2', 'name': 'J2'}, lengths=(.35, .5), radius=r, limits=[(0, 0.08), (.1, 1), (.1, .8)], joint_parameters={'q_limits': (-1.6, 1.6)})
j2 = parameterized.ParameterizedStraightJoint({'ID': 'J1', 'name': 'J1'}, length=.35, radius=r, limits=[(0, 0.08), (.3, 2)], joint_parameters={'q_limits': (-1.6, 1.6)})

base_connectors = (
    Connector('world', spatial.rotX(np.pi), gender='f', connector_type='base'),
    Connector('out', Transformation.from_translation([0, 0, .1 / 2]), gender='m')
)
base_body = Body('base_body', Geometry.EmptyGeometry(), connectors=base_connectors)
base = AtomicModule({'ID': 'B', 'name': 'base'}, bodies=(base_body,))

# We gather all the modules in a database and create an assembly by providing that database and the according IDs
db = ModulesDB({base, l1, l2, l3, j1, j2}, name='parameterized DB')

for i in range(num_rob):
    gen_config = 500
    val_config = 0
    assembly = random_assembly(n_joints=3, module_db=db)
    robot = assembly.robot
    print(f'The assembled modules are {assembly.original_module_ids}')
    viz = robot.visualize()

    for i in range(gen_config):
        if val_config == 200:
            break
        random_c = robot.random_configuration()
        robot.update_configuration(random_c)
        
        if not robot.has_self_collision():
            val_config += 1
            viz.updatePlacements(timor.visualization.VISUAL)
            robFk = robot.fk()
            timor.utilities.visualization.place_arrow(viz=viz, name=str(i), placement=robFk)
            #print(robot.configuration)
            time.sleep(0.1)
