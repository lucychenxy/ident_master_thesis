import numpy as np
from numpy import ndarray
from timor import ModuleAssembly, ModulesDB, Connector, Body, parameterized, Transformation, AtomicModule, Geometry
from timor.utilities.file_locations import get_module_db_files
from timor.utilities import spatial

def get_parameterized_db():
    r = .05 
    l1 = parameterized.ParameterizedOrthogonalLink({'ID': 'L1', 'name': 'Parameterized L link'}, lengths=(0.4, 0.1), radius=r, limits=[(0, 0.08), (.1, 2), (.1, 1.8)])
    l2 = parameterized.ParameterizedCylinderLink({'ID': 'L2', 'name': 'L2'}, length=.5, radius=r, limits=[(0, 0.08), (.3, 2)])
    #l3 = parameterized.ParameterizedCylinderLink({'ID': 'L3', 'name': 'L3'}, length=.3, radius=r, limits=[(0, 0.08), (.3, 1)])
    j1 = parameterized.ParameterizedOrthogonalJoint({'ID': 'J1', 'name': 'J1'}, lengths=(.35, .5), radius=r, limits=[(0, 0.08), (.1, 1), (.1, .8)], joint_parameters={'q_limits': (-3.14, 3.14)})
    j2 = parameterized.ParameterizedStraightJoint({'ID': 'J2', 'name': 'J2'}, length=.35, radius=r, limits=[(0, 0.08), (.3, 2)], joint_parameters={'q_limits': (-1.6, 1.6)})

    base_connectors = (
        Connector('world', spatial.rotX(np.pi), gender='f', connector_type='base'),
        Connector('out', Transformation.from_translation([0, 0, .1 / 2]), gender='m')
    )

    base_body = Body('base_body', Geometry.EmptyGeometry(), connectors=base_connectors)
    base = AtomicModule({'ID': 'B', 'name': 'base'}, bodies=(base_body,))

    # We gather all the modules in a database and create an assembly by providing that database and the according IDs
    db = ModulesDB({base, l1, l2, j1, j2}, name='parameterized DB')

    return db

def convert_assembly_list_to_pin_rob(module_id_list, db):
    assembly = ModuleAssembly.from_serial_modules(db, module_id_list)
    robot = assembly.robot

    return robot

def round_to_customer_unit(number, unit=0.1):
    scale_factor = 1 / unit
    return np.round(number * scale_factor) / scale_factor