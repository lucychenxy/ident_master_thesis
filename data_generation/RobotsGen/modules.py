import numpy as np
from timor import AtomicModule, Body, Connector, Geometry, ModulesDB, Transformation, parameterized
from timor.utilities import spatial
from timor.Geometry import Sphere
from timor.configuration_search.LiuIterator import Science2019


def get_parameterized_db():
    r = .05
    l1 = parameterized.ParameterizedOrthogonalLink({'ID': 'L1', 'name': 'Parameterized L link'}, lengths=(0.4, 0.1), radius=r, limits=[(0, 0.08), (.1, 2), (.1, 1.8)])
    l2 = parameterized.ParameterizedCylinderLink({'ID': 'L2', 'name': 'L2'}, length=.5, radius=r, limits=[(0, 0.08), (.3, 2)])
    #l3 = parameterized.ParameterizedCylinderLink({'ID': 'L3', 'name': 'L3'}, length=.3, radius=r, limits=[(0, 0.08), (.3, 1)])
    j1 = parameterized.ParameterizedOrthogonalJoint({'ID': 'J1', 'name': 'J1'}, lengths=(.35, .5), radius=r, limits=[(0, 0.08), (.1, 1), (.1, .8)], joint_parameters={'q_limits': (-3.14, 3.14)})
    j2 = parameterized.ParameterizedStraightJoint({'ID': 'J2', 'name': 'J2'}, length=.35, radius=r, limits=[(0, 0.08), (.3, 2)], joint_parameters={'q_limits': (-1.6, 1.6)})

    # base
    base_connectors = (
        Connector('world', spatial.rotX(np.pi), gender='f', connector_type='base'),
        Connector('out', Transformation.from_translation([0, 0, .1 / 2]), gender='m')
    )

    base_body = Body('base_body', Geometry.EmptyGeometry(), connectors=base_connectors)
    base = AtomicModule({'ID': 'B', 'name': 'base'}, bodies=(base_body,))

    # eef
    eef_connectors = (
        Connector('robot2eef', spatial.rotX(np.pi), gender='f', connector_type='default'),
        Connector('end-effector', gender='m', connector_type='eef',
                        body2connector=Transformation.from_translation([0, 0, r/2]))
    )

    eef_geometry = Sphere({'r': r}, pose=Transformation.from_translation([0, 0, r / 2]))
    eef_body = Body('EEF', collision=eef_geometry, connectors=eef_connectors)
    eef = AtomicModule({'ID': 'eef', 'name': 'eef'}, bodies=(eef_body, ))

    # We gather all the modules in a database and create an assembly by providing that database and the according IDs
    db = ModulesDB({base, l1, l2, j1, j2, eef}, name='parameterized DB')

    return db

