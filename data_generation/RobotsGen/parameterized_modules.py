import numpy as np
from timor import AtomicModule, Body, Connector, Geometry, ModuleAssembly, ModulesDB, Transformation, parameterized
from timor.utilities import spatial
from timor.Geometry import Sphere


def get_parameterized_db(num_l_link:int=1, num_i_link:int=1, straight_joint:bool=True):
    r = 0.06
    links_l=[]
    links_i=[]
    for i in range(num_l_link):
        link_l = parameterized.ParameterizedOrthogonalLink({'ID': f'L{i+1}', 'name': f'parametrized L-link{i+1}'}, 
                                                           lengths=(0.4, 0.1), 
                                                           radius=r, 
                                                           limits=[(0, 0.08), (.05, 2), (.05, 1.8)])
        links_l.append(link_l)

    for i in range(num_i_link):
        link_i = parameterized.ParameterizedCylinderLink({'ID': f'I{i+1}', 'name': f'parametrized I-link{i+1}'}, 
                                                     length=0.5, 
                                                     radius=r, 
                                                     limits=[(0, 0.08), (.05, 2)])
        links_i.append(link_i)

    j1 = parameterized.ParameterizedOrthogonalJoint({'ID': 'J1', 'name': 'J1'}, 
                                                    lengths=(.35, .15), 
                                                    radius=r, 
                                                    limits=[(0, 0.08), (.05, 1), (.05, .8)], 
                                                    joint_parameters={'q_limits': (-3.14, 3.14)})
    if straight_joint:
        j2 = parameterized.ParameterizedStraightJoint({'ID': 'J2', 'name': 'J2'}, 
                                                      length=.35, 
                                                      radius=r, 
                                                      limits=[(0, 0.08), (.3, 2)], 
                                                      joint_parameters={'q_limits': (-1.6, 1.6)})

    # base
    base_connectors = (
        Connector('world', spatial.rotX(np.pi), gender='f', connector_type='base'),
        Connector('out', Transformation.from_translation([0, 0, 0]), gender='m')
    )

    base_body = Body('base_body', Geometry.EmptyGeometry(), connectors=base_connectors)
    base = AtomicModule({'ID': 'B', 'name': 'base'}, bodies=(base_body,))

    # eef
    eef_connectors = (
        Connector('robot2eef', spatial.rotX(np.pi), gender='f'),
        Connector('end-effector', gender='m', connector_type='eef',
                        body2connector=Transformation.from_translation([0, 0, r/2]))
    )

    eef_geometry = Sphere({'r': r}, pose=Transformation.from_translation([0, 0, r / 2]))
    eef_body = Body('EEF', collision=eef_geometry, connectors=eef_connectors)
    eef = AtomicModule({'ID': 'eef', 'name': 'eef'}, bodies=(eef_body, ))

    # We gather all the modules in a database and create an assembly by providing that database and the according IDs
    if straight_joint:
        db = ModulesDB(set(links_i+links_l+[base,eef,j1,j2]), name='parameterized DB')
    else:
        db = ModulesDB(set(links_i+links_l+[base,eef,j1]), name='parameterized DB')

    return db


def assembly_encoding_from_parameterized(db, *, assembly_ids=None, assembly_names=None):
    """
    7 (8) digits:
    1-5(6): type of modules; 
    (-2)-(-1): lengths
    """
    if assembly_ids is not None:
        series = assembly_ids
        db_dict = db.by_id
    elif assembly_names is not None:
        series = assembly_names
        db_dict = db.by_name
    else:
        raise ValueError("An assembly must be provided!!!")

    straight_joint = False
    for joint in db.all_joints:
        if isinstance(joint.in_module, parameterized.ParameterizedStraightJoint):
            straight_joint = True
            encoded_assembly = np.zeros((len(series),8))
            break
    if not straight_joint:
        encoded_assembly = np.zeros((len(series),7))
    
    for i, module_key in enumerate(series):
        module = db_dict[module_key]
        if module in db.bases:
            encoded_assembly[i][0] = 1
        elif isinstance(module, parameterized.ParameterizedOrthogonalLink):
            encoded_assembly[i][1] = 1
            encoded_assembly[i][-2] = module.l1
            encoded_assembly[i][-1] = module.l2
        elif isinstance(module, parameterized.ParameterizedCylinderLink):
            encoded_assembly[i][2] = 1
            encoded_assembly[i][-2] = module.length
        elif isinstance(module, parameterized.ParameterizedOrthogonalJoint):
            encoded_assembly[i][3] = 1
            encoded_assembly[i][-2] = module.l1
            encoded_assembly[i][-1] = module.l2
        elif isinstance(module, parameterized.ParameterizedStraightJoint):
            encoded_assembly[i][4] = 1
            encoded_assembly[i][-2] = module.length
        elif module in db.end_effectors:
            encoded_assembly[i][-3] = 1

    return encoded_assembly


def convert_assembly_list_to_pin_rob(module_id_list, db):
    assembly = ModuleAssembly.from_serial_modules(db, module_id_list)
    robot = assembly.robot

    return robot


if __name__ == '__main__':
    db=get_parameterized_db()
    print(db.all_module_ids)
    L_link = db.by_id['L1']
    I_link = db.by_id['I1']

    new_db = get_parameterized_db(num_i_link=3)
    print(new_db.all_module_ids)