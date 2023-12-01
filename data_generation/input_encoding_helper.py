import numpy as np
from numpy import ndarray
from timor import ModuleAssembly, ModulesDB, Connector, Body, parameterized, Transformation, AtomicModule, Geometry
from timor.utilities.file_locations import get_module_db_files
from timor.utilities import spatial


def get_db():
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


def assembly_from_np_file(fn: str) -> ModuleAssembly:
    raw_data = np.load(fn)
    assembly = ModuleAssembly.from_json_data(raw_data)
    return assembly


def assembly_to_binary_encoding(assembly: ModuleAssembly, db: ModulesDB) -> ndarray:
    """
        create binary encoding of robot assembly
        underlying binary matrix:
        max_len = number of rows (maximum length of robot incl. base & eef)
        columns are all sorted modules of db (sorting by group & alphabetically within group:
            bases, links, joints, eefs
        )

        assembly: robot assembly to create the binary encoding for
        db: ModuleDB of which the assembly is based on
        max_len: maximum number of allowed modules in a robot
    """
    num_modules = len(db.all_module_ids)
    db_modules = db.all_module_ids

    sorted_db_module_ids = []  # bases + links + joints + eefs

    bases = db.bases.all_module_ids
    joints = set(map(lambda j: j.id[0], db.all_joints))
    eefs = db.end_effectors.all_module_ids
    links = db_modules.difference(bases).difference(joints).difference(eefs)

    sorted_db_module_ids += sorted(bases)
    sorted_db_module_ids += sorted(links)
    sorted_db_module_ids += sorted(joints)
    sorted_db_module_ids += sorted(eefs)

    orig = assembly.original_module_ids
    module_map = np.zeros((len(orig), num_modules))

    for i, mod_id in enumerate(orig):
        module_map[i][sorted_db_module_ids.index(mod_id)] = 1
    return module_map


if __name__ == '__main__':
    """atomic_modules = ModulesDB.from_file(*get_module_db_files('geometric_primitive_modules'))
    simple_joint_assembly = ModuleAssembly.from_serial_modules(atomic_modules,
                                                               ['base', 'J2', 'l_15', 'i_15', 'J2', 'l_15', 'eef'])
    bn_encoding = assembly_to_binary_encoding(assembly=simple_joint_assembly, db=atomic_modules)
    print(bn_encoding)
    print(bn_encoding.shape)"""
    db = get_db()
    print(db.by_id['J1'])
    modules_series = ["B", "J1", "L1", "J2", "L2", "J1", "L2", "J1", "L1", "J2", "L1", "J1"]
    j1 = db.by_id['J1']
    j1.resize((0.05, 0.5, 0.5))
    print(db.by_id['J1'])


