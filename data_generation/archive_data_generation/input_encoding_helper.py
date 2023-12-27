import numpy as np
from numpy import ndarray
from timor import ModuleAssembly, ModulesDB, Connector, Body, parameterized, Transformation, AtomicModule, Geometry
from timor.utilities.file_locations import get_module_db_files
from timor.utilities import spatial
from utils import *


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


def assembly_encoding_from_parameterized(db, *, assembly_ids=None, assembly_names=None):
    """
    8 (10) digits:
    1-6: type of modules; 
    7-8: lengths
    (9-10): joint limits
    """
    if assembly_ids is not None:
        series = assembly_ids
        db_dict = db.by_id
    elif assembly_names is not None:
        series = assembly_names
        db_dict = db.by_name
    else:
        raise ValueError("An assembly must be provided!!!")
    
    encoded_assembly = np.zeros((len(series),8))
    for i, module_key in enumerate(series):
        module = db_dict[module_key]
        if module in db.bases:
            encoded_assembly[i][0] = 1
        elif isinstance(module, parameterized.ParameterizedOrthogonalLink):
            encoded_assembly[i][1] = 1
            encoded_assembly[i][6] = module.l1
            encoded_assembly[i][7] = module.l2
        elif isinstance(module, parameterized.ParameterizedCylinderLink):
            encoded_assembly[i][2] = 1
            encoded_assembly[i][6] = module.length
        elif isinstance(module, parameterized.ParameterizedOrthogonalJoint):
            encoded_assembly[i][3] = 1
            encoded_assembly[i][6] = module.l1
            encoded_assembly[i][7] = module.l2
        elif isinstance(module, parameterized.ParameterizedStraightJoint):
            encoded_assembly[i][4] = 1
            encoded_assembly[i][6] = module.length
        elif module in db.end_effectors:
            encoded_assembly[i][5] = 1
    
    return encoded_assembly



if __name__ == '__main__':
    db = get_parameterized_db()
    modules_series = ["B", "J1", "L1", "J2", "L2", "J1", "L2", "J1", "L1", "J2", "L1", "J1"]

    encoded_assembly = assembly_encoding_from_parameterized(db, assembly_ids=modules_series)
    print(encoded_assembly)

    j1 = db.by_id['J1']
    j1.resize((0.05, 0.5, 0.5))
    encoded_assembly = assembly_encoding_from_parameterized(db, assembly_ids=modules_series)
    print(encoded_assembly)    


