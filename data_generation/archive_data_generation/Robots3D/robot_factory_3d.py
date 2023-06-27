from random import randrange
from timor import ModulesDB
from timor.utilities.prebuilt_robots import random_assembly
from timor.utilities.file_locations import get_module_db_files


def generate_3d_robots(num_rob: int = 1,
                       nJoint_min: int = 1,
                       nJoint_max: int = 6,
                       mdb: str = "db",
                       modulesDB: ModulesDB = None):
    assemblies = []
    db = None

    if mdb == "db":
        db = modulesDB
    elif mdb == "geometric_primitive_revolute_only":
        modules = ModulesDB.from_json_file(*get_module_db_files('geometric_primitive_modules'))
        db = modules.filter(lambda m: m.id != "J1")
    elif mdb == "geometric_primitive":
        db = ModulesDB.from_json_file(*get_module_db_files('geometric_primitive_modules'))

    for r_cnt in range(0, num_rob):
        numb_j = randrange(nJoint_min, nJoint_max)
        assembly = random_assembly(numb_j, db)
        assemblies.append(assembly)

    return assemblies, db


if __name__ == '__main__':
    numb_robots = 100
    nJoint_min = 1
    nJoint_max = 6
    mdb = "geometric_primitive"
    assemblies, moduleDB = generate_3d_robots(num_rob=numb_robots, nJoint_min=nJoint_min, nJoint_max=nJoint_max,
                                              mdb=mdb, modulesDB=None)
