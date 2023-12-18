import numpy as np
from numpy import ndarray
from timor import ModuleAssembly
from timor.utilities.file_locations import get_module_db_files


def convert_assembly_list_to_pin_rob(module_id_list, db):
    assembly = ModuleAssembly.from_serial_modules(db, module_id_list)
    robot = assembly.robot

    return robot

def round_to_customer_unit(number, unit=0.1):
    scale_factor = 1 / unit
    return np.round(number * scale_factor) / scale_factor
