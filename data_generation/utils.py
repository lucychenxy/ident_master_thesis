import numpy as np
from numpy import ndarray
from timor.utilities.file_locations import get_module_db_files


def round_to_customer_unit(number, unit=0.1):
    scale_factor = 1 / unit
    return np.round(number * scale_factor) / scale_factor
