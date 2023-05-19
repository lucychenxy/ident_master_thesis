import numpy as np
from timor import ModuleAssembly, ModulesDB


def assembly_from_np_file(fn: str) -> ModuleAssembly:
    raw_data = np.load(fn)
    assembly = ModuleAssembly.from_json_data(raw_data)
    return assembly


def assembly_to_binary_encoding(assembly: ModuleAssembly, db: ModulesDB):
    # TODO: write funciton to encode for geometric primitive
    pass
