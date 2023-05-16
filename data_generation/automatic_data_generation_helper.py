from timor import ModulesDB
from timor.utilities.file_locations import get_module_db_files


def GeometricPrimitivesRevoluteOnly():
    modules = ModulesDB.from_file(*get_module_db_files('geometric_primitive_modules'))
    clean_db = modules.filter(lambda m: m.id != "J1")
    return clean_db


if __name__ == "__main__":
    db = GeometricPrimitivesRevoluteOnly()
    print(db.all_module_ids)
