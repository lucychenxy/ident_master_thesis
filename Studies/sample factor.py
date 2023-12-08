"""
Investigate how many samples are needed for FK
"""
import numpy as np
import json
import time
from pathlib import Path
from timor import ModuleAssembly
from timor.utilities import spatial, visualization
from timor.utilities.prebuilt_robots import random_assembly
from generate_sample_robs import get_db

def round_to_customer_unit(number, unit):
    scale_factor = 1 / unit
    return np.round(number * scale_factor) / scale_factor

db = get_db()
current_folder = Path(__file__).resolve().parent
result_folder = current_folder / 'num_sample_exp'
result_folder.mkdir(exist_ok=True)
with open(current_folder / 'sample_robs.json') as file:
    rob_list = json.load(file)

NUM_LOW = 5
NUM_HIGH = 50
STEP = 5
UNIT = 0.1
num_configs = np.linspace(NUM_LOW*10000, NUM_HIGH*10000, int((NUM_HIGH-NUM_LOW)/STEP+1))
log = {}
for num_config in num_configs:
    log.update({num_config: {}})
    print(f'Number of samples: {num_config}')
    for idx_rob, assembly_list in enumerate(rob_list[:1]):
        log[num_config].update({f'rob_{idx_rob}': {}})
        print(f'Index of the robot: {idx_rob}')
        assembly = ModuleAssembly.from_serial_modules(db, assembly_list[:8])
        robot = assembly.robot
        #print(f'The assembled modules are {assembly.original_module_ids}')

        num_collision = 0
        list_cartesian = []
        rng = np.random.default_rng(seed=321)
        start_time = time.time()
        for i in range(int(num_config)):
            random_c = robot.random_configuration(rng=rng) #rng=np.random.default_rng(seed=321)
            robot.update_configuration(random_c)
            
            if not robot.has_self_collision():
                robFk = robot.fk()
                #print(np.round(robFk.projection.cartesian, 3)) # roto_translation_vector, cartesian
                list_cartesian.append(round_to_customer_unit(robFk.projection.cartesian, UNIT))

            else:
                num_collision += 1  

        total_time = time.time() - start_time
        print(f'To generate {int(num_config)} {round(total_time, 2)}s are needed')
        unique_cartesian = np.unique(np.array(list_cartesian), axis=0) 
        maxs = np.max(unique_cartesian, axis=0)
        mins = np.min(unique_cartesian, axis=0) 
        log[num_config][f'rob_{idx_rob}'].update({'num_collision': num_collision,
                                                  'num_uniq_pos': unique_cartesian.shape[0],
                                                  'max_coordis': list(maxs),
                                                  'min_coordis': list(mins),
                                                  'total time (s)': round(total_time, 2)})
        
with open(result_folder / f'pos_colli_counts_{NUM_LOW}_{NUM_HIGH}_{UNIT}_4DOF.json', 'w') as file:
    json.dump(log, file)
            