import numpy as np
import multiprocessing as mp
from timor.Module import ModulesDB, ModuleAssembly
from timor.Robot import PinRobot
from tqdm import tqdm
from data_gen_pddf import ws_gen
from functools import partial


def workspace_mp_wrapper(rob_config:dict, 
                         static_parameterized_db:str, 
                         storeData: bool, 
                         store_path, 
                         num_config_max:int,
                         sampling_factor_ik:float):
    rob_id = rob_config['id']
    db = ModulesDB.from_json_string(static_parameterized_db, package_dir=None)
    asmb = ModuleAssembly.from_serial_modules(db=db, module_chain=rob_config['topo'])
    pin_rob = asmb.robot
    rob_df, unreachable_points = ws_gen(robot=pin_rob, 
                                        num_config_max=num_config_max,
                                        sampling_factor_ik=sampling_factor_ik, 
                                        save=False)

    # saving:
    if storeData:
        rob_df.to_parquet(store_path / f'rob_df_{rob_id}.parquet')
        np.savez_compressed(store_path / f'unreachable_points_{rob_id}', unreachable_points)


def workspace_gen_mp(auto_mp: bool, numb_p: int, rob_list:list, generation_setting:dict):
    # multiprocessing:
    print('starting MP')
    if auto_mp:
        numb_p = mp.cpu_count()
    
    with mp.Pool(numb_p) as pool, tqdm(total=len(rob_list)) as pbar:
        partial_func = partial(workspace_mp_wrapper, **generation_setting)
        
        # Use tqdm's imap_unordered for asynchronous progress tracking
        for _ in pool.imap_unordered(partial_func, rob_list):
            pbar.update(1)

    print('MP done')
    #return results