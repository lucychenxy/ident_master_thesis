"""
Steps of data post processing for test set
1. homogenize the reachable WS
2. Filter out suspected FN with KNN
"""
from data_postprocess import *


def data_postprocess_for_test_set(rob_id, n_nbrs, source_dir, ws_unit=0.075):
    # load samples
    cartesian_pos, unrb, ws_df = load_samples(source_dir, rob_id)
    # covert unrb to float32 to avoid pyarrow.lib.ArrowNotImplementedError in parquet
    unrb = unrb.astype(np.float32)
    ws_df = ws_df.reset_index()
    list_unrb_pos = [np.array(row) for row in unrb]
    unrb_df = pd.DataFrame()
    unrb_df['positions'] = list_unrb_pos

    # homogenize ws
    if (ws_df.shape[0]+unrb_df.shape[0])<=120000: # small ws
        even_ws_pos_df = ws_even_distrb(rb=cartesian_pos, unit=ws_unit-0.025)
    else:
        even_ws_pos_df = ws_even_distrb(rb=cartesian_pos, unit=ws_unit)
    even_ws_df = ws_df.loc[even_ws_pos_df.index]
    assert(np.all(np.stack(even_ws_pos_df)==np.stack(even_ws_df['cartesian_pos'])))
    even_ws_np = np.stack(even_ws_pos_df)

    # find FN
    fns_ind = unrb_sanitation(n_nbrs, unrb=unrb, rb=even_ws_np, filter_factor=5)
    unrb_df['FN'] = fns_ind

    return even_ws_df, unrb_df


def postprocess_test_mp_wrapper(rob_id:str, 
                                ws_unit:float,
                                source_path:Path, 
                                storeData:bool, 
                                store_path:Path,
                                ):
    
    even_ws_df, unrb_df = data_postprocess_for_test_set(rob_id=rob_id,
                                                        n_nbrs=50,
                                                        source_dir=source_path,
                                                        ws_unit=ws_unit)

    # saving:
    if storeData:
        even_ws_df.to_parquet(store_path / f'ws_df_{rob_id}.parquet')
        unrb_df.to_parquet(store_path / f'unrb_df_{rob_id}.parquet')


if __name__ == '__main__':
    MAIN_FOLDER = Path(__file__).resolve().parent.parent
    DATA_FOLDER = MAIN_FOLDER / 'dataset' / 'only_o_j_3_6_DOF_v2'
    OOD_DATA_FOLDER = Path(__file__).resolve().parent.parent / 'dataset' / 'ood_data'
    mode = 'ood_n_topo'
    if mode == 'test':
        save_folder = DATA_FOLDER / 'test_postprocessed'
        save_folder.mkdir(exist_ok=True)
        source = DATA_FOLDER / 'test'

        # load robot ids
        with open(DATA_FOLDER / 'map_uuid_to_rob.json') as file:
            ROB_DICT = json.load(file)
        with open(DATA_FOLDER / 'test_robs_clean.json') as file:
            TEST_RB_LIST = json.load(file)
            rob_list = TEST_RB_LIST

    if mode == 'ood_n_geom':
        save_folder = OOD_DATA_FOLDER / 'n_geometry' / 'samples'
        source = save_folder
        ROB_DICT = {}
        # load robot 
        with open(OOD_DATA_FOLDER / 'n_geometry' / 'ood_n_geo_uuid_maps.json') as file:
            uuid_maps = json.load(file)
            for uuid_map in uuid_maps:
                ROB_DICT.update(uuid_map)
            rob_list = ROB_DICT.keys()
    if mode == 'ood_n_topo':
        save_folder = OOD_DATA_FOLDER / 'n_topology' / 'samples'
        source = save_folder
        ROB_DICT = {}
        # load robot 
        with open(OOD_DATA_FOLDER / 'n_topology' / 'uuid_rob_map.json') as file:
            uuid_map = json.load(file)
            ROB_DICT.update(uuid_map)
        with open(OOD_DATA_FOLDER / 'n_topology' / 'uuid_rob_redundant.json') as file:
            uuid_map = json.load(file)
            ROB_DICT.update(uuid_map)

        rob_list = ROB_DICT.keys()
    
    N_NBRS = 50
    N_WORKER = 4
    STORE_DATA = True
    WS_UNIT = 0.075

    settings = {
            'storeData': STORE_DATA, 
            'store_path': save_folder,  
            'source_path': source,
            'ws_unit': WS_UNIT
    }

    start_time = time.time()
    general_mp(auto_mp=False, 
                numb_p=N_WORKER,
                func=postprocess_test_mp_wrapper,
                iter_obj=rob_list, 
                settings=settings) 

    print(f'post processing on the test set takes {round(time.time()-start_time, 2)}s')