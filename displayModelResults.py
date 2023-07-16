import os
from pathlib import Path
import json

import numpy as np
import torch

from model import BinaryTwoDimLSTMModel
from timor.Module import ModulesDB
from data_generation.display_sample_data_voxel_ws import displayVoxelData, displayAssembly
from utils.metrics import *


def predict_workspace(model, inputs):
    inputs = torch.unsqueeze(torch.from_numpy(inputs.astype('float32')), 0)

    is_cuda = torch.cuda.is_available()
    is_cuda = False
    if is_cuda:
        device = torch.device("cuda")
        print("GPU is available")
    else:
        device = torch.device("cpu")
        print("GPU not available, CPU used")
    model.to(device)
    inputs.to(device)
    model.eval()

    with torch.no_grad():
        out = model(inputs)
    return out.detach().cpu().numpy()


if __name__ == '__main__':
    # Input (Binary assembly:
    VISUAL_TYPE = "reg_from_scratch" # "reg_from_scratch", "binary"

    base_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
    folder = "robots_10k"
    robots_to_test = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  #'data', 'model_results_by_hand', 'robot_ids.json')
                                  'data', 'model_results_by_hand', 'robots_diff_joints.json')
    robotIds = []
    with open(robots_to_test, "r") as robots_file:
        robotIds = json.load(robots_file)

    # Model:
    #fn = "t_9-model-2023-07-14_12:52:33"

    if VISUAL_TYPE == 'binary':
        model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'final_model_binary')
    elif VISUAL_TYPE == 'reg_from_scratch':
        model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model_reg_from_scratch')

    if VISUAL_TYPE =='binary':
        model = BinaryTwoDimLSTMModel(input_size=7,
                                    hidden_size=900,
                                    num_layers=1,
                                    output_size=101,
                                    optim_typ='binary',
                                    drop_prob=0.5,
                                    mode='linear')
    
    elif VISUAL_TYPE == 'reg_from_scratch':
        model = BinaryTwoDimLSTMModel(input_size=7,
                                    hidden_size=300,
                                    num_layers=1,
                                    output_size=101,
                                    optim_typ='manip_ind',
                                    drop_prob=0.5,
                                    mode='linear')
                                                

    model.load_state_dict(torch.load(os.path.join(model_path,"model.pth"), 
                                     map_location=torch.device('cpu')))
    
    """with open(os.path.join(model_path, "model_settings.json"), "r") as m_file:
        model_settings = json.load(m_file)
    if model_settings['model'] == 'BinaryTwoDimLSTMModel':
        model = BinaryTwoDimLSTMModel(
            input_size=model_settings['input_size'],
            hidden_size=model_settings['hidden_size'],
            num_layers=model_settings['num_layers'],
            output_size=model_settings['output_size'],
            drop_prob=model_settings['pdrop'],
            mode=model_settings['module_type']
        )
    else:
        raise ValueError("Model type is unknown!")"""

    all_results = []

    for robId in robotIds:
        #model.load_state_dict(torch.load(os.path.join(model_path, 'model.pth')))
        fws = f"Grid_Workspace_r:{robId}.npz"
        fas = f"Assembly_r:{robId}.pickle"
        fbn = f"Binary_Assembly_r:{robId}.npy"
        fmod = f"modules.json"
        fnWs = os.path.join(base_path, folder, fws)
        fnAs = os.path.join(base_path, folder, fas)
        fnBn = os.path.join(base_path, folder, fbn)
        fnMod = os.path.join(base_path, folder, fmod)
        wsData = np.load(fnWs)["arr_0"]
        non_zero_indices = np.nonzero(wsData)
        if VISUAL_TYPE == 'binary':
            ws_2d = wsData[:, :, np.unique(non_zero_indices[2])]
            ws_2d[ws_2d!=0]=1
        d = 101  # resolution
        min_val = -3  # minimum value of grid coordinate
        max_val = 3  # maximum value of grid coordinate

        inputs = np.load(fnBn, allow_pickle=True)
        modelOut = predict_workspace(model, inputs)
        if VISUAL_TYPE == 'binary':
            modelOut[modelOut>0.5]=1
            modelOut[modelOut<=0.5]=0

            # compute metrics
            pos_recall = compute_pos_recall(ws_2d.flatten(), modelOut.flatten())
            precision = compute_precision(ws_2d.flatten(), modelOut.flatten())
            print(f'pos_recall: {pos_recall}')
            print(f'precision: {precision}')


        # predictedWS = np.asarray([predict_workspace(model, inputs)[0]])

        center_plane_idx = modelOut.shape[0] // 2
        empty = np.zeros((101, 101, 101))
        predictedWS = np.insert(empty, 50, modelOut[center_plane_idx], axis=2)
        all_results.append(predictedWS)
        displayVoxelData(predictedWS, d, min_val, max_val, title=f"predicted workspace for {robId}")

        db_import = ModulesDB.from_file(filepath=Path(fnMod), package_dir=None)
        # displayAssembly(fnAs, db_import)
        displayVoxelData(wsData, d, min_val, max_val, title=f"reference workspace for {robId}")

    """firstWS = all_results.pop(0)
    for w in all_results:
        print(np.array_equal(firstWS, w))
"""