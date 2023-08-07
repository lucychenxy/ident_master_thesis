import os, sys
from pathlib import Path
import json

import numpy as np
import torch

base_path = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(base_path))
from model import BinaryTwoDimLSTMModel
from timor.Module import ModulesDB
from data_generation.display_sample_data_voxel_ws import displayVoxelData
from utils.metrics import *


def predict_workspace(model, inputs):
    length = inputs.shape[0]
    inputs = torch.unsqueeze(torch.from_numpy(inputs.astype('float32')), 0)
    length = torch.tensor([length,])
    model.eval()

    with torch.no_grad():
        out = model(inputs, length)
    return out.detach().numpy()


if __name__ == '__main__':
    # Input (Binary assembly:
    VISUAL_TYPE = "binary" # "reg_from_scratch", "binary"
    folder = "robots_10k"
    robots_to_test = os.path.join(base_path, 'data', 'model_results_by_hand', 'robots_diff_joints.json')
    robotIds = []
    with open(robots_to_test, "r") as robots_file:
        robotIds = json.load(robots_file)

    # Model:
    if VISUAL_TYPE == 'binary':
        model_path = os.path.join(base_path, 'final_models', 'model_binary_precision_best')
    elif VISUAL_TYPE == 'reg_from_scratch':
        model_path = os.path.join(base_path,'final_models', 'model_reg_from_scratch')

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

    all_results = []

    for robId in robotIds:
        fws = f"Grid_Workspace_r:{robId}.npz"
        fas = f"Assembly_r:{robId}.pickle"
        fbn = f"Binary_Assembly_r:{robId}.npy"
        fmod = f"modules.json"
        fnWs = os.path.join(base_path, 'data', folder, fws)
        fnAs = os.path.join(base_path, 'data', folder, fas)
        fnBn = os.path.join(base_path, 'data', folder, fbn)
        fnMod = os.path.join(base_path, 'data', folder, fmod)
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