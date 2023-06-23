import os
import numpy as np
import matplotlib.pyplot as plt
import timor
from timor.Module import ModulesDB, ModuleAssembly
import pickle
import time


def displayVoxelData(data, d, min_val, max_val, title, z_slice=-1):
    if z_slice > -1:
        new_data = data[:, :, z_slice].reshape(d, d, -1)
        data = new_data
    value_mapping = np.linspace(min_val, max_val, d)
    x, y, z = data.nonzero()
    if len(x) > 0:
        zipped_grid = list(zip(x, y, z))
        zipped_grid_scaled = list(zip(
            map(lambda i: value_mapping[i], x),
            map(lambda i: value_mapping[i], y),
            map(lambda i: value_mapping[i], z))
        )
        r = map(lambda c: data[c[0]][c[1]][c[2]], zipped_grid)
        zipped_grid_scaled_color = list(zip(
            map(lambda i: value_mapping[i], x),
            map(lambda i: value_mapping[i], y),
            map(lambda i: value_mapping[i], z),
            r
        ))
        grid_data_mp = np.array(zipped_grid_scaled_color)

        position_data = grid_data_mp

        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        img = ax.scatter(position_data[:, 0], position_data[:, 1], position_data[:, 2], c=position_data[:, 3], cmap=plt.cool())
        fig.colorbar(img)
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")
    plt.show()


def displayAssembly(assemblyFile, modulesDB):
    with open(assemblyFile, 'rb') as handle:
        json_assembly = pickle.load(handle)
    assembly = ModuleAssembly.from_json_data(json_assembly, modulesDB)
    robot = assembly.to_pin_robot()
    viz = robot.visualize()
    viz.updatePlacements(timor.visualization.VISUAL)
    i = 0
    while 100 > i:
        random_c = robot.random_configuration()
        robot.update_configuration(random_c)
        rob_tcp = robot.fk()
        viz.updatePlacements(timor.visualization.VISUAL)
        timor.utilities.visualization.place_arrow(viz=viz, name='1', placement=rob_tcp)
        time.sleep(0.02)
        i += 1


if __name__ == "__main__":
    base_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Data", "dev_data")
    folder = 'Data_2023-06-23_15:44:39_r:100_s:1000000'
    robIds = ["e259a528-02e9-4de7-8d12-cc201a911680", "76b76a8a-42ec-425c-bbee-aa0e525fe370", "ff2d804b-2e69-4a58-993e-b536b0dcc2f1", "b28cc942-5ab1-473d-ac1e-0c3d1722a8bb", "d8eabaff-6cc4-4099-9ae8-6e124004ef98", "1ec7e30c-579c-4136-8ab3-dbafdb04c6b8", "a0307099-e8a9-4c0d-a73c-0ca8ef2de281", "2e446ff8-cfed-43aa-b508-231fab5788d4", "e90ab73a-3a66-4f75-b160-a4bed3253d5a", "36545b0a-e35a-4ee8-aa1a-1704996f419e"]
    for robId in robIds:
    # robId = '52355d03-17f9-46eb-9c0c-99691a29659d'
        fws = f"Grid_Workspace_r:{robId}.npy"
        fas = f"Assembly_r:{robId}.pickle"
        fbn = f"Binary_Assembly_r:{robId}.npy"
        fmod = f"modulesDB.json"
        fnWs = os.path.join(base_path, folder, fws)
        fnAs = os.path.join(base_path, folder, fas)
        fnBn = os.path.join(base_path, folder, fbn)
        fnMod = os.path.join(base_path, folder, fmod)

        d = 100  # resolution
        min_val = -3  # minimum value of grid coordinate
        max_val = 3  # maximum value of grid coordinate

        wsData = np.load(fnWs)

        # load modulesDB
        db_import = ModulesDB.from_file(filepath=fnMod, package_dir=None)

        displayVoxelData(wsData, d, min_val, max_val, title="test display")
        displayAssembly(fnAs, db_import)
