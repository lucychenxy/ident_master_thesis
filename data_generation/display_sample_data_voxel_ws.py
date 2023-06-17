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
    folder = 'Data_2023-06-12_10:31:21_r:32_s:27000'
    robId = 'd0d59f06-3bb4-4919-95be-7203dce0b4c2'
    fws = f"Grid_Workspace_r:{robId}.npy"
    fas = f"Assembly_r:{robId}.pickle"
    fbn = f"Binary_Assembly_r:{robId}.npy"
    fnWs = os.path.join(base_path, folder, fws)
    fnAs = os.path.join(base_path, folder, fas)
    fnBn = os.path.join(base_path, folder, fbn)

    d = 30  # resolution
    min_val = -2  # minimum value of grid coordinate
    max_val = 2  # maximum value of grid coordinate

    wsData = np.load(fnWs)

    # load modulesDB
    dbRoot = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Robots2D')
    file_path_db = os.path.join(dbRoot, "Modules_2D_20.0_50.0")
    db_import = ModulesDB.from_file(filepath=file_path_db, package_dir=None)

    displayVoxelData(wsData, d, min_val, max_val, title="test display")
    displayAssembly(fnAs, db_import)
