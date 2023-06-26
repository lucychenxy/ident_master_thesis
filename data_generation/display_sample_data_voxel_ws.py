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
    compressed = True
    base_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Data", "dev_data")
    folder = 'Data_2023-06-26_09:36:02_r:100_s:1000000'
    robIds = ["eb1bdefd-ff2d-4aaa-be9d-544387449b32", "f240bd80-8296-49b2-bab2-64288cd01f4b", "e0af01bf-5d79-4153-ba18-5eb724aea1f4", "706d5020-184b-4595-8308-8f0fe3f4440d", "e1f6bde2-3b22-405e-b7a0-06020fa7e777", "7a8a35e0-c315-4167-a830-dc310ace0b30", "25700d8b-8954-42b7-bb47-07b62a2078dc", "230cd924-4fd2-4178-9f33-313255a5f6e7", "e35702bc-2b45-4dbd-9fb1-09e166265f20", "17396929-a730-4b94-835a-70a047c787b4", "ffd1c3c7-a279-4b24-bcb5-5e78ac3bf9bf", "964af5af-9f20-4782-9cd9-af0ca980ae8a", "db5c57a1-eb55-4886-8264-b568bf843fe1", "51344444-e159-40ad-a480-2dd57c751a28", "7e1ac7d7-f5e0-4b8f-9476-dfef4d0a94a1", "e8f962d9-00d2-4b73-9181-5ba42bfb08eb", "7a97a53c-2ca7-4f47-b3c1-b46f553cbc36", "7d5867bb-24ad-431b-bb36-25d7b2a82b99", "888f0ad1-0926-4471-abc7-e56f5bfcddbb", "5251bbd0-552e-4ff7-906b-3ad9df40b273", "da339934-6e25-4e72-8a32-fe82b8289ba0", "666122b9-9c29-4b98-80d9-a83b9c3c2d2c", "79c43cd5-280f-40ac-b628-da43d70be345", "ba51fa7d-fae6-4c4c-9339-8a5c94474784", "0df23377-c7f9-4f75-b303-627fd4a9ebd3"]
    for robId in robIds:
    # robId = '52355d03-17f9-46eb-9c0c-99691a29659d'
        if compressed:
            fws = f"Grid_Workspace_r:{robId}.npz"
        else:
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

        if compressed:
            wsData = np.load(fnWs)["arr_0"]
        else:
            wsData = np.load(fnWs)

        # load modulesDB
        db_import = ModulesDB.from_file(filepath=fnMod, package_dir=None)

        displayVoxelData(wsData, d, min_val, max_val, title="test display")
        displayAssembly(fnAs, db_import)
