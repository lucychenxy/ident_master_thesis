import os
import numpy as np
import matplotlib.pyplot as plt
import timor
from timor.Module import ModulesDB, ModuleAssembly
import pickle
import time
from pathlib import Path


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
    folder = 'Data_2023-06-30_23:43:07_r:100_s:1030301'
    robIds = ["ff472f3d-e349-437c-a727-7d47fdc1c4fe", "5f40b77a-74f5-4b45-ba00-13730af7ca77", "9fa78e67-fb6a-4f73-b5c1-9aedc72ed6eb", "1b7bfd0c-d48d-45c7-b672-9d46f61e547b", "5616c561-917b-4b0d-8232-80ef2f72a9c8", "48ce4de0-93e6-434b-b5a3-6d8bb118a590", "0cdff89e-3715-4dc3-9033-97959c5b0ef4", "0b8e5834-d86d-4956-aefc-9c6d6c7eaf4c", "1f4076d0-fedf-48d1-89dd-8d7ddb2da498", "ca8d9afa-c62e-48da-95dc-5028620753ca", "58e20904-4cb0-4d70-b2e7-685a9c471aaf", "0ff041fe-163e-4e23-aee5-8a9fe4b030b5", "7f792a79-1bd3-4a57-8072-b63b9b9da376", "05e893eb-b0ef-43c9-bfd7-159a283b7539", "b60fa62d-7361-4310-9006-5818313fe0ba", "fc96d8b2-6a0a-4a44-81f0-00db8a520e82", "db2bf366-61b0-482e-959a-6e3ec6033c79", "1c6ce4ee-6e64-446d-bc42-03882c0b8804", "6214cb41-f127-40e9-82e7-1728d68476ca", "8e9b1547-8515-4c68-ae92-8d173c911aaf", "a94b1e37-488e-4a97-97f0-508c81ca2b57", "03da717e-4da9-49ae-a7e0-d4d91cbb018e", "e5059983-1354-4814-9f86-7676e51ec0dc", "14c22e30-9553-4779-882b-7d48d805c7cd", "a009e1a0-ea65-4bcb-996d-99fed0b53786", "da34af98-525a-4faf-a55a-9eb09504864d", "618c22ce-bc64-45b7-9960-d4233a0156e2", "583bfa96-e538-48e4-9616-f7fac42868d9", "e4436e32-842b-4399-bf2d-6d6bd63b882f", "5c8ead6a-0f48-4744-ad64-f0043bd3bc19", "cae28d49-1ed2-42d2-9d1f-2d3829a81e3f", "7c501f35-ebfe-4766-9dd1-be7eab0dfd92", "9c8304eb-4507-4024-b6f5-bc1480ef163c", "d41bbd91-1ec8-4cd0-a6e8-1df84523802f", "81fa0942-b870-4610-9667-4f7f6e30fe6a", "5196c7da-99d4-4dc4-962d-aa8a36dcf6ca", "c58ebef0-2e85-4a8f-a0a3-bdc0119ed460", "4bff691c-afcf-4718-81b1-81a2636487cf", "28c7aae4-e515-4622-bd80-0e747f152acd", "a376e5e9-b3c1-4b0a-a603-dac862c652e3", "7efd3271-a06e-4e98-850a-070202b77e00", "431cc107-b481-4fb2-9256-970dedae7bdc", "0d7d1a12-f49e-4389-a173-075ec7f5ebdd", "b80b0691-ef88-41dc-a5ad-8336f7661f7d", "a1eb7683-de22-4e2a-8214-3d1d01e93abc", "8b5829e5-9507-447b-80be-b35ce2d2bedf", "7cf629aa-152b-400d-87e8-cbc9da1331fa", "28b9bec2-8902-4fb2-8814-f23e2372fe9a", "14b6e6e9-2a48-4092-8a98-80e0cc79be64", "04882b20-bfce-4d31-9103-06cd86187350", "3e27fd26-e0f1-4364-bb8d-bbdcef340acd", "83ab67c9-cb90-4ad8-a304-7178a352e895", "ed0445cd-cc1c-4ad2-8667-6bd76568d9b5", "3e4976a2-a80d-4746-8c98-87d6b2ed0f87", "5ffc3c86-f57f-4b08-95f9-0b1f51459c65", "e341334b-9dca-4a35-92a8-108888dfbeb6", "d65f0464-e913-4e50-8e24-e4e79e654b63", "540fa840-1940-4f1e-9cd4-022472739e24", "8a894d62-42be-4ede-a502-9cc9f38257f5", "7f12bcf7-1bfa-4687-be51-839a39e8ec34", "e1e57243-5e6f-42d5-9947-fd6fb3480618", "86bab4f0-4877-48e0-9917-3e737acfeecb", "418c99af-ce46-4e68-b55c-641c3c6c0d65", "8f1f8527-3f70-40e0-a602-6352f2a73beb", "abc60558-755a-4f08-a400-f9aed86f03af", "81088b03-bc5b-4f2f-ad4e-e653eeed70d6", "9dcfd14e-a678-44b8-8064-a1e62a02e198", "90e5e6dd-b11d-491f-bbb0-a7fc1b1f94dd", "32d4e1e9-fb4f-4234-ab4e-09c1e2f5fb7d", "a7715822-129e-4127-9961-ec19a9bdd1a8", "657ab971-ac47-4d7e-8cc4-6d96f9f94818", "57f20607-2d27-4426-82b4-4249b28de32f", "3a02c3e9-54dd-4f98-a15c-73708d5cf449", "0971923c-6cb4-41b9-b78d-c6af68a7927d", "300534c6-157a-4601-9205-271af5b8a5ea", "645ecf8f-ed22-493c-b49e-47b2934fda6f", "adb35cbb-2373-4aab-a563-8b7cc4e43699", "c6be6c0d-bac9-46d5-8537-3b0d334b91bb", "50fd812e-6435-4e62-86e4-fdb81e6c7038", "4e1faf72-ef26-428a-aaa5-1bb216f1e648", "9c4dfb01-468f-4df4-b1f9-331d91cd192b", "5d4f4d67-7ed7-49f5-80d4-51ed16d34475", "9b5d1d5b-e459-45dc-984e-926dd861e434", "8d8eaadb-be57-4d89-a802-8434491b14b4", "eb81d19f-bcb2-4829-b5b6-51ff4345a247", "0f4fa040-720f-45f0-bcb1-ac64ba2811a4", "64f2cb1d-9bb2-43a7-bbc7-b0d792900795", "77e9cb37-2c4b-4ca9-9d76-f10116e37870", "80b3d8c5-736c-490d-a4c6-7ca584420edf", "3850dfe2-12ef-4b46-9c6d-9b90da1108c7", "f3c0abb4-267b-4f41-907a-d1c324bcda8e", "e85d16aa-1b3b-46bd-844c-ae5b5c2d1253", "d0e97dfb-f714-4e04-af1b-91a575989c7c", "5d83e0a8-c80d-45c9-a6d3-0296b6aa2386", "33af0bef-c965-4e29-81a0-945864b5ef07", "72bd199a-d469-4a70-8c92-924f0bda0d5e", "16dea973-0b77-42e3-b7c3-94f4af3ce519", "21d1d541-0b26-4dac-967d-64f39d87f0a8", "93141280-19ff-4cee-a134-a545140ea1e6", "4b53613a-a12b-4935-8aab-9cd704e60315"]
    for robId in robIds:
    # robId = '52355d03-17f9-46eb-9c0c-99691a29659d'
        if compressed:
            fws = f"Grid_Workspace_r:{robId}.npz"
        else:
            fws = f"Grid_Workspace_r:{robId}.npy"
        fas = f"Assembly_r:{robId}.pickle"
        fbn = f"Binary_Assembly_r:{robId}.npy"
        fmod = f"modules.json"
        fnWs = os.path.join(base_path, folder, fws)
        fnAs = os.path.join(base_path, folder, fas)
        fnBn = os.path.join(base_path, folder, fbn)
        fnMod = os.path.join(base_path, folder, fmod)

        d = 101  # resolution
        min_val = -3  # minimum value of grid coordinate
        max_val = 3  # maximum value of grid coordinate

        if compressed:
            wsData = np.load(fnWs)["arr_0"]
        else:
            wsData = np.load(fnWs)

        # load modulesDB
        db_import = ModulesDB.from_json_file(filepath=Path(fnMod), package_dir=None)

        displayVoxelData(wsData, d, min_val, max_val, title="test display")
        # displayAssembly(fnAs, db_import)
