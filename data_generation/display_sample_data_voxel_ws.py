import json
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
        #img = ax.scatter(position_data[:, 1], position_data[:, 2], c=position_data[:, 3], cmap=plt.cool())
        fig.colorbar(img)
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")
        ax.set_xlim(-3,3)
        ax.set_ylim(-3,3)
    else:
        print(f"No WS for {title} found!")
    plt.show()


def displayAssembly(assemblyFile, modulesDB):
    with open(assemblyFile, 'rb') as handle:
        json_assembly = pickle.load(handle)
    assembly = ModuleAssembly.from_json_data(json_assembly, modulesDB)
    robot = assembly.to_pin_robot()
    # fk_voxel_workspace_2d_optim(
    #     robot=robot,
    #     min_val=min_val,
    #     max_val=max_val,
    #     resolution=101,
    #     numb_samples=20000,
    #     r_factor=0,
    #     ignore_self_collisions=False,
    #     with_manip_index=True,
    #     visualisation=True,
    #     displayAllSamples=True,
    #     saving=False,
    #     file_name="",
    #     compressed=True,
    #     info=True
    # )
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
    # folder = 'Data_2023-07-01_15:51:54_r:100_s:1030301'
    # robIds = ["dfda0577-6de8-42ea-ac77-09840688702b"]

    folder = 'Data_2023-07-01_19:23:58_r:10000_s:1030301'

    allRobIds = []
    robots_file_path = os.path.join(base_path, folder, "robot_names.json")
    with open(robots_file_path, "r") as robots_file:
        allRobIds = json.load(robots_file)

    print(f"found {len(allRobIds)} robot assemblies")

    # robIds = ["6b1979ae-e6c5-407f-8e3b-533b0b0b81c9", "0ea229ac-e8f3-4a63-9716-337612e27efe", "f26d3d02-cd4a-41a0-aa83-ab7d18600ad9", "330d009e-c8df-4c7b-a534-8cd0497e2999", "570b9e0e-fabe-48a3-8c2a-7add41254dd8", "5eb1d691-a3af-4922-8617-8f58d7a91734", "9ecb812d-090b-48c9-a0af-2919ec8e344b", "c31fca72-b4df-44c2-9b56-70cc6ca24dc7", "41942b7e-5ebd-4344-b060-a61890562e1c", "69ff7d9f-378f-4ab1-b82b-cd6d5966743c", "5c68d868-f11d-4c28-898c-3349c9fb6bdb", "24cd187f-8ff1-44fa-8b13-a07b59062632", "88ac7e78-e55e-4449-b95f-23e3d1745121", "dd2c2739-8ee2-485a-98e4-6ea8c6ede0f4", "3c3422dc-ae9a-4906-a7c5-b383675bbc07", "3ef4a743-c65c-45b0-8383-d13461fa0a37", "41b8522e-f2e0-47c8-89ae-659b593b3ade", "f6a7fcc0-c5a0-4a12-bb26-a7b2a99c5138", "914276bb-ca0a-450a-87fb-8cda837f330e", "d6bc62ff-419d-4f0b-96f7-fb0fdc0c3d43", "849368e6-1621-4759-98a9-db41b1fcbf49", "11410b77-41fb-4fea-a7ec-99ebb0913e5c", "2cbc8084-d8c6-4bbf-9308-2c3e24ee4ad3", "64d06203-1876-4eac-ac3a-e53be89b50bf", "9535fd40-d475-451b-9baf-01823099bb0b", "8a7549bf-d3e7-4d5e-9c38-253db4bbecab", "51cb3255-682f-4041-8dbd-64eeb265b864", "1b8ad2ac-483f-4329-a056-85e2d6f1ca5f", "ae79d093-459b-4a4a-aa78-855dfb9497f6", "f8d17e6e-f512-45e3-b6e3-e44d5373b096", "c5cd9722-edec-4b5a-b7e5-bc043a7626f1", "b84929d9-56c0-49e4-9409-d09bc2efcd23", "13d61659-829b-4850-809b-a26313bd400e", "c2b440ee-f231-492e-b126-90a91a12d075", "15a3fb76-954c-4783-8956-2ab83d571ba0", "d4cdd36b-4612-4505-87fe-ea3bbf786201", "e9a4e640-4ad2-43e9-921a-7c00590ca46c", "57c3b073-c8ea-40e2-8f90-676daebe814b", "2db01d05-b3bb-4062-a443-708550a01b28", "2b9a9a91-ef17-4ee2-bae1-4dde5caed8c5", "64a2c871-a692-4349-b86d-9107a9a6c38e", "bb25babc-418e-4fde-94d2-aa23965ff914", "5e0f288e-7eef-40d2-8f0c-78d455298ce4", "8198363c-4010-4b63-a191-fec5b25297d7", "af42f5e5-631a-4330-9a45-1a5e5d4dfdda", "abe99f4f-b0ea-4090-8c8e-37244f5861d9", "16c2f7f1-ba53-488d-8959-b4bdcd829686", "392f5086-ef73-4287-9a52-09eff8205266", "c71c7129-b022-464d-a045-0f1ad2f0d0b8", "7e75f241-b458-402f-b469-c2cf670db03a", "551b19e4-1791-4722-a639-ffb7f743c6d0", "d1c1105c-776a-4367-83c4-e44977eeafc0", "b9810eb0-2ccb-4331-986e-67220a29eb8b", "ad1f6b62-189b-4a97-9a70-86a5bcb3c258", "5d9486db-c646-41c7-ade8-e6d2fef876d4", "8ece2285-d720-4cca-9354-94002c28edd2", "38877517-d7bc-4f30-880b-cab5c689bdac", "0dc807bf-d073-4068-bb39-67621fffb7d9", "54c563fd-00ec-450a-bf3b-e3cca9948a8a", "76cb5c69-9a48-4425-9760-b139190664e8", "a6e1ce75-1a83-45f6-aa51-7f6a58796989", "cea69a62-ca7c-498b-bbb6-9e776e765399", "03ea6c91-8e35-4767-aa31-143e6b17c1c6", "355d72c2-c8e1-4d22-83ad-f756638a63bb", "6e28c056-1fac-407b-971f-9550c5c8c9ee", "99652bcb-bf69-4f85-8ff3-5324b25c5481", "676cba26-9b39-4cbf-91c8-515200f0b180", "7cb1f544-cdba-489c-a494-6f8eb9669e2e", "630e8b0e-0588-4e00-aea1-8947dc5d4898", "becd8989-c8b7-4790-b0a4-d51c8fda67cd", "714f9ec8-32b9-4f0b-9f66-b75407910d70", "1e129d0b-52fa-4fa1-9136-0d059bcaa9cc", "2aaf0edd-12dd-40f4-a8b6-4cd0100e0946", "ca51987d-c8c9-4209-82c5-bb646f5ccf03", "61befec2-0e75-4fbd-b6f0-765235c6219a", "ec64c290-8921-4dc1-85cd-da243cc38587", "56fec7f2-391f-44ab-9162-6e7f0d9a0042", "5b1e3c21-cec3-423c-8df1-6902ad69f1c3", "1bf27fea-a17f-4d1c-9374-d78f8c06d512", "fb4ef55f-e000-4105-a464-2961b27ea59c", "51e86de7-0ebf-4b8d-b19b-762092392d94", "7de733c5-b9d4-4c4b-b5af-cc4e813777f2", "10b695bf-28d3-4b56-843e-632753689cb6", "8ca0b06a-840b-4005-8b57-49e847fa1204", "a81297ce-6b07-430c-bd7e-49a1f7d1d2fc", "f2f2193f-35f3-4dff-9909-cf11f0633a6f", "22a5cc8e-4724-476a-855c-d93e555be911", "2b05b995-3214-4119-a9af-ad243a7dbeef", "df7f6400-78f8-49f9-84c4-5fe86e6d272c", "2de4ec41-6516-4c62-89b0-94d575c0d42c", "110c0c6f-477f-4b08-b1b5-729945e0b576", "e9d3a28f-7e38-4b1d-ad25-9d7495716d8d", "9a1ee915-c144-4cdf-a545-1c1638450a08", "1c9131de-670c-49fb-8e42-6ee0921fd9af", "dfd62787-023e-4af7-b425-f72e461cd5c5", "8dabc6e3-758a-45f2-b3cd-e61d15597ecb", "1a06eede-0f5c-48bd-89fb-6fb37c32cda1", "c6efcb68-4b2b-428d-af4e-ae50724bb354", "b1cfcd1b-64f5-496a-abb3-f599ba9f6aff", "5df01787-6d30-464d-bf32-a59463d06776"]
    robIds = allRobIds[:10]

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
        displayAssembly(fnAs, db_import)
