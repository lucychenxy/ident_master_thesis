import os
import numpy as np
import matplotlib.pyplot as plt
import timor
from timor.Module import ModulesDB, ModuleAssembly
import pickle
import time
from pathlib import Path
from voxel_workspace_data_gen_fk import fk_voxel_workspace_2d_optim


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

    folder = 'Data_2023-07-01_16:05:10_r:100_s:1030301'
    robIds = ["a28d4138-595c-4c19-bd6f-87c91053f136", "2860a1b2-f210-4693-b926-1fcb0639a57a", "009a271e-051a-43d7-8d46-3f63c8c5a760", "d00ad984-bcca-4e8f-add6-fdac2a419281", "89aacb7b-b19d-4ce1-96d3-9e7de5d4f609", "3a6ff38c-075c-45f5-b8bf-eea38a445034", "2aa4447c-7457-4216-b835-67dee5b31ed5", "0255f164-d140-4952-9c66-a9478192ab51", "e429506f-2956-4a9e-97be-8351bbf04d6b", "f72c5ea1-bda7-4651-a376-99030554b524", "bab373c2-aafa-48c2-bc61-3a8078f18712", "df4f95ac-6184-449f-8565-def4db7883aa", "af3396c3-ac0a-49ea-8a5e-6fb595c457cb", "c1843584-e3e9-473f-9993-da86005394de", "98d0ab64-4a88-48df-bbcc-efe436fb171d", "a9e18a57-00a9-42df-8352-6163ccbe77bc", "63854b96-247e-4acf-8919-a765bb343e8c", "e4537c87-afde-4ede-9209-9d94e1511bae", "4063a33e-86c2-4904-9052-d1e649dc4f11", "f6a57ce4-60f8-4a3e-b9e5-ef40172dae7f", "e0e865e3-cc73-4b59-8c6d-9970bafbc8ec", "c7e9be65-515d-4a24-a883-4ae15206c32a", "6bdf3a5e-a732-4b9c-bb63-b262126083a6", "b41a3300-683f-48b9-b8c0-185795143dd5", "daa4b7c3-8323-42a2-9dd8-013feb8f7792", "ad66103c-119a-4d62-80a9-fd0c6fb0641e", "d2c24e6d-cd44-4beb-bace-0b061a5ceeed", "355f9431-8898-4687-aa13-a40d1f0c4fde", "6fd38542-624a-4d1a-b875-f8921404cbda", "efd6bad0-a43e-4d1b-898e-5d778e3f2330", "9d1c0f5f-3d88-4754-9e60-e62cd33f2007", "2319cb0b-d824-49a8-b6da-afa7ecbb7be3", "2fbc3c11-7ab9-4fcf-adfc-ee541eac580a", "93af4e75-4843-4d6b-9500-46d06f5585a0", "df85c24c-c268-44db-82c4-2c5f5fb00867", "5e4a1f2b-bae0-4793-8eb4-0ad85338a074", "0228ebe4-37f1-4563-ac0c-bccaff060efc", "f3af35d6-262e-4acb-a693-84d3b5c18e4c", "279e85c3-87d4-4727-8e9d-c560296f02f3", "1ccb2547-7744-42ff-b33c-8c0dc32b1c21", "2374f276-dd5d-4bd3-802f-624df177a327", "7dc85caf-d8cb-464a-96c8-e34191103eb7", "d765b25a-7a96-4d0f-bb05-8989fa10779a", "16c9176f-8492-4e11-8e69-282b0896220c", "e9a8ea15-0ceb-4dff-869e-34886edc3030", "5db8702a-b842-4fa8-8130-50207b0d6cd9", "a9a37b6c-5a24-4ca0-936f-5ce729946f8d", "e5830815-6d20-4c38-b374-fbf3e1064b96", "4882fa70-e5b9-4a67-8323-55f86e044c67", "fd9c83be-d293-458a-874a-1aa459c3fa19", "419a20e0-0206-4469-99b6-cc327f61f298", "cfccff20-17f1-450c-aff4-a2df0f7dc94e", "93cfccc9-108a-4696-b371-9fe82f9b0ad6", "a5ac898b-5a5e-49d7-b88b-ee6ab5ccb74f", "f03dcc53-e5ec-491a-a7f6-a8d88a0cbc77", "6191ae8a-0bd0-4f1f-920e-2ce5005f1ea1", "eca3002a-9b22-43d1-94dd-7010ee76df2e", "f73e40f1-3a84-41b0-99b6-1c42c6ef1b3e", "454b231c-6a47-4346-809d-2dd456a275a4", "15a47d0f-d5dd-46b9-bc45-951dcb14b462", "e619cbe0-ea80-47a0-af0d-6111241e3914", "f31ae60c-6924-4eac-b760-ce21e4d45844", "dd278fa6-12cd-4370-8eaf-c8b359d7448b", "ac9f3edb-2374-418a-9f55-c8c457773be2", "8c18a35b-f49b-4457-8cc1-722469515c41", "92a4058e-d825-488b-ba12-a7659270470f", "45673507-f8d5-4e68-b238-22524385bee7", "603c4a32-ff71-4bc0-a0e0-b84a976b6db1", "a004f93f-45a9-4ef5-ba23-5fe2080546b8", "12ec157f-dcc9-47f6-abf4-40dab3ece214", "740353fa-ddc8-443c-9b88-17c252d28697", "56535d39-f187-4aa4-9ea3-92164ec28790", "0b2c3d0d-ec87-43ed-9cc2-c44c58046207", "57afd2d5-7b27-4ec9-a91a-369a91246834", "0462bd22-b003-4292-9b96-7568cb6e2f6c", "4607962b-8c95-47d2-b401-22099456d5ea", "78ec03c9-053f-4c83-9f6b-b6b7c7ce05d9", "b5f4bf59-b0ad-4566-8cad-c3ed4d61002e", "6eed858a-620e-40b3-9a28-c840b81fcc91", "8292da67-b23e-4c72-8762-c42a6b529a63", "aeccfeac-9ae7-49e0-bdc0-babcefb550c1", "9a41d21a-9802-42f3-8553-506b16fe232d", "af5aceb1-dd5f-461a-9cb8-5fd6e2826d1c", "1bdfe045-cce9-497d-be35-657d842c2b9d", "27d0876f-f182-4a67-b172-a32ddfd7a4fc", "31932339-d0dd-4a66-b16b-ec9c464dff03", "6c001809-f57a-42ea-83af-55eab63d1272", "d6c45816-78c1-41e0-a250-b34b608be37e", "123fb332-783b-46b5-8db9-8b13cd6183b6", "c22724f9-4d38-4cf6-9194-ec4d23c140a9", "10dd7839-f1d7-4fa6-a4b2-f313c358efff", "ba5497ca-3871-4237-8468-ba5f5f481e51", "ff763044-6fa9-4e4e-af1c-b1acfb3e24d5", "3a025414-b962-4805-857d-f593e70c2d03", "17cf1d3d-62c9-417b-a6c4-2fd4f06a074c", "936ad7c2-ae12-4e88-84b0-2666e0d19c71", "ef39ef80-db1c-43ee-9516-d247e8c03056", "f1f727ae-7167-45bf-944c-9b9d8d8b22b9", "2b1e7be9-8af2-4ef5-a2de-18972bfcbf05", "2c1e5c0a-dfc9-43e3-bb3f-15294c0e4814"]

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
