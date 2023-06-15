import timor
from timeit import default_timer as timer
import numpy as np
import itertools
from timor.utilities import prebuilt_robots
from voxel_workspace_data_gen_ik_helper import iterative_manip_matrix_opt
from display_sample_data_voxel_ws import displayVoxelData, displayAssembly
from voxel_workspace_data_gen_fk import fk_voxel_workspace
import os
from Robots2D.data_gen_2d import generate_2d_robots
import datetime as dt
from archive_data_generation.automatic_data_generation_helper import GeometricPrimitivesRevoluteOnly
from timor.utilities.prebuilt_robots import random_assembly


if __name__ == '__main__':
    numb_robots = 1
    resolutions = [100]  # 10, 15, 20, 25] #, 30, 35, 40]
    resampling = [1, 3, 5, 8, 10, 12]
    numb_samples = [10000, 30000, 50000, 80000, 100000, 150000]

    min_val = -1
    max_val = 1

    robotType = '2d'

    if robotType == 'geometric primitive':
        modules = GeometricPrimitivesRevoluteOnly()
        assembly = random_assembly(2, modules)
        robot = assembly.to_pin_robot()
        while robot.has_self_collision():
            assembly = random_assembly(2, modules)
            robot = assembly.to_pin_robot()
    elif robotType == '2d':
        numb_robots = 1  # number of robot assemblies to generate
        num_config = 10
        nModule_min = 3
        nModule_max = 7
        nJoint_min = 3
        nJoint_max = 6
        link_sizes = [.2, .3]
        rob_vis = True
        rob_save = False
        assemblies, modulesDB = generate_2d_robots(num_rob=numb_robots, num_config=num_config, nModule_min=nModule_min,
                                                   nModule_max=nModule_max, nJoint_min=nJoint_min,
                                                   nJoint_max=nJoint_max, link_sizes=link_sizes, visual=rob_vis, save=rob_save)
        assembly = assemblies[0]
        robot = assembly.to_pin_robot()
    elif robotType == '2d':
        robot = prebuilt_robots.get_six_axis_modrob()

    viz = robot.visualize()
    viz.updatePlacements(timor.visualization.VISUAL)

    for d in resolutions:
        data_ik = []
        x = np.linspace(min_val, max_val, d)
        y = np.linspace(min_val, max_val, d)
        z = np.linspace(min_val, max_val, d)

        # IK
        try:
            start_iter_ik_opt = timer()
            manip_iter = iterative_manip_matrix_opt(x, y, [0.01], 50, visual=True, rob=robot, with_self_col=False)
            np_data_iter_opt = np.asarray(manip_iter).reshape((d, d, -1))
            x, y, z = np_data_iter_opt.nonzero()
            cnt_ik = len(x)
            stop_iter_ik_opt = timer()
            print(f"Execution time Iterative-Ik for res {d} manipCnt: {cnt_ik}: {stop_iter_ik_opt - start_iter_ik_opt}")
            displayVoxelData(np_data_iter_opt, d, min_val, max_val, f"ik res: {d}")
        except Exception as e:
            print("Exception computing IK:")
            print(e)

        # # FK
        # for r in resampling:
        for s in numb_samples:
            start_fk = timer()
            ws = fk_voxel_workspace(
                robot=robot,
                min_val=min_val,
                max_val=max_val,
                resolution=d,
                numb_samples=s,
                r_factor=0,
                ignore_self_collisions=True,
                with_manip_index=False,
                visualisation=False,
                displayAllSamples=True,
                saving=False,
                file_name="",
                info=False
            )
            ws_clean = np.nan_to_num(ws)
            x, y, z = ws_clean.nonzero()
            cnt_fk = len(x)
            stop_fk = timer()
            # print(f"Execution time FK for res: {d} & r: {r} samples: {d*d*d*r} manipCount: {cnt_fk}: {stop_fk - start_fk}")
            print(f"Execution time FK for res: {d} samples: {s} manipCount: {cnt_fk}: {stop_fk - start_fk}")
            displayVoxelData(ws_clean, d, min_val, max_val, f"resolution: {d} sample count: {s}")
