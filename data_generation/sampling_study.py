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
from random import randint


if __name__ == '__main__':
    numb_robots = 1
    resolutions = [100]  # [25, 50, 75, 100]  # 10, 15, 20, 25] #, 30, 35, 40]
    resampling = [1, 3, 5, 8, 10, 12]
    numb_samples = [50000, 75000, 100000, 150000, 175000, 200000, 225000, 250000, 275000] #[10000, 30000, 50000, 80000, 100000, 150000, 175000, 200000, 225000, 250000]

    displayWS = True
    numb_slices = 5

    results = {}

    min_val = -2
    max_val = 2

    robotType = '3d default'

    if robotType == 'geometric primitive':
        modules = GeometricPrimitivesRevoluteOnly()
        assembly = random_assembly(2, modules)
        robot = assembly.to_pin_robot()
        while robot.has_self_collision():
            assembly = random_assembly(2, modules)
            robot = assembly.to_pin_robot()
        robots = [robot]
    elif robotType == '2d':
        numb_robots = 1  # number of robot assemblies to generate
        num_config = 10
        nModule_min = 3
        nModule_max = 7
        nJoint_min = 3
        nJoint_max = 6
        link_sizes = [.2, .3]
        rob_vis = False
        rob_save = False
        assemblies, modulesDB = generate_2d_robots(num_rob=numb_robots, num_config=num_config, nModule_min=nModule_min,
                                                   nModule_max=nModule_max, nJoint_min=nJoint_min,
                                                   nJoint_max=nJoint_max, link_sizes=link_sizes, visual=rob_vis, save=rob_save)
        assembly = assemblies[0]
        robot = assembly.to_pin_robot()
        robots = [robot]
    elif robotType == '3d default':
        robot = prebuilt_robots.get_six_axis_modrob()
        robots = [robot]

    # viz = robot.visualize()
    # viz.updatePlacements(timor.visualization.VISUAL)


    for d in resolutions:
        for robot in robots:
            print(f"Resolution: {d}")
            data_ik = []
            x = np.linspace(min_val, max_val, d)
            y = np.linspace(min_val, max_val, d)
            z = np.linspace(min_val, max_val, d)

            results[str(d)] = []

            fk_workspaces = {}

            # FK
            for s in numb_samples:
                print(f"computing fk with {s} samples...")
                start_fk = timer()
                ws = fk_voxel_workspace(
                    robot=robot,
                    min_val=min_val,
                    max_val=max_val,
                    resolution=d,
                    numb_samples=s,
                    r_factor=0,
                    ignore_self_collisions=False,
                    with_manip_index=True,
                    visualisation=False,
                    displayAllSamples=False,
                    saving=False,
                    file_name="",
                    info=False
                )
                ws_clean = np.nan_to_num(ws)
                stop_fk = timer()
                fk_workspaces[str(s)] = (ws_clean, round(stop_fk - start_fk, 2))  # safe workspace for slice-wise comparison with ik

            for slc in range(0, numb_slices):
                sliceId = randint(0, d - 1)
                zz = [list(z)[sliceId]]
                results[str(d)].append({})
                results[str(d)][slc]["robot"] = [len(robot.q), sliceId]
                results[str(d)][slc]['fk'] = {}

                # IK
                ref_ik = 0
                print(sliceId)
                print(zz)
                try:
                    start_iter_ik_opt = timer()
                    manip_iter = iterative_manip_matrix_opt(x, y, zz, 50, visual=False, rob=None, ignore_self_col=False)
                    np_data_iter_opt = np.asarray(manip_iter).reshape((d, d, -1))
                    x_ik, y_ik, z_ik = np_data_iter_opt.nonzero()
                    cnt_ik = len(x_ik)
                    stop_iter_ik_opt = timer()
                    print(f"Execution time Iterative-Ik for res {d}"
                          f"\n\tmanipCnt: {cnt_ik}\n\t"
                          f"time: {round(stop_iter_ik_opt - start_iter_ik_opt, 2)}s")
                    results[str(d)][slc]['ik'] = [cnt_ik, round(stop_iter_ik_opt - start_iter_ik_opt, 2)]
                    ref_ik = cnt_ik
                    if displayWS:
                        displayVoxelData(np_data_iter_opt, d, min_val, max_val, f"ik res: {d}")
                except Exception as e:
                    print("Exception computing IK:")
                    print(e)

                # FK slice evaluation:
                for sample_size in numb_samples:
                    data = fk_workspaces[str(sample_size)][0]
                    new_data = data[:, :, sliceId].reshape(d, d, -1)
                    x_fk, y_fk, z_fk = fk_workspaces[str(sample_size)][0].nonzero()
                    xy_slice = [cor for cor in zip(x_fk, y_fk, z_fk) if cor[2] == sliceId]
                    cnt_fk = len(xy_slice)
                    print(len(x_fk))
                    print(len(xy_slice))
                    if ref_ik == 0:
                        coverage = round((1 - cnt_fk / (d * d)) * 100, 2)
                    else:
                        coverage = round((cnt_fk / ref_ik) * 100, 2)
                    if coverage > 100:
                        coverage = round(100 - (coverage-100), 2)
                    print(f"Execution time FK for res: {d}"
                          f"\n\tsamples: {sample_size}"
                          f"\n\tmanipCount: {cnt_fk}"
                          f"\n\tcoverage: {coverage}%"
                          f"\n\ttime: {fk_workspaces[str(sample_size)][1]}s")
                    results[str(d)][slc]['fk'][str(sample_size)] = [sample_size, cnt_fk, coverage, fk_workspaces[str(sample_size)][1]]
                    if displayWS:
                        displayVoxelData(fk_workspaces[str(sample_size)][0], d, min_val, max_val, f"resolution: {d} sample count: {sample_size}", sliceId)

    print(results)


    coverage_by_sample = {}
    for n in numb_samples:
        coverage_by_sample[str(n)] = []
    for res in resolutions:
        for sli in range(0, numb_slices):
            rob_data = results[str(res)][sli]["robot"]
            ik_data = results[str(res)][sli]["ik"]
            for sample_size in numb_samples:
                fk_data = results[str(res)][sli]["fk"][str(sample_size)]
                coverage_by_sample[str(sample_size)].append(fk_data[2])

    for nn in numb_samples:
        print(f"Avg. Coverage with {nn} samples: {round(sum(coverage_by_sample[str(nn)])/len(coverage_by_sample[str(nn)]), 2)}%")
