from datetime import datetime as dt
from timor.utilities import prebuilt_robots
import timor
import time
import numpy as np
import matplotlib.pyplot as plt
from timeit import default_timer as timer
from timor.Robot import PinRobot
import os
from fk_sampling_helper import deliberate_configuration_sampling
from RobotsGen.robot_factory import create_modules_for_2d
from RobotsGen.robot_factory import create_modules_for_3d
from timor.utilities.tolerated_pose import ToleratedPose, Transformation


"""
    file used for exploring alternative workspace generation method of mixed FK & IK
    still WIP, if you want to run it please move it in the data_generation folder first to resolve import errors 
"""


def ik_translation_cost(robot, joints, goal):
    current = robot.fk(joints, kind='tcp')
    delta = current.distance(goal)
    translation_error = delta.translation_euclidean
    return translation_error


def round_to_scale(p, min_val, max_val, res):
    x_p, y_p, z_p = p[0], p[1], p[2]
    step = (max_val - min_val) / (res - 1)
    x_p = (round((x_p - min_val) / step)) * step + min_val
    y_p = (round((y_p - min_val) / step)) * step + min_val
    z_p = (round((z_p - min_val) / step)) * step + min_val
    p_s = np.asarray([x_p, y_p, z_p])
    return p_s


def get_index_by_coord(p, min_val, max_val, res):
    x_p, y_p, z_p = p[0], p[1], p[2]
    step = (max_val - min_val) / (res - 1)
    x_p = (round((x_p - min_val) / step))
    y_p = (round((y_p - min_val) / step))
    z_p = (round((z_p - min_val) / step))

    x_p = max(0, x_p)
    x_p = min(x_p, (res - 1))
    y_p = max(0, y_p)
    y_p = min(y_p, (res - 1))
    z_p = max(0, z_p)
    z_p = min(z_p, (res - 1))

    return [x_p, y_p, z_p]


def get_coord_by_index(x, y, z, min_val, max_val, res):
    vals = np.linspace(min_val, max_val, res)
    return [vals[x], vals[y], vals[z]]


def hybrid_voxel_workspace(
        robot: PinRobot = None,
        min_val: int = -1,
        max_val: int = 1,
        resolution: int = 11,
        numb_samples: int = 1,
        ignore_self_collisions: bool = True,
        with_manip_index: bool = True,
        visualisation: bool = False,
        displayAllSamples: bool = False,
        saving: bool = True,
        file_name: str = "",
        compressed: bool = False,
        info: bool = False
):
    # Information about execution
    start_hybrid = None
    if info:
        start_hybrid = timer()

    # Data generation:
    data = []
    vals = np.linspace(min_val, max_val, resolution)
    data_grid = np.zeros((resolution, resolution, resolution))
    self_col_cntr = 0

    all_samples = []

    # FK sampling
    for i in range(0, numb_samples):
        random_c = robot.random_configuration()
        robot.update_configuration(random_c)
        if (not ignore_self_collisions) and robot.has_self_collision():
            if info:
                print(f"self coll at sample {i} with configuration {random_c}")
            self_col_cntr += 1
            i -= 1
        else:

            robFk = robot.fk()
            all_samples.append(robFk.projection.roto_translation_vector[-3:])
            try:
                robManip = robot.manipulability_index() if with_manip_index else 1
            except Exception as e:
                print(e)
                robManip = 1.0
            index = get_index_by_coord(robFk.projection.roto_translation_vector[-3:], min_val, max_val, resolution)
            # print(f"s_{i} fk {robFk.projection.roto_translation_vector[-3:]} --> {index} index")
            if data_grid[index[0]][index[1]][index[2]] == 0.0:
                data_grid[index[0]][index[1]][index[2]] = robManip

    # Find gaps in WS
    ik_test_list = []
    x, y, z = data_grid.nonzero()
    zipped_grid = list(zip(x, y, z))
    min_x = min(x)
    max_x = max(x)
    min_y = min(y)
    max_y = max(y)
    min_z = min(z)
    max_z = max(z)
    for xx in range(min_x, max_x + 1):
        for yy in range(min_y, max_y + 1):
            for zz in range(min_z, max_z + 1):
                toTest = (xx, yy, zz)
                if toTest not in zipped_grid:
                    ik_test_list.append(toTest)

    # Fill in gaps with IK
    print(f"checking {len(ik_test_list)} positions with ik")
    ik_cntr = 0
    current_config = robot.random_configuration()
    print(current_config)
    tolerance = (abs(min_val) + abs(max_val)) / (resolution - 1)
    print(tolerance)
    for p in ik_test_list:
        t = Transformation.from_translation(get_coord_by_index(p[0], p[1], p[2], min_val, max_val, resolution))
        p_pose = ToleratedPose(t)
        ik_q, ok = robot.ik_scipy(p_pose, ignore_self_collision=ignore_self_collisions, q_init=current_config,
                                  max_iter=30, ik_cost_function=ik_translation_cost,
                                  ftol=tolerance)
        current_config = ik_q
        if ok:
            robot.update_configuration(ik_q)
            try:
                robManip = robot.manipulability_index() if with_manip_index else 1
            except Exception as e:
                print(e)
                robManip = 1.0
            data_grid[p[0]][p[1]][p[2]] = robManip
            ik_cntr += 1
    print(f"found {ik_cntr} additional points with ik")

    # Information about execution
    if info:
        end_hybrid = timer()
        print(f"Execution time: {end_hybrid - start_hybrid}s")
        print(f"Grid: {resolution}x{resolution}x{resolution} = {resolution * resolution * resolution} voxels")
        print(f"Sampling: {numb_samples} random configurations")
        print(f"resulting in non_zero points: {len(data_grid.nonzero()[0])}")
        print(f"encountered {self_col_cntr} self-collisions while sampling")
        print(f"discrete values:\n{vals}")

    # saving
    if saving:
        if compressed:
            np.savez_compressed(file_name, data_grid)
        else:
            np.save(file_name, data_grid)

    # display:
    if visualisation:
        value_mapping = np.linspace(min_val, max_val, resolution)
        data = data_grid
        x, y, z = data.nonzero()
        zipped_grid = list(zip(x, y, z))
        r = map(lambda c: data[c[0]][c[1]][c[2]], zipped_grid)
        zipped_grid_scaled_color = list(zip(
            map(lambda x_i: value_mapping[x_i], x),
            map(lambda y_i: value_mapping[y_i], y),
            map(lambda z_i: value_mapping[z_i], z),
            r
        ))
        grid_data_mp = np.array(zipped_grid_scaled_color)
        position_data = grid_data_mp
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        ax.set_title("visualized hybrid")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")
        img = ax.scatter(
            position_data[:, 0],
            position_data[:, 1],
            position_data[:, 2],
            c=position_data[:, 3],
            cmap=plt.cool()
        )
        fig.colorbar(img)
        plt.show()

    if displayAllSamples:
        value_mapping = np.linspace(min_val, max_val, resolution)
        # print(value_mapping)
        x_data = list(map(lambda q: q[0], all_samples))
        y_data = list(map(lambda q: q[1], all_samples))
        z_data = list(map(lambda q: q[2], all_samples))

        samplePlt = plt.figure()
        bx = samplePlt.add_subplot(projection='3d')
        bx.scatter(
            x_data,
            y_data,
            z_data
        )
        bx.set_title(f"visualized hybrid samples: {numb_samples}")
        bx.set_xlabel("x samples")
        bx.set_ylabel("y samples")
        bx.set_zlabel("z samples")
        plt.show()

    return data_grid


if __name__ == '__main__':
    robot_type = '3d'
    robot = prebuilt_robots.get_six_axis_modrob()
    robot._name = "Default-6-axis"

    # Settings:
    min_val = -3  # minimum value of grid coordinate
    max_val = 3  # maximum value of grid coordinate
    d = 100  # resolution
    ignore_self_collisions = False
    with_manip_index = True
    visualisation = True  # show workspace visualisation
    saving = False  # save to file
    number_of_samples = 20000

    data_store_base_path = os.path.join(os.getcwd(), "Data", "dev_data")

    file_name = f"Grid_Workspace_{robot._name}_{dt.now().strftime('%Y-%m-%d_%H:%M:%S')}" \
                f"_samples:_{number_of_samples}.npy"
    assembly_file_name = f"Assembly_{robot._name}_{dt.now().strftime('%Y-%m-%d_%H:%M:%S')}" \
                         f"_samples:_{number_of_samples}.npy"
    fn = os.path.join(data_store_base_path, file_name)

    numb_robots = 1  # number of robot assemblies to generate
    num_config = 0
    nModule_min = 3
    nModule_max = 12
    nJoint_min = 1
    nJoint_max = 6
    link_sizes = [.2, .3]
    rob_vis = False
    rob_save = False

    if robot_type == '2d':
        assemblies, modulesDB = create_modules_for_2d(num_rob=numb_robots, num_config=num_config,
                                                      nModule_min=nModule_min,nnModule_max=nModule_max,
                                                      nJoint_min=nJoint_min, nJoint_max=nJoint_max,
                                                      link_sizes=link_sizes, visual=rob_vis, save=rob_save)
    elif robot_type == '3d':
        # TODO: implementation for 3d robot generation
        assemblies, modulesDB = create_modules_for_3d(num_rob=numb_robots, nJoint_min=nJoint_min,
                                                      nJoint_max=nJoint_max, mdb="geometric_primitive", modulesDB=None)

    assembly = assemblies[0]
    robot = assembly.to_pin_robot()

    hybrid_voxel_workspace(
        robot=robot, min_val=min_val, max_val=max_val, resolution=d, numb_samples=number_of_samples,
        ignore_self_collisions=ignore_self_collisions, with_manip_index=with_manip_index,
        visualisation=True, saving=False, file_name=fn, info=True
    )

    viz = robot.visualize()
    viz.updatePlacements(timor.visualization.VISUAL)
    i = 0
    while 100 > i:
        random_c = robot.random_configuration()
        robot.update_configuration(random_c)
        rob_tcp = robot.fk()
        viz.updatePlacements(timor.visualization.VISUAL)
        timor.utilities.visualization.place_arrow(viz=viz, name='1', placement=rob_tcp)
        time.sleep(0.1)
        i += 1
