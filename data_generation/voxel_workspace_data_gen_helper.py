import numpy as np
from timor.utilities import prebuilt_robots
from timor.utilities.tolerated_pose import ToleratedPose, Transformation
from multiprocessing import Pool


def manipulability_at_row(co):
    robot = prebuilt_robots.get_six_axis_modrob()
    t = Transformation.from_translation(co)
    p = ToleratedPose(t)
    ik_q, ok = robot.ik_jacobian(p, ignore_self_collision=True)
    if ok:
        mpi = robot.manipulability_index()
        return mpi
    return 0.0


def multiprocessing_manip(arr):
    res = np.apply_along_axis(manipulability_at_row, 1, arr)
    return res


def multiprocess_manip_matrix(arr, n):
    split = np.array_split(arr, n)
    p = Pool(processes=n)
    res = p.map(multiprocessing_manip, split)
    print("res")
    for i in res:
        print(i.shape)
    return res
