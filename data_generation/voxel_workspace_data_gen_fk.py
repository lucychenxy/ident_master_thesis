
from datetime import datetime as dt
from timor.utilities import prebuilt_robots
import numpy as np
import matplotlib.pyplot as plt
from timeit import default_timer as timer


def round_to_scale(p, min_val, max_val, res):
    x_p, y_p, z_p = p[0], p[1], p[2]
    step = (max_val - min_val) / (res-1)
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
    return [x_p, y_p, z_p]


"""
    generate grid based data of robot configurations
"""

robot = prebuilt_robots.get_six_axis_modrob()
robot._name = "Default-6-axis"

# Settings:
epsilon = 0.1  # allowed difference from actual grid
rounding_dec = 2
min_val = -2  # minimum value of grid coordinate
max_val = 2  # maximum value of grid coordinate
d = 32  # resolution
r_factor = 10  # d * d * d * r random samples will be generated
ignore_self_collisions = True
with_manip_index = True
visualisation = True  # show workspace visualisation
saving = False  # save to file

data_store_base_path = "./Data/dev_data/"
number_of_samples = d * d * d
file_name = f"Grid_Workspace_{robot._name}_{dt.now().strftime('%Y-%m-%d_%H:%M:%S')}_samples:_{number_of_samples}.npy"
assembly_file_name = f"Assembly_{robot._name}_{dt.now().strftime('%Y-%m-%d_%H:%M:%S')}_samples:_{number_of_samples}.npy"
fn = data_store_base_path + file_name

start_fk = timer()

# Data generation:
data = []
x = np.linspace(min_val, max_val, d)
y = np.linspace(min_val, max_val, d)
z = np.linspace(min_val, max_val, d)

# zipped_grid = list(itertools.product(x, y, z))
# grid_data = np.array(zipped_grid).reshape((d, d, -1))

data_grid = np.zeros((d, d, d))

random_data = []

numb_samples = d * d * d * r_factor
space_between = (abs(min_val) + abs(max_val))/(d-1)

for i in range(0, numb_samples):
    random_c = robot.random_configuration()
    robot.update_configuration(random_c)
    if not ignore_self_collisions:
        print("self coll")
        pass
    else:
        robFk = robot.fk()
        robManip = robot.manipulability_index() if with_manip_index else 1
        index = get_index_by_coord(robFk.projection.roto_translation_vector[-3:], min_val, max_val, d)
        scaledCoordinates = round_to_scale(robFk.projection.roto_translation_vector[-3:], min_val, max_val, d)
        random_data.append((scaledCoordinates, robManip))

        if data_grid[index[0]][index[1]][index[2]] == 0.0:
            data_grid[index[0]][index[1]][index[2]] = robManip

end_fk = timer()


print(f"Execution time: {end_fk - start_fk}s")
print(f"Grid: {d}x{d}x{d} = {d*d*d} voxels")
print(f"Sampling: {numb_samples} random configurations")
print(f"resulting in non_zero points: {len(data_grid.nonzero()[0])}")
print(f"discrete values:\n{x}")


# saving
if saving:
    np.save(fn, data_grid)


# display:
if visualisation:
    value_mapping = np.linspace(min_val, max_val, d)
    data = data_grid
    x, y, z = data.nonzero()

    zipped_grid = list(zip(x, y, z))
    zipped_grid_scaled = list(zip(
        map(lambda x_i: value_mapping[x_i], x),
        map(lambda y_i: value_mapping[y_i], y),
        map(lambda z_i: value_mapping[z_i], z))
    )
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
    img = ax.scatter(
        position_data[:, 0],
        position_data[:, 1],
        position_data[:, 2],
        c=position_data[:, 3],
        cmap=plt.cool()
    )
    fig.colorbar(img)
    plt.show()


# Todo 2: test empty cells with ik
