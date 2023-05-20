import numpy as np
import matplotlib.pyplot as plt
import itertools

data_store_base_path = "./Data/dev_data/"
file_name = "Grid_Workspace_Default-6-axis_2023-05-20_15:17:25_samples:_3375.npy"  # data filename
fn = data_store_base_path + file_name

# fn = "./Data/dev_data/Data_2023-05-16_14:31:36_r:10_s:500/Workspace_rob_n:0_j:3_2023-05-16_14:31:36_samples:_500.npy"

d = 15  # resolution
min_val = -2  # minimum value of grid coordinate
max_val = 2  # maximum value of grid coordinate

value_mapping = np.linspace(min_val, max_val, d)

data = np.load(fn)
# print(data)
# print(data.nonzero())

x, y, z = data.nonzero()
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
print(zipped_grid_scaled_color)
grid_data_mp = np.array(zipped_grid_scaled_color)

print(grid_data_mp)

position_data = grid_data_mp
# print(position_data)

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
img = ax.scatter(position_data[:, 0], position_data[:, 1], position_data[:, 2], c=position_data[:, 3], cmap=plt.cool())
fig.colorbar(img)
plt.show()
