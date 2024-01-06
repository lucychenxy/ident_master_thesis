import time
import pickle
import timor
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from typing import Union
from timor.Module import ModuleAssembly


def plotPointsSlice2D(ax:Axes, points, normal, pivot=0, tolerance=0.1, 
                      set_lim=True, x_lim=(-3,3), y_lim=(-3,3)):
    if normal == 'x':
        slice_points = points[np.abs(points[:,0]-pivot)<tolerance]
        ax.scatter(slice_points[:, 1], slice_points[:, 2], 
                    c='blue', marker='o', s=50) 
        ax.set_xlabel('Y-axis')
        ax.set_ylabel('Z-axis')
    
    if normal == 'y':
        slice_points = points[np.abs(points[:,1]-pivot)<tolerance]
        ax.scatter(slice_points[:, 0], slice_points[:, 2], 
                    c='blue', marker='o', s=50) 
        ax.set_xlabel('X-axis')
        ax.set_ylabel('Z-axis')

    if normal == 'z':
        slice_points = points[np.abs(points[:,2]-pivot)<tolerance]
        ax.scatter(slice_points[:, 0], slice_points[:, 1], 
                    c='blue', marker='o', s=50) 
        ax.set_xlabel('X-axis')
        ax.set_ylabel('Y-axis')
    
    if set_lim:
        ax.set_xlim(x_lim[0], x_lim[1])
        ax.set_ylim(y_lim[0], y_lim[1])
    ax.grid(True)


def drawSubPlots(point_cloud_ref, point_cloud_diff_geom, point_cloud_diff_topo, 
                 tolerance=0.1, pivot: Union[list, tuple]=(0,0,0)):       
    fig, axes = plt.subplots(3, 3, figsize=(8, 8))
    # ref point cloud
    plotPointsSlice2D(ax=axes[0][0], points=point_cloud_ref, 
                      normal='x', tolerance=tolerance, pivot=pivot[0])
    axes[0][0].set_title(f'Slice X={pivot[0]}', fontsize=10)
    plotPointsSlice2D(ax=axes[0][1], points=point_cloud_ref, 
                      normal='y', tolerance=tolerance, pivot=pivot[1])
    axes[0][1].set_title(f'Slice Y={pivot[1]}', fontsize=10)
    plotPointsSlice2D(ax=axes[0][2], points=point_cloud_ref, 
                      normal='z', tolerance=tolerance, pivot=pivot[2])
    axes[0][2].set_title(f'Slice Z={pivot[2]}', fontsize=10)
    # diff geom
    plotPointsSlice2D(ax=axes[1][0], points=point_cloud_diff_geom, 
                      normal='x', tolerance=tolerance, pivot=pivot[0])
    plotPointsSlice2D(ax=axes[1][1], points=point_cloud_diff_geom, 
                      normal='y', tolerance=tolerance, pivot=pivot[1])
    plotPointsSlice2D(ax=axes[1][2], points=point_cloud_diff_geom, 
                      normal='z', tolerance=tolerance, pivot=pivot[2])
    # diff topo
    plotPointsSlice2D(ax=axes[2][0], points=point_cloud_diff_topo, 
                      normal='x', tolerance=tolerance, pivot=pivot[0])
    plotPointsSlice2D(ax=axes[2][1], points=point_cloud_diff_topo, 
                      normal='y', tolerance=tolerance, pivot=pivot[1])
    plotPointsSlice2D(ax=axes[2][2], points=point_cloud_diff_topo, 
                      normal='z', tolerance=tolerance, pivot=pivot[2])
    
    return fig, axes


"""
Following functions are originally from data_generation/display_sample_data_voxel_ws.py
"""
def displayPoints(points, xlim=(-3,3), ylim=(-3,3), zlim=(-3,3)):
    fig = plt.figure() # Adjust the figure size if needed

    ax = fig.add_subplot(111, projection='3d')  # Creating a 3D subplot

    # Scatter plot for 3D points
    ax.scatter(points[:, 0], points[:, 1], points[:, 2], c='blue', marker='o')

    # Setting labels for each axis
    ax.set_xlabel('X-axis')
    ax.set_ylabel('Y-axis')
    ax.set_zlabel('Z-axis')
    ax.set_xlim(xlim[0], xlim[1])
    ax.set_ylim(ylim[0], ylim[1])
    ax.set_zlim(zlim[0], zlim[1])


    # Display the plot
    plt.title('3D Scatter Plot of Points')
    plt.grid(True)
    plt.show()


def displayPointsSlice2D(points, normal, pivot, tolerance=0.1):
    plt.figure(figsize=(8,6))
    if normal == 'x':
        slice_points = points[np.abs(points[:,0]-pivot)<tolerance]
        plt.scatter(slice_points[:, 1], slice_points[:, 2],
                    c='blue', marker='o', s=50)
        plt.title(f'2D Slice at {normal} = {pivot}')
        plt.xlabel('Y-axis')
        plt.ylabel('Z-axis')

    if normal == 'y':
        slice_points = points[np.abs(points[:,1]-pivot)<tolerance]
        plt.scatter(slice_points[:, 0], slice_points[:, 2],
                    c='blue', marker='o', s=50)
        plt.title(f'2D Slice at {normal} = {pivot}')
        plt.xlabel('X-axis')
        plt.ylabel('Z-axis')

    if normal == 'z':
        slice_points = points[np.abs(points[:,2]-pivot)<tolerance]
        plt.scatter(slice_points[:, 0], slice_points[:, 1],
                    c='blue', marker='o', s=50)
        plt.title(f'2D Slice at {normal} = {pivot}')
        plt.xlabel('X-axis')
        plt.ylabel('Y-axis')

    plt.grid(True)
    plt.show()


def displayVoxelData(data, d, min_val, max_val, title, z_slice=-1):
    if z_slice > -1:
        new_data = data[:, :, z_slice].reshape(d, d, -1)
        data = new_data
    value_mapping = np.linspace(min_val, max_val, d)
    x, y, z = data.nonzero()
    if len(x) > 0:
        zipped_grid = list(zip(x, y, z))
        # zipped_grid_scaled = list(zip(
        #     map(lambda i: value_mapping[i], x),
        #     map(lambda i: value_mapping[i], y),
        #     map(lambda i: value_mapping[i], z))
        # )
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
        img = ax.scatter(position_data[:, 0], position_data[:, 1], position_data[:, 2], c=position_data[:, 3],
                         cmap=plt.cool())
        # img = ax.scatter(position_data[:, 1], position_data[:, 2], c=position_data[:, 3], cmap=plt.cool())
        fig.colorbar(img)
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")
        ax.set_xlim(-3, 3)
        ax.set_ylim(-3, 3)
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


