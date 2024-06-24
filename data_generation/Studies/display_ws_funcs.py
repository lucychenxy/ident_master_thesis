import time
import timor
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import meshcat.geometry as g
from pathlib import Path
from matplotlib.axes import Axes
from timor.Module import ModuleAssembly
from typing import Union
from matplotlib.ticker import FixedLocator, FixedFormatter
from matplotlib import font_manager as fm


def plotPointsSlice2D(ax:Axes, points, normal, pivot=0, tolerance=0.03, size=2, label_size=12,
                    set_lim=True, x_lim=(-3,3), y_lim=(-3,3), color=None, palette=None, 
                    manip_min=None, manip_max=None, set_title=False):
    """
    To use this function for a figure with a single plot, 
    use fig.add_axes([left, bottom, width, height]) to add an axes
    """
    if normal == 'x':
        slice_points = points[np.abs(points[:,0]-pivot)<tolerance]
        if isinstance(color, np.ndarray): # For dexterity map
            cmap_value = color[np.abs(points[:,0]-pivot)<tolerance]
            color = None
        else:
            cmap_value = None

        plot = sns.scatterplot(x=slice_points[:, 1], y=slice_points[:, 2], 
                               c=cmap_value, cmap=palette,
                               vmin=manip_min, vmax=manip_max,
                               s=size, ax=ax, color=color) 
        ax.set_xlabel('Y-axis', fontsize=label_size, fontfamily='serif')
        ax.set_ylabel('Z-axis', fontsize=label_size, fontfamily='serif')
        if set_title:
            ax.set_title(f'X={pivot}', fontfamily='serif', fontsize=label_size+2)
    
    if normal == 'y':
        slice_points = points[np.abs(points[:,1]-pivot)<tolerance]
        if isinstance(color, np.ndarray): # For dexterity map
            cmap_value = color[np.abs(points[:,1]-pivot)<tolerance]
            color = None
        else:
            cmap_value = None
            color = color

        plot = sns.scatterplot(x=slice_points[:, 0], y=slice_points[:, 2], 
                               c=cmap_value, cmap=palette,
                               vmin=manip_min, vmax=manip_max,
                               s=size, ax=ax, color=color)
        ax.set_xlabel('X-axis', fontsize=label_size, fontfamily='serif')
        ax.set_ylabel('Z-axis', fontsize=label_size, fontfamily='serif')
        if set_title:
            ax.set_title(f'Y={pivot}', fontfamily='serif', fontsize=label_size+2)

    if normal == 'z':
        slice_points = points[np.abs(points[:,2]-pivot)<tolerance]
        if isinstance(color, np.ndarray):
            cmap_value = color[np.abs(points[:,2]-pivot)<tolerance]
            color = None
        else:
            cmap_value = None
            color=color
        
        plot = sns.scatterplot(x=slice_points[:, 0], y=slice_points[:, 1], 
                               c=cmap_value, cmap=palette,
                               vmin=manip_min, vmax=manip_max,
                               s=size, ax=ax,  color=color)
        ax.set_xlabel('X-axis', fontsize=label_size, fontfamily='serif')
        ax.set_ylabel('Y-axis', fontsize=label_size, fontfamily='serif')
        if set_title:
            ax.set_title(f'Z={pivot}', fontfamily='serif', fontsize=label_size+2)
    
    if set_lim:
        ax.set_xlim(x_lim[0], x_lim[1])
        ax.set_ylim(y_lim[0], y_lim[1])
    
    # Set customized Tick Labels
    # Use Fixed Formatter to avoid User Warning: 
    # FixedFormatter should only be used together with FixedLocator

    # Get current tick positions
    x_tick_positions = ax.get_xticks()
    y_tick_positions = ax.get_yticks()

    # Set FixedLocator and FixedFormatter with the custom labels
    x_locator = FixedLocator(x_tick_positions)
    x_formatter = FixedFormatter([f'{label:.1f}' for label in x_tick_positions])
    y_locator = FixedLocator(y_tick_positions)
    y_formatter = FixedFormatter([f'{label:.1f}' for label in y_tick_positions])

    ax.xaxis.set_major_locator(x_locator)
    ax.xaxis.set_major_formatter(x_formatter)
    ax.yaxis.set_major_locator(y_locator)
    ax.yaxis.set_major_formatter(y_formatter)

    # Customize the tick labels with the desired font properties
    font_properties = fm.FontProperties(family='serif', size=5)
    for label in ax.get_xticklabels():
        label.set_fontproperties(font_properties)
    for label in ax.get_yticklabels():
        label.set_fontproperties(font_properties)

    ax.grid(True)
    ax.set_facecolor('none')

    return plot


def draw_cross_sections_xyz(axes, point_clouds:np.ndarray, color, label_size, dot_size, 
                            x_lim, y_lim, z_lim, pivots:Union[list,tuple], palette=None,
                            manip_min=None, manip_max=None, set_title=False):
    plot_x = plotPointsSlice2D(ax=axes[0], points=point_clouds, normal='x', size=dot_size,
                               label_size=label_size, pivot=pivots[0], palette=palette,
                               manip_min=manip_min, manip_max=manip_max, set_title=set_title,
                               color=color, x_lim=y_lim, y_lim=z_lim)
    plot_y = plotPointsSlice2D(ax=axes[1], points=point_clouds, normal='y', size=dot_size,
                               label_size=label_size, pivot=pivots[1], palette=palette,
                               manip_min=manip_min, manip_max=manip_max, set_title=set_title,
                               color=color, x_lim=x_lim, y_lim=z_lim)
    plot_z = plotPointsSlice2D(ax=axes[2], points=point_clouds, normal='z', size=dot_size,
                               label_size=label_size, pivot=pivots[2], palette=palette,
                               manip_min=manip_min, manip_max=manip_max, set_title=set_title,
                               color=color, x_lim=x_lim, y_lim=y_lim)
    
    return plot_x, plot_y, plot_z


def values_to_colors(values, min_value, max_value):
    """Converts an array of scalar values to an array of colors."""
    # Normalize the values to range [0, 1]
    normalized_values = (values - min_value) / (max_value - min_value)
    
    # Convert the normalized values to RGB colors
    # Here we use a simple gradient from blue to red
    r = (255 * normalized_values).astype(int)
    g = 180
    b = (255 * (1 - normalized_values)).astype(int)
    
    # Combine the RGB components into a single integer
    colors = (r << 16) + (g << 8) + b
    
    return colors


def displayAssemblyWS(modules_id, modulesDB, color_visualize=True,
                      random_config = True, num_config=1000, spec_configs=None, 
                      sleep_time = 0.2, consider_self_colli=False,
                      compute_capability=False, metric_func:callable=None):
    """
    num_config only valid when random_config = True
    spec_configs should be a iterable variable when given
    """
    assembly = ModuleAssembly.from_serial_modules(modulesDB, modules_id)
    robot = assembly.to_pin_robot()
    viz = robot.visualize()
    #viz.updatePlacements(timor.visualization.VISUAL)
    if color_visualize:
        timor.utilities.visualization.color_visualization(viz, assembly=assembly)
    if random_config:
        configs = []
        tcps = []
        dexs = []
        for i in range(num_config):
            random_c = robot.random_configuration()
            robot.update_configuration(random_c)
            rob_tcp = robot.fk()
            configs.append(random_c)
            tcps.append(rob_tcp)
            if compute_capability:
                dexterity = metric_func(robot)
                dexs.append(dexterity)

    else:
        configs = spec_configs

    dexs = np.stack(dexs)
    color_indices = values_to_colors(dexs, min_value=np.min(dexs), max_value=np.max(dexs))
    for i, config in enumerate(configs):
        robot.update_configuration(config)
        rob_tcp = tcps[i]
        viz.updatePlacements(timor.visualization.VISUAL)
        if compute_capability:
            material = g.MeshBasicMaterial(color=int(color_indices[i]), opacity=1.0)
        else:
            material = None

        if (consider_self_colli & robot.has_self_collision()):
            print('Robot COLLIDES itself!!!')
            # TODO: Change the ball color to red
            timor.utilities.visualization.place_sphere(viz=viz, name=str(i), placement=rob_tcp, radius=0.02)
            print(rob_tcp.projection.roto_translation_vector)

        else:
            timor.utilities.visualization.place_arrow(viz=viz, name=str(i), placement=rob_tcp, scale=0.35, material=material)
            
        time.sleep(sleep_time)

    return viz


def displayAssemblyOnly(modules_id, modulesDB, 
                        random_config = True, spec_config=None, 
                        color_visualize=True, color_map=None):
    assembly = ModuleAssembly.from_serial_modules(modulesDB, modules_id)
    robot = assembly.to_pin_robot()
    viz = robot.visualize()
    if random_config:
        config = robot.random_configuration()
    else:
        config = spec_config
    
    robot.update_configuration(config)
    viz.updatePlacements(timor.visualization.VISUAL)
    if color_visualize:
        timor.utilities.visualization.color_visualization(viz, assembly=assembly)

    return viz
    

"""
Following functions are from data_generation/display_sample_data_voxel_ws.py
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


if __name__ == '__main__':
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent)) # data_generation
    from RobotsGen.parameterized_modules import *
    from data_gen_pddf import compute_cartesian_manip

    db = get_parameterized_db(straight_joint=False)
    i_link = db.by_id['I1']
    l_link = db.by_id['L1']

    i_link.resize((i_link.radius, 0.4))
    l_link.resize((l_link.radius, 0.8, 0.4))

    #module_list = ('B', 'J1', 'I1', 'I1', 'J1', 'L1', 'J1', 'eef')
    #input_config = np.array([-np.pi] + [np.pi] + [np.pi/3])
    #module_list = ('B', 'J1', 'I1', 'L1', 'J1', 'I1', 'L1', 'J1', 'J1','eef')
    #input_config = np.array([-np.pi] + [np.pi] + [np.pi/3] + [np.pi/2])
    #module_list = ('B', 'L1', 'J1', 'I1', 'J1', 'J1', 'L1', 'J1', 'J1', 'eef')
    module_list = ('B', 'J1', 'J1', 'I1', 'J1', 'J1', 'J1', 'eef')
    input_config = np.array([-np.pi] + [np.pi] + [np.pi/3]*2 + [np.pi/2])
    #module_list = ('B', 'J1', 'I1', 'J1', 'J1', 'I1', 'J1', 'L1', 'J1', 'J1', 'eef')
    #module_list = ('B', 'J1', 'I1', 'J1', 'L1', 'J1', 'L1', 'J1', 'J1', 'I1', 'J1', 'eef')
    #input_config = np.array([np.pi/6] + [np.pi] + [np.pi/3] + [np.pi/6]*3 )
    viz = displayAssemblyOnly(modules_id=module_list, modulesDB=db, random_config=False, spec_config=input_config)
    #viz = displayAssemblyWS(modules_id=module_list, modulesDB=db, num_config=10000, sleep_time=0.01, 
    #                        compute_capability=True, metric_func=compute_cartesian_manip)
    timor.utilities.visualization.save_visualizer_screenshot(viz, 'sample_robot_5_dof_wo_ws_test.png', overwrite=True)


