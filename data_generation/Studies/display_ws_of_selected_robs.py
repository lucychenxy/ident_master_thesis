import json
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from pathlib import Path


def groupDisplay(point_cloud_ref, point_cloud_diff_geom, 
                 point_cloud_diff_topo, tolerance=0.1):
    fig, axes = plt.subplots(3, 3, figsize=(8, 8))
    # ref point cloud
    plotPointsSlice2D(ax=axes[0][0], points=point_cloud_ref, 
                      normal='x', tolerance=tolerance)
    plotPointsSlice2D(ax=axes[0][1], points=point_cloud_ref, 
                      normal='y', tolerance=tolerance)
    plotPointsSlice2D(ax=axes[0][2], points=point_cloud_ref, 
                      normal='z', tolerance=tolerance)
    # diff geom
    plotPointsSlice2D(ax=axes[1][0], points=point_cloud_diff_geom, 
                      normal='x', tolerance=tolerance)
    plotPointsSlice2D(ax=axes[1][1], points=point_cloud_diff_geom, 
                      normal='y', tolerance=tolerance)
    plotPointsSlice2D(ax=axes[1][2], points=point_cloud_diff_geom, 
                      normal='z', tolerance=tolerance)
    # diff topo
    plotPointsSlice2D(ax=axes[2][0], points=point_cloud_diff_topo, 
                      normal='x', tolerance=tolerance)
    plotPointsSlice2D(ax=axes[2][1], points=point_cloud_diff_topo, 
                      normal='y', tolerance=tolerance)
    plotPointsSlice2D(ax=axes[2][2], points=point_cloud_diff_topo, 
                      normal='z', tolerance=tolerance)
    
    plt.tight_layout()
    plt.show()


def plotPointsSlice2D(ax:Axes, points, normal, pivot=0, tolerance=0.1):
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
    
    ax.set_xlim(-5, 5)
    ax.set_ylim(-5, 5)
    ax.grid(True)


SELECTED_ROBS = Path(__file__).resolve().parent / 'selected_robs'
MAIN_FOLDER = Path(__file__).resolve().parent.parent.parent

with open(SELECTED_ROBS / 'dof_4' /  'selected_robs_4_dof_train_set.json') as file:
    robs_4_dof = json.load(file)

with open(SELECTED_ROBS / 'dof_6' / 'selected_robs_6_dof_train_set.json') as file:
    robs_6_dof = json.load(file)

DATA_FOLDER = MAIN_FOLDER / 'dataset' / 'only_o_j_3_6_DOF' / 'train'
with open(DATA_FOLDER.parent / 'map_uuid_to_rob.json') as file:
    rob_uuid_map = json.load(file)

ws_4_dof_df = pd.read_parquet(DATA_FOLDER / f'rob_df_{robs_4_dof[3]}.parquet')
ws_4_dof_df_diff_geom = pd.read_parquet(DATA_FOLDER / f'rob_df_{robs_4_dof[4]}.parquet')
ws_4_dof_df_diff_topo = pd.read_parquet(DATA_FOLDER / f'rob_df_{robs_4_dof[5]}.parquet')
print(rob_uuid_map[robs_4_dof[3]])
print(rob_uuid_map[robs_4_dof[4]])
print(rob_uuid_map[robs_4_dof[5]])

point_cloud = np.stack(ws_4_dof_df['cartesian_pos'].dropna())
mins = point_cloud.min(axis=0)
maxs = point_cloud.max(axis=0)

point_cloud_diff_geom = np.stack(ws_4_dof_df_diff_geom['cartesian_pos'].dropna())
mins_diff = point_cloud_diff_geom.min(axis=0)
maxs_diff = point_cloud_diff_geom.max(axis=0)

point_cloud_diff_topo = np.stack(ws_4_dof_df_diff_topo['cartesian_pos'].dropna())

mins_diff_topo = point_cloud_diff_topo.min(axis=0)
maxs_diff_topo = point_cloud_diff_topo.max(axis=0)

groupDisplay(point_cloud, point_cloud_diff_geom, point_cloud_diff_topo)

ws_6_dof_df = pd.read_parquet(DATA_FOLDER / f'rob_df_{robs_6_dof[3]}.parquet')
ws_6_dof_df_diff_geom = pd.read_parquet(DATA_FOLDER / f'rob_df_{robs_6_dof[4]}.parquet')
ws_6_dof_df_diff_topo = pd.read_parquet(DATA_FOLDER / f'rob_df_{robs_6_dof[5]}.parquet')
print(rob_uuid_map[robs_6_dof[3]])
print(rob_uuid_map[robs_6_dof[4]])
print(rob_uuid_map[robs_6_dof[5]])

point_cloud = np.stack(ws_6_dof_df['cartesian_pos'].dropna())
mins = point_cloud.min(axis=0)
maxs = point_cloud.max(axis=0)

point_cloud_diff_geom = np.stack(ws_6_dof_df_diff_geom['cartesian_pos'].dropna())
mins_diff = point_cloud_diff_geom.min(axis=0)
maxs_diff = point_cloud_diff_geom.max(axis=0)

point_cloud_diff_topo = np.stack(ws_6_dof_df_diff_topo['cartesian_pos'].dropna())

mins_diff_topo = point_cloud_diff_topo.min(axis=0)
maxs_diff_topo = point_cloud_diff_topo.max(axis=0)

groupDisplay(point_cloud, point_cloud_diff_geom, point_cloud_diff_topo)