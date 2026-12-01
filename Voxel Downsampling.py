"""
Project: Voxel Downsampling
Dataset: Real3D-AD (Airplane)
Description:
This project applied voxel-based downsampling (voxel size = 0.1, 0.5, 1) by dividing the point cloud into 3D grid cells and replacing points within each voxel with their average position to reduce data density while retaining overall geometry.
"""

!pip install open3d

import open3d as o3d
import numpy as np
from plotly.subplots import make_subplots
import plotly.graph_objects as go

## Datasets

file_path = "airplane_ply/363_bulge.ply"
pcd = o3d.io.read_point_cloud(file_path)

## Down Sampling

pcd_down1 = pcd.voxel_down_sample(
    voxel_size=0.1
)
pcd_down2 = pcd.voxel_down_sample(
    voxel_size=0.5
)
pcd_down3 = pcd.voxel_down_sample(
    voxel_size=1.0
)

print("Original:", len(pcd.points))
print("Downsampled:", len(pcd_down1.points))
print("Downsampled:", len(pcd_down2.points))
print("Downsampled:", len(pcd_down3.points))

points_pcd = np.asarray(pcd.points)
points_pcd_down1 = np.asarray(pcd_down1.points)
points_pcd_down2 = np.asarray(pcd_down2.points)
points_pcd_down3 = np.asarray(pcd_down3.points)

## Comparsion Results

z_min = min(
    points_pcd[:, 2].min(),
    points_pcd_down1[:, 2].min(),
    points_pcd_down2[:, 2].min(),
    points_pcd_down3[:, 2].min()
)

z_max = max(
    points_pcd[:, 2].max(),
    points_pcd_down1[:, 2].max(),
    points_pcd_down2[:, 2].max(),
    points_pcd_down3[:, 2].max()
)

fig = make_subplots(
    rows=1,
    cols=4,
    specs=[[{"type": "scene"}, {"type": "scene"}, {"type": "scene"},{"type": "scene"}]],
    subplot_titles=("Regular","Size=0.1","Size=0.5","Size=1")
    )

fig.add_trace(
    go.Scatter3d(
        x=points_pcd[:, 0],
        y=points_pcd[:, 1],
        z=points_pcd[:, 2],
        mode="markers",
        marker=dict(size=1,
            color=points_pcd[:, 2],
            colorscale="Viridis",
            cmin=z_min,cmax=z_max
            )
    ),
    row=1, col=1
)

fig.add_trace(
    go.Scatter3d(
        x=points_pcd_down1[:, 0],
        y=points_pcd_down1[:, 1],
        z=points_pcd_down1[:, 2],
        mode="markers",
        marker=dict(size=1,
            color=points_pcd_down1[:, 2],
            colorscale="Viridis",
            cmin=z_min,cmax=z_max
            )
    ),
    row=1, col=2
)

fig.add_trace(
    go.Scatter3d(
        x=points_pcd_down2[:, 0],
        y=points_pcd_down2[:, 1],
        z=points_pcd_down2[:, 2],
        mode="markers",
        marker=dict(
            size=1,
            color=points_pcd_down2[:, 2],
            colorscale="Viridis",
            cmin=z_min,cmax=z_max
            )
    ),
    row=1, col=3
)


fig.add_trace(
    go.Scatter3d(
        x=points_pcd_down3[:, 0],
        y=points_pcd_down3[:, 1],
        z=points_pcd_down3[:, 2],
        mode="markers",
        marker=dict(
            size=1,
            color=points_pcd_down3[:, 2],
            colorscale="Viridis",
            cmin=z_min,cmax=z_max
            )
    ),
    row=1, col=4
)



fig.update_layout(
    title="Voxel Downsampling",
    width=1500,
    height=600
)

fig.show()
