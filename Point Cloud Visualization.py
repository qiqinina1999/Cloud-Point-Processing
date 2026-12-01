"""
Project: Point Cloud Visualization
Dataset: Real3D-AD (Airplane)
Description:
This project processed point cloud coordinates by subtracting the centroid to center each point cloud at the origin and used Plotly 3D scatter plots with consistent color scales and axis ranges to visualize and compare point cloud geometry.
"""

!pip install open3d

import open3d as o3d
import numpy as np
from plotly.subplots import make_subplots
import plotly.graph_objects as go

## Datasets

file_template_path = "airplane_ply/60_template.ply"
file_good_path = "airplane_ply/67_good.ply"
file_bulge_path = "airplane_ply/363_bulge.ply"

pcd_template = o3d.io.read_point_cloud(file_template_path)
points_template = np.asarray(pcd_template.points)
pcd_good = o3d.io.read_point_cloud(file_good_path)
points_good = np.asarray(pcd_good.points)
pcd_bulge = o3d.io.read_point_cloud(file_bulge_path)
points_bulge = np.asarray(pcd_bulge.points)

print("Number of Template Cloud：", len(points_template))
print("Template Cloud X Range：", points_template[:, 0].min(), points_template[:, 0].max())
print("Template Cloud Y Range：", points_template[:, 1].min(), points_template[:, 1].max())
print("Template Cloud Z Range：", points_template[:, 2].min(), points_template[:, 2].max())

print("Number of Good Cloud：", len(points_good))
print("Good Cloud X Range：", points_good[:, 0].min(), points_good[:, 0].max())
print("Good Cloud Y Range：", points_good[:, 1].min(), points_good[:, 1].max())
print("Good Cloud Z Range：", points_good[:, 2].min(), points_good[:, 2].max())

print("Number of Bulge Cloud：", len(points_bulge))
print("Bulge Cloud X Range：", points_bulge[:, 0].min(), points_bulge[:, 0].max())
print("Bulge Cloud Y Range：", points_bulge[:, 1].min(), points_bulge[:, 1].max())
print("Bulge Cloud Z Range：", points_bulge[:, 2].min(), points_bulge[:, 2].max())

## 3D Visualization Results

z_min = min(
    points_good[:, 2].min(),
    points_bulge[:, 2].min(),
    points_template[:, 2].min()
)

z_max = max(
    points_good[:, 2].max(),
    points_bulge[:, 2].max(),
    points_template[:, 2].max()
)

fig = make_subplots(
    rows=1,
    cols=3,
    specs=[[{"type": "scene"}, {"type": "scene"}, {"type": "scene"}]],
    subplot_titles=("Good", "Bulge", "Template")
    )

fig.add_trace(
    go.Scatter3d(
        x=points_good[:, 0],
        y=points_good[:, 1],
        z=points_good[:, 2],
        mode="markers",
        marker=dict(size=1,
            color=points_good[:, 2],
            colorscale="Viridis",
            cmin=z_min,cmax=z_max
            )
    ),
    row=1, col=1
)

fig.add_trace(
    go.Scatter3d(
        x=points_bulge[:, 0],
        y=points_bulge[:, 1],
        z=points_bulge[:, 2],
        mode="markers",
        marker=dict(
            size=1,
            color=points_bulge[:, 2],
            colorscale="Viridis",
            cmin=z_min,cmax=z_max
            )
    ),
    row=1, col=2
)

fig.add_trace(
    go.Scatter3d(
        x=points_template[:, 0],
        y=points_template[:, 1],
        z=points_template[:, 2],
        mode="markers",
        marker=dict(size=1,
            color=points_template[:, 2],
            colorscale="Viridis",
            cmin=z_min,cmax=z_max
            )
    ),
    row=1, col=3
)

fig.update_layout(
    title="Point Cloud Comparison",
    width=1500,
    height=600
)

fig.show()



