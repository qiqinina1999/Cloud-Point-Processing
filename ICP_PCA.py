"""
Project: Iterative Closest Point (ICP) + Principal Component Analysis (PCA)
Dataset: Real3D-AD (Airplane)
Description:
This project applied Iterative Closest Point (ICP) for point cloud registration and alignment, followed by Principal Component Analysis (PCA) to extract principal directions and analyze geometric differences between point clouds.

"""


!pip install open3d

## Datasets

import open3d as o3d
import numpy as np
from plotly.subplots import make_subplots
import plotly.graph_objects as go

file_template_path = "airplane_ply/60_template.ply"
file_good_path = "airplane_ply/67_good.ply"
file_bulge_path = "airplane_ply/363_bulge.ply"

pcd_template = o3d.io.read_point_cloud(file_template_path)
points_template = np.asarray(pcd_template.points)
pcd_good = o3d.io.read_point_cloud(file_good_path)
points_good = np.asarray(pcd_good.points)
pcd_bulge = o3d.io.read_point_cloud(file_bulge_path)
points_bulge = np.asarray(pcd_bulge.points)

center_template = points_template.mean(axis=0)
center_good = points_good.mean(axis=0)
center_bulge = points_bulge.mean(axis=0)

print("Template Center:", center_template)
print("Good Center:", center_good)
print("Bulge Center:", center_bulge)

## Point Cloud Centering and Comparison

points_template_centered = points_template - center_template
points_good_centered = points_good - center_good
points_bulge_centered = points_bulge - center_bulge

z_min = min(
    points_template_centered[:, 2].min(),
    points_good_centered[:, 2].min(),
    points_bulge_centered[:, 2].min(),
)

z_max = max(
    points_template_centered[:, 2].max(),
    points_good_centered[:, 2].max(),
    points_bulge_centered[:, 2].max(),
)

fig = make_subplots(
    rows=1,
    cols=3,
    specs=[[{"type": "scene"}, {"type": "scene"}, {"type": "scene"}]],
    subplot_titles=("Good","Template","Bulge")
    )

fig.add_trace(
    go.Scatter3d(
        x=points_good_centered[:, 0],
        y=points_good_centered[:, 1],
        z=points_good_centered[:, 2],
        mode="markers",
        marker=dict(size=1,
            color=points_good_centered[:, 2],
            colorscale="Viridis",
            cmin=z_min,cmax=z_max
            )
    ),
    row=1, col=1
)

fig.add_trace(
    go.Scatter3d(
        x=points_template_centered[:, 0],
        y=points_template_centered[:, 1],
        z=points_template_centered[:, 2],
        mode="markers",
        marker=dict(size=1,
            color=points_template_centered[:, 2],
            colorscale="Viridis",
            cmin=z_min,cmax=z_max
            )
    ),
    row=1, col=2
)

fig.add_trace(
    go.Scatter3d(
        x=points_bulge_centered[:, 0],
        y=points_bulge_centered[:, 1],
        z=points_bulge_centered[:, 2],
        mode="markers",
        marker=dict(
            size=1,
            color=points_bulge_centered[:, 2],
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

## Point Cloud Rotation

angle_y = np.deg2rad(150)

##R_x = np.array([
##    [1, 0,              0],
##    [0, np.cos(angle), -np.sin(angle)],
##    [0, np.sin(angle),  np.cos(angle)]
##])

R_y = np.array([
    [np.cos(angle_y),  0, np.sin(angle_y)],
    [0,              1, 0],
    [-np.sin(angle_y), 0, np.cos(angle_y)]
])

##R_z = np.array([
##    [np.cos(angle), -np.sin(angle), 0],
##    [np.sin(angle),  np.cos(angle), 0],
##    [0,              0,             1]
##])

angle_z = np.deg2rad(170)
R_z = np.array([
    [np.cos(angle_z), -np.sin(angle_z), 0],
    [np.sin(angle_z),  np.cos(angle_z), 0],
    [0,              0,             1]
])

angle_yy = np.deg2rad(-30)
R_yy = np.array([
    [np.cos(angle_yy),  0, np.sin(angle_yy)],
    [0,              1, 0],
    [-np.sin(angle_yy), 0, np.cos(angle_yy)]
])

points_template_rotated_y = points_template_centered @ R_y.T
points_template_rotated_z = points_template_rotated_y @ R_z.T
points_template_rotated = points_template_rotated_z @ R_yy.T

fig1 = make_subplots(
    rows=1,
    cols=2,
    specs=[[{"type": "scene"}, {"type": "scene"}]],
    subplot_titles=("Orginial","Rotated")
    )

fig1.add_trace(
    go.Scatter3d(
        x=points_template_centered[:, 0],
        y=points_template_centered[:, 1],
        z=points_template_centered[:, 2],
        mode="markers",
        marker=dict(size=1,
            color=points_template_centered[:, 2],
            colorscale="Viridis",
            )
    ),
    row=1, col=1
)

fig1.add_trace(
    go.Scatter3d(
        x=points_template_rotated[:, 0],
        y=points_template_rotated[:, 1],
        z=points_template_rotated[:, 2],
        mode="markers",
        marker=dict(size=1,
            color=points_template_rotated[:, 2],
            colorscale="Viridis",
            )
    ),
    row=1, col=2
)

fig1.update_layout(
    title="Point Cloud Rotation Comparison",
    width=1500,
    height=600
)

fig1.show()

## PCA (Principal Component Analysis）

def get_pca_axes(points):
    points_centered = points - points.mean(axis=0)

    covariance = np.cov(points_centered.T)

    eigenvalues, eigenvectors = np.linalg.eigh(covariance)

    order = np.argsort(eigenvalues)[::-1]

    return eigenvalues[order], eigenvectors[:, order]


eig_template_rotated, axis_template_rotated = get_pca_axes(points_template_rotated)
eig_good, axis_good = get_pca_axes(points_good)
eig_bulge, axis_bulge = get_pca_axes(points_bulge)

print("Template PCA axes:")
print(axis_template_rotated)

print("Good PCA axes:")
print(axis_good)

print("Bulge PCA axes:")
print(axis_bulge)

axis_good[:, 0] *= -1
axis_good[:, 2] *= -1
R_pca_good = axis_template_rotated @ axis_good.T

axis_bulge[:, 0] *= -1
axis_bulge[:, 2] *= -1
R_pca_bulge = axis_template_rotated @ axis_bulge.T
print("Corrected Rotation Good Matrix:")
print(R_pca_good)
print("Good Determinant:", np.linalg.det(R_pca_good))
print("Corrected Rotation Bulge Matrix:")
print(R_pca_bulge)
print("Bulge Determinant:", np.linalg.det(R_pca_bulge))

## ICP (Iterative Closest Point)

center_template_rotated = points_template_rotated.mean(axis=0)
pcd_template_rotated = o3d.geometry.PointCloud()
pcd_template_rotated.points = o3d.utility.Vector3dVector(points_template_rotated)

init_good_pca = np.eye(4)
init_good_pca[:3, :3] = R_pca_good
init_good_pca[:3, 3] = center_template_rotated - R_pca_good @ center_good

init_bulge_pca = np.eye(4)
init_bulge_pca[:3, :3] = R_pca_bulge
init_bulge_pca[:3, 3] = center_template_rotated - R_pca_bulge @ center_bulge

result_good_pca = o3d.pipelines.registration.registration_icp(
    pcd_good,
    pcd_template_rotated,
    5.0,
    init_good_pca,
    o3d.pipelines.registration.TransformationEstimationPointToPoint(),
    o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=100)
)

result_bulge_pca = o3d.pipelines.registration.registration_icp(
    pcd_bulge,
    pcd_template_rotated,
    5.0,
    init_bulge_pca,
    o3d.pipelines.registration.TransformationEstimationPointToPoint(),
    o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=100)
)

print("Good Fitness:", result_good_pca.fitness)
print("Good RMSE:", result_good_pca.inlier_rmse)
print("Bulge Fitness:", result_bulge_pca.fitness)
print("Bulge RMSE:", result_bulge_pca.inlier_rmse)

import copy

pcd_pca_good_aligned = copy.deepcopy(pcd_good)
pcd_pca_good_aligned.transform(result_good_pca.transformation)
pcd_pca_bulge_aligned = copy.deepcopy(pcd_bulge)
pcd_pca_bulge_aligned.transform(result_bulge_pca.transformation)

points_pca_good_aligned = np.asarray(pcd_pca_good_aligned.points)
points_pca_bulge_aligned = np.asarray(pcd_pca_good_aligned.points)

z_min = min(
    points_template_rotated[:, 2].min(),
    points_pca_good_aligned[:, 2].min(),
    points_pca_bulge_aligned[:, 2].min(),
)

z_max = max(
    points_template_rotated[:, 2].max(),
    points_pca_good_aligned[:, 2].max(),
    points_pca_bulge_aligned[:, 2].max()
)

## ICP+PCA Result

fig2 = make_subplots(
    rows=1,
    cols=3,
    specs=[[{"type": "scene"}, {"type": "scene"},{"type": "scene"}]],
    subplot_titles=("Good","Template","Bulge")
    )

fig2.add_trace(go.Scatter3d(
    x=points_pca_good_aligned[:, 0],
    y=points_pca_good_aligned[:, 1],
    z=points_pca_good_aligned[:, 2],
    mode="markers",
    marker=dict(size=1,
          color=points_pca_good_aligned[:, 2],
          colorscale="Viridis",
          cmin=z_min,cmax=z_max
          )
    ),
    row=1, col=1
              )

fig2.add_trace(go.Scatter3d(
    x=points_template_rotated[:, 0],
    y=points_template_rotated[:, 1],
    z=points_template_rotated[:, 2],
    mode="markers",
    marker=dict(size=1,
          color=points_template_rotated[:, 2],
          colorscale="Viridis",
          cmin=z_min,cmax=z_max
          )
    ),
    row=1, col=2
              )

fig2.add_trace(go.Scatter3d(
    x=points_pca_bulge_aligned[:, 0],
    y=points_pca_bulge_aligned[:, 1],
    z=points_pca_bulge_aligned[:, 2],
    mode="markers",
    marker=dict(size=1,
          color=points_pca_bulge_aligned[:, 2],
          colorscale="Viridis",
          cmin=z_min,cmax=z_max
          )
    ),
    row=1, col=3
              )
