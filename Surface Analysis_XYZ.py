"""
Project: Surface Analysis using XYZ datasets
Dataset: Surface Topography Challenge: smooth 1st CrN sample
Description:
This project analyzed surface topography using point cloud coordinates, including maximum elevation identification and height deviation profiles to examine local surface variations.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

## Datasets

file_path =  "ce-66ke3/0-crn-sb1xyz.XYZ"
df = pd.read_csv(
    file_path,
    sep=r"\s+",
    header=None
)
df.columns = ["X", "Y", "Z"]
print(df.head())
print(df.shape)
print(df.info())
print(df.describe())
print("Unique X:", df["X"].nunique())
print("Unique Y:", df["Y"].nunique())

surface = df.pivot(
    index="Y",
    columns="X",
    values="Z"
)
x_values = surface.columns.to_numpy()
y_values = surface.index.to_numpy()
X, Y = np.meshgrid(x_values, y_values)
Z = surface.to_numpy()
print(Z.shape)

## XYZ Original Result

fig = go.Figure(data=[
    go.Surface(
        x = X * 1e6,
        y = Y * 1e6,
        z = Z * 1e6)
])

fig.update_layout(
    title="Surface Topography (μm)"
)

fig.show()

#Least Squares Plane Fitting

x_flat = X.flatten()
y_flat = Y.flatten()
z_flat = Z.flatten()

A = np.column_stack((
    x_flat,
    y_flat,
    np.ones(len(x_flat))
))

coefficients, residuals, rank, s = np.linalg.lstsq(
    A,
    z_flat,
    rcond=None
)

a, b, c = coefficients
Z_reference = a * X + b * Y + c
Z_deviation = Z - Z_reference
Sa = np.mean(np.abs(Z_deviation))
Sq = np.sqrt(np.mean(Z_deviation ** 2))
PV = Z_deviation.max() - Z_deviation.min()
print("Sa (μm):", Sa * 1e6)
print("Sq (μm):", Sq * 1e6)
print("PV (μm):", PV * 1e6)

fig = go.Figure(data=[
    go.Surface(
        x=surface.columns * 1e6,
        y=surface.index * 1e6,
        z=Z_deviation * 1e6,
        colorscale="RdBu"
    )
])

fig.update_layout(
    title="Height Deviation Map",
    scene=dict(
        xaxis_title="X (μm)",
        yaxis_title="Y (μm)",
        zaxis_title="Height Deviation (μm)"
    )
)

max_idx = np.unravel_index(
    np.argmax(Z_deviation),
    Z_deviation.shape
)
row, col = max_idx
print("Maximum:")
print("X:", surface.columns[max_idx[1]] * 1e6)
print("Y:", surface.index[max_idx[0]] * 1e6)
print("Deviation:", Z_deviation[max_idx] * 1e6)

## 11*11 Local Height Deviation around Maximum Point

fig = go.Figure(data=[
    go.Heatmap(
        z=Z_deviation[row-5:row+6,col-5:col+6] * 1e6,
        colorscale="RdBu",
        zmid=0,
        colorbar=dict(title="Deviation (μm)")
    )
])

fig.update_layout(
    title="Local Height Deviation around Maximum Point",
)

fig.show()

## Height Deviation Profile around Maximum Point (X Direction)

fig = go.Figure(data=[
    go.Scatter(
        x = X[row, :] * 1e6,
        y = Z_deviation[row, :] * 1e6,
        mode="lines"
    )
])

fig.update_layout(
    title="Height Deviation Profile around Maximum Point (X Direction)",
    xaxis_title="X (μm)",
    yaxis_title="Height Deviation (μm)"
)

fig.show()

## Height Deviation Profile around Maximum Point (Y Direction)

fig = go.Figure(data=[
    go.Scatter(
        x = Y[:, col] * 1e6,
        y = Z_deviation[:, col] * 1e6,
        mode="lines"
    )
])

fig.update_layout(
    title="Height Deviation Profile around Maximum Point(Y Direction)",
    xaxis_title="Y (μm)",
    yaxis_title="Height Deviation (μm)"
)

fig.show()
