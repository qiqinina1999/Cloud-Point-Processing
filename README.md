# Cloud-Point-Processing

This project focuses on 3D point cloud processing, geometric and surface analysis, and anomaly detection using different point cloud file formats (PLY, PCD, and XYZ). It explores point cloud preprocessing, geometric feature extraction, surface deviation analysis, and deep learning-based approaches for identifying anomalies.

# Project
## 1.Point Cloud Visualization

 •  PLY Point Cloud Datasets Loading and Processing
 
 •  3D Scatter Plot Visualization
 
 •  Geometric Comparison of Good, Bulge, and Template Point Clouds

  <img src="Figure/Point Cloud Visualization.png">

## 2.Voxel Downsampling

 • Voxel-based Point Cloud Downsampling (Voxel Sizes: 0.1, 0.5, 1.0)

  <img src="Figure/Voxel Downsampling.png">

## 3.Normal Angle Difference

 • Voxel Downsampling (Voxel Size = 1)
 
 • Surface Normal Estimation using KNN (K=10, 30, 50)
 
 • 3D Normal Vector Visualization

  <img src="Figure/Normal Angle Difference.png">
 
 ## 4. Statistical Outlier Removal (SOR)
 
 • Statistical Outlier Removal (SOR)
 
 • Neighboring Point Distance Calculation
 
 • Noise and Outlier Detection and Filtering
 
  <img src="Figure/SOR.png">
  
 ## 5. ICP + PCA
 
 • Principal Component Analysis (PCA)
 
 • Iterative Closest Point (ICP) Registration
 
 • Point Cloud Alignment and Geometric Comparison
 
  <img src="Figure/ICP PCA.png">

  ## 6. Surface Analysis
 
 • XYZ Point Cloud Datasets Loading and Processing
 
 • Least Squares Plane Fitting

 • Surface Roughness and Deviation Analysis
 
 • Local Height Deviation Profile Analysis

  <img src="Figure/Surface Analysis_1.png">

  <img src="Figure/Surface Analysis_2.png">

  <img src="Figure/Surface Analysis_3.png">

  ## 7. Anomaly Detection
 
 • PCD Point Cloud Datasets Loading and Processing
 
 • Custom PointNet-like AutoEncoder using MLP and Max Pooling
 
 • Chamfer Distance for point cloud reconstruction

 • Memory Bank and Nearest Neighbor Feature Matching
 
 • Point-level Anomaly Scoring and 3D Heatmap Visualization

<table align="center">
  <tr>
    <td align="center">
      <img src="Figure/Anomaly Detection_1.png">
    </td>
  </tr>
</table>
 
# Topic

Point Cloud Processing

3D Geometric Analysis

Point Cloud Filtering and Downsampling

Surface Normal Estimation

Point Cloud Registration and Alignment

Surface Deviation and Roughness Analysis

Point Cloud Anomaly Detection

# Tools
**Python**

• NumPy

• Open3D

• Pandas

• Plotly

• PyTorch
