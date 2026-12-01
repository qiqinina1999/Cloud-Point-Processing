# Cloud-Point-Processing

This project focuses on 3D point cloud processing, geometric and surface analysis, and anomaly detection using different point cloud file formats (PLY, PCD, and XYZ). It explores point cloud preprocessing, geometric feature extraction, surface deviation analysis, and deep learning-based approaches for identifying anomalies.

# Project
## 1.Point Cloud Visualization

 •  PLY Point Cloud Datasets Loading and Processing
 
 •  3D Scatter Plot Visualization
 
 •  Geometric Comparison of Good, Bulge, and Template Point Clouds

<p align="center">
  <img src="Figure/Point Cloud Visualization.jpg">
</p>

## 2.Voxel Downsampling

 • Voxel-based Point Cloud Downsampling (Voxel Sizes: 0.1, 0.5, 1.0)

 <p align="center">
  <img src="Figure/Voxel Downsampling.jpg">
</p>

## 3.Normal Angle Difference

 • Voxel Downsampling (Voxel Size = 1)
 
 • Surface Normal Estimation using KNN (K=10, 30, 50)
 
 • 3D Normal Vector Visualization

  <p align="center">
  <img src="Figure/Normal Angle Difference.jpg">
</p>
 
 ## 4. Statistical Outlier Removal (SOR)
 
 • Statistical Outlier Removal (SOR)
 
 • Neighboring Point Distance Calculation
 
 • Noise and Outlier Detection and Filtering
 
   <p align="center">
  <img src="Figure/SOR.PNG">
</p>

 ## 5. ICP + PCA
 
 • Principal Component Analysis (PCA)
 
 • Iterative Closest Point (ICP) Registration
 
 • Point Cloud Alignment and Geometric Comparison

    <p align="center">
  <img src="Figure/ICP PCA.PNG">
</p>

  ## 6. Surface Analysis
 
 • XYZ Point Cloud Datasets Loading and Processing
 
 • Least Squares Plane Fitting

 • Surface Roughness and Deviation Analysis
 
 • Local Height Deviation Profile Analysis

    <p align="center">
  <img src="Figure/Surface Analysis_1.PNG">
</p>

    <p align="center">
  <img src="Figure/Surface Analysis_2.jpg">
</p>

    <p align="center">
  <img src="Figure/Surface Analysis_3.PNG">
</p>

  ## 7. Anomaly Detection
 
 • PCD Point Cloud Datasets Loading and Processing
 
 • Custom PointNet-like AutoEncoder using MLP and Max Pooling
 
 • Chamfer Distance for point cloud reconstruction

 • Memory Bank and Nearest Neighbor Feature Matching
 
 • Point-level Anomaly Scoring and 3D Heatmap Visualization

     <p align="center">
  <img src="Figure/Anomaly Detection.PNG">
</p>
 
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
