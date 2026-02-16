# 🏫 Hybrid Machine Learning Pipeline: School Attendance Analysis

**Author:** Fatwa Nurhidayat  
**Focus:** Unsupervised Learning (Clustering), Supervised Learning (Classification), Dimensionality Reduction.

---

## 📊 Project Overview

This repository demonstrates a complete, **end-to-end hybrid machine learning pipeline** designed to analyze and predict school operational behaviors based on daily attendance records. 

When dealing with massive, unlabeled operational data, traditional supervised learning cannot be applied immediately. This project solves that by splitting the pipeline into two distinct phases:
1. **Unsupervised Phase:** Discovering hidden patterns and creating data labels using density-based clustering.
2. **Supervised Phase:** Training classification models on the newly discovered labels to predict the profiles of future/unseen data automatically.

---

## 🏗️ Technical Architecture & Workflow

### 🔹 Phase 1: Unsupervised Segmentation (`unsupervised.ipynb`)
The first notebook processes the raw, unlabeled dataset (`attendance.csv`).
- **Data Preprocessing:** Label encoding and Standard Scaling to optimize distance calculations.
- **Dimensionality Reduction:** Applied **Principal Component Analysis (PCA)** to reduce the feature space from 5 to 4 dimensions while retaining ~100% of the variance.
- **Density-Based Clustering:** Implemented **DBSCAN**, utilizing a K-Distance plot to mathematically derive the optimal epsilon (`eps=1.7`).
- **Outcome:** Successfully segmented the schools into three distinct operational profiles (Stable Micro, High-Performing Macro, and Dynamic Macro) and filtered out noise/anomalies. The labeled dataset is exported as `attendance_clustering.csv`.

### 🔹 Phase 2: Supervised Classification (`supervised.ipynb`)
The second notebook ingests the labeled data from Phase 1 to build a predictive engine.
- **Data Splitting:** Applied stratified splitting (80/20) to maintain class proportions.
- **Model Training:** Trained two distinct algorithms to map the decision boundaries:
  - **Random Forest Classifier** (Ensemble/Tree-based)
  - **K-Nearest Neighbors / KNN** (Distance-based)
- **Outcome:** Both models achieved near-perfect accuracy, proving the spatial separability of the DBSCAN clusters. **KNN** slightly outperformed Random Forest and was selected as the final deployment model due to its algorithmic alignment with the density-based clusters.

---

## 📂 Repository Structure

```text
hybrid-attendance-pipeline/
├── unsupervised.ipynb                   <-- Phase 1: EDA, PCA, and DBSCAN
├── supervised.ipynb                     <-- Phase 2: Random Forest & KNN
├── attendance.csv                       <-- Raw dataset
├── attendance_clustering.csv   <-- Generated labeled dataset from Phase 1
└── README.md