# Raman Crystallinity Predictor
A machine learning-based web application to predict crystallinity in amorphous solid dispersions using Raman spectroscopy data.


## Overview

Crystallinity plays a critical role in the stability and performance of pharmaceutical formulations, especially amorphous solid dispersions (ASDs).

Traditional techniques such as:
- Powder X-ray Diffraction (pXRD)
- Differential Scanning Calorimetry (DSC)
- FTIR

have detection limits of ~1–5%, making them ineffective for identifying very low levels of crystallinity.

This project addresses that limitation using:
- **Raman Spectroscopy** for sensitive molecular detection  
- **Chemometric modeling (PLS Regression)** for quantitative prediction  


## Problem Statement

Low levels of crystallinity can arise due to:
- **Incomplete amorphization**
- **Nucleation and crystal growth over time**

These are difficult to detect early but can significantly impact drug stability and bioavailability.


## Solution

This project builds an end-to-end pipeline that:
- Processes Raman spectral data  
- Applies preprocessing and scaling  
- Uses a trained **PLS regression model**  
- Predicts crystallinity for each spectrum and overall mean  



## Workflow

1. Data extraction from Raman spectra (CSV format)  
2. Preprocessing (baseline correction, normalization)  
3. Feature alignment with training data  
4. Prediction using trained model  
5. Output generation (individual + mean crystallinity)  



## Model

- **Final Model:** Partial Least Squares (PLS) Regression  
- Compared with Random Forest  

**Why PLS?**
- Handles high-dimensional spectral data effectively  
- Captures latent relationships  
- Performs better for chemometric applications  


## Web Application

- Upload CSV file  
- Run predictions instantly  
- View:
  - Spectrum-wise crystallinity  
  - Mean crystallinity  


## Deployment

- Dockerized application  
- Served using Gunicorn  
- Deployed on AWS EC2  


## Run Locally

```bash
docker build -t raman-api .
docker run -p 5000:5000 raman-api
