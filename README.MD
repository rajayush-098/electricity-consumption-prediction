# Electricity Consumption Prediction Using Machine Learning

## Project Overview

This project predicts electricity consumption using Machine Learning.

It uses environmental and building-related information such as temperature, humidity, building area, occupancy, HVAC usage and lighting usage.

A Streamlit web application allows users to enter building information and receive an estimated electricity consumption value.

## Machine Learning Algorithms

Three algorithms were implemented and compared:

1. Linear Regression
2. Decision Tree Regression
3. Random Forest Regression

Linear Regression was selected as the final model based on test performance.

## Model Performance

| Metric | Result |
|---|---:|
| MAE | 4.0890 |
| RMSE | 4.9958 |
| R² Score | 0.5927 |

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook
- Streamlit
- Joblib

## Project Structure

- app: Streamlit web application
- data: Original and processed datasets
- models: Trained Machine Learning models
- notebooks: Project development notebooks
- results: Model evaluation results

## How to Run

Install the required libraries:

pip install -r requirements.txt

Run the application:

streamlit run app/app.py

## Final Model

Linear Regression

## Project Team

- Ayush Raj
- Vikramaditya
- Rupam Dixit

## Faculty Guide

Dr. Nidhi Tyagi