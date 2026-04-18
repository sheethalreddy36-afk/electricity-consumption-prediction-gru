# Electricity Consumption Prediction using Deep GRU

## Overview
This project implements a deep learning model to predict electricity consumption using time-series smart meter data. A two-layer GRU (Gated Recurrent Unit) network is used to capture temporal patterns and forecast future values.

---

## Dataset
- Source: UCI Household Electric Power Consumption  
- Size: ~2 million records  
- Feature: Global Active Power (kW)  
- Frequency: Minute-level time series  

Note: The dataset is not included due to size constraints.

Download:
https://archive.ics.uci.edu/ml/datasets/Individual+household+electric+power+consumption

Place the file at:
```
data/raw/household_power_consumption.txt
```

---

## Model
- Architecture: Deep GRU (2 layers)  
- Hidden units: 64  
- Dropout: 0.2  
- Sequence length: 60  

---

## Performance
- RMSE: 0.1738 kW  
- MAE: 0.0681 kW  

The model achieves low prediction error and captures consumption trends effectively.

---

## Project Structure
```
electricity_project/
├── src/        # Data processing, model, training
├── app/        # Streamlit interface
├── outputs/    # Saved model and plots
├── data/       # Dataset (not included)
├── main.py
└── requirements.txt
```

---

## Usage

Install dependencies:
```
pip install -r requirements.txt
```

Run application:
```
streamlit run app/app.py
```

---

## Application
The Streamlit interface allows:
- Visualization of actual vs predicted values  
- Evaluation metrics display (RMSE, MAE)  
- Adjustable prediction window  
- Optional custom dataset input  

---

## Remarks
The model performs well for stable consumption patterns, with minor deviations during sudden spikes due to lack of external contextual features.

---

## Author
Vasu  