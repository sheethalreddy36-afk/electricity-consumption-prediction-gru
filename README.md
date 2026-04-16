# ⚡ Electricity Consumption Prediction using Deep GRU

## 📌 Overview
This project predicts electricity consumption using a Deep Recurrent Neural Network (GRU) trained on time-series smart meter data.

## 📊 Dataset
- UCI Household Electric Power Consumption
- ~2 million records
- Feature: Global Active Power (kW)

## ⚙️ Model
- Deep GRU (2 layers)
- Hidden size: 64
- Sequence length: 60
- Dropout: 0.2

## 📈 Performance
- RMSE: 0.1738 kW
- MAE: 0.0681 kW

## 💻 Tech Stack
- Python
- PyTorch
- Streamlit
- Scikit-learn

## 🖥️ Application
Interactive Streamlit dashboard for:
- Prediction visualization
- Performance metrics
- Dynamic time window control

## 🚀 How to Run

```bash
pip install -r requirements.txt
streamlit run app/app.py