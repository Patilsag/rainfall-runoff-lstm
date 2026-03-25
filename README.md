# 🌊 LSTM Rainfall-Runoff Forecasting 
[![Python 3.14](https://img.shields.io/badge/python-3.14-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)

This project implements a Deep Learning pipeline to predict river discharge using the **CAMELS** dataset. By leveraging **Long Short-Term Memory (LSTM)** networks, we model the complex, non-linear relationship between meteorological forcing (rain/temp) and catchment response.

---

## 📊 Model Performance
![Hydrograph Prediction](results/hydrograph.png)
*Figure 1: Observed vs. Predicted Streamflow for USGS Basin 01013500.*

| Metric | Value |
| :--- | :--- |
| **RMSE** | ~1932 cfs |
| **NSE** | [Your NSE Value Here] |
| **Lookback** | 30 Days |

---

## 🧠 Hydrologic Intuition
Traditional models use manual "tanks" to simulate groundwater. This LSTM replaces them with:
- **Cell State:** A proxy for **Soil Moisture Storage**. It "remembers" rain from days ago.
- **Forget Gate:** Learns the **Recession Limb**—how fast a basin dries out after a storm.
- **Lag Time:** Captures the physical delay between a storm and the river's peak.



---

## 🛠️ Setup & Reproducibility

1. **Clone & Install:**
   ```bash
   git clone [https://github.com/Patilsag/rainfall-runoff-lstm.git](https://github.com/Patilsag/rainfall-runoff-lstm.git)
   pip install -r requirements.txt