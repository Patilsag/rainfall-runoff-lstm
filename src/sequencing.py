import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler
import os

def prepare_sequences(csv_path, lookback=30):
    df = pd.read_csv(csv_path, index_col='date', parse_dates=True)
    
    # We'll use these features: Precip, Tmax, Tmin, and the Target: q_cfs
    # Note: Column names in Daymet are often 'prcp(mm/day)', etc. 
    # Let's dynamically find them or use the ones we know.
    features = ['prcp(mm/day)', 'tmax(C)', 'tmin(C)']
    target = 'q_cfs'
    
    # 1. Scale the data
    scaler_x = MinMaxScaler()
    scaler_y = MinMaxScaler()
    
    x_scaled = scaler_x.fit_transform(df[features])
    y_scaled = scaler_y.fit_transform(df[[target]])
    
    # 2. Create Windows
    X_list, y_list = [], []
    
    for i in range(len(df) - lookback):
        # Grab 30 days of weather
        X_list.append(x_scaled[i : i + lookback])
        # Grab the flow on the 31st day
        y_list.append(y_scaled[i + lookback])
        
    X = np.array(X_list)
    y = np.array(y_list)
    
    # 3. Convert to PyTorch Tensors
    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.float32)
    
    print(f"Input Shape (Samples, TimeSteps, Features): {X_tensor.shape}")
    print(f"Target Shape (Samples, 1): {y_tensor.shape}")
    
    return X_tensor, y_tensor, scaler_y

if __name__ == "__main__":
    path = "data/processed_basin_01013500.csv"
    X, y, _ = prepare_sequences(path)