import torch
import matplotlib.pyplot as plt
import numpy as np
from sequencing import prepare_sequences
from model import RainfallRunoffLSTM

def evaluate():
    # 1. Setup
    path = "data/processed_basin_01013500.csv"
    input_size, hidden_size, num_layers, output_size = 3, 128, 2, 1
    lookback = 60
    
    # 2. Load Data and Model
    X, y, scaler_y = prepare_sequences(path, lookback=lookback)
    
    # Use the same split as training (last 20% for testing)
    train_size = int(len(X) * 0.8)
    X_test, y_test = X[train_size:], y[train_size:]
    
    model = RainfallRunoffLSTM(input_size, hidden_size, num_layers, output_size)
    model.load_state_dict(torch.load("data/runoff_model.pth"))
    model.eval() # Set to evaluation mode
    
    # 3. Predict
    with torch.no_grad():
        predictions = model(X_test)
    
    # 4. Inverse Scale (Back to cfs units)
    # We want to see real flow values, not 0.0 to 1.0 decimals
    y_test_real = scaler_y.inverse_transform(y_test.numpy())
    preds_real = scaler_y.inverse_transform(predictions.numpy())
    
    # 5. Plot the Hydrograph
    plt.figure(figsize=(15, 6))
    plt.plot(y_test_real, label='Actual Flow (USGS)', alpha=0.7)
    plt.plot(preds_real, label='LSTM Prediction', alpha=0.7)
    plt.title("Rainfall-Runoff Prediction: Actual vs Predicted")
    plt.xlabel("Days (Test Period)")
    plt.ylabel("Discharge (cfs)")
    plt.legend()
    plt.show()

    # ... (existing prediction and inverse scaling code) ...

    # 6. Calculate Metrics
    # Nash-Sutcliffe Efficiency (NSE)
    numerator = np.sum((y_test_real - preds_real)**2)
    denominator = np.sum((y_test_real - np.mean(y_test_real))**2)
    nse = 1 - (numerator / denominator)
    
    # Root Mean Squared Error (RMSE)
    rmse = np.sqrt(np.mean((y_test_real - preds_real)**2))
    
    print("-" * 30)
    print(f"📊 MODEL PERFORMANCE")
    print(f"RMSE: {rmse:.2f} cfs")
    print(f"NSE:  {nse:.4f}") 
    print("-" * 30)
    
    if nse > 0.7:
        print("Status: Excellent Model! Ready for USGS deployment.")
    elif nse > 0.5:
        print("Status: Good Model. Capturing the main signals.")
    else:
        print("Status: Needs work. Try increasing EPOCHS or HIDDEN_SIZE.")

if __name__ == "__main__":
    evaluate()