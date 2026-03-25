import torch
import torch.nn as nn
from sequencing import prepare_sequences
from model import RainfallRunoffLSTM
import matplotlib.pyplot as plt

# 1. Hyperparameters
INPUT_SIZE = 3      # prcp, tmax, tmin
HIDDEN_SIZE = 128    # "Memory" capacity
NUM_LAYERS = 2      # Depth of the LSTM
OUTPUT_SIZE = 1     # Predicting q_cfs
LEARNING_RATE = 0.0005
EPOCHS = 300
LOOKBACK = 60

def train_model():
    # 2. Load Data
    path = "data/processed_basin_01013500.csv"
    X, y, scaler_y = prepare_sequences(path, lookback=LOOKBACK)
    
    # Split into Train (80%) and Test (20%)
    train_size = int(len(X) * 0.8)
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]

    # 3. Initialize Model, Loss, and Optimizer
    model = RainfallRunoffLSTM(INPUT_SIZE, HIDDEN_SIZE, NUM_LAYERS, OUTPUT_SIZE)
    criterion = nn.MSELoss() # Mean Squared Error
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 4. Training Loop
    print("🚀 Starting Training...")
    losses = []
    for epoch in range(EPOCHS):
        model.train()
        
        # Forward pass
        outputs = model(X_train)
        loss = criterion(outputs, y_train)
        
        # Backward pass and optimization
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        losses.append(loss.item())
        if (epoch+1) % 5 == 0:
            print(f'Epoch [{epoch+1}/{EPOCHS}], Loss: {loss.item():.6f}')

    # 5. Simple Evaluation Plot
    plt.plot(losses)
    plt.title("Training Loss Over Time")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.show()

    # Save the model
    torch.save(model.state_dict(), "data/runoff_model.pth")
    print("✅ Model saved to data/runoff_model.pth")

if __name__ == "__main__":
    train_model()