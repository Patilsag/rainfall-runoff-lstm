import torch
import torch.nn as nn

class RainfallRunoffLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size):
        super(RainfallRunoffLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # The LSTM Layer
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        
        # The fully connected layer that turns LSTM output into a single prediction
        self.fc = nn.Linear(hidden_size, output_size)
        
    def forward(self, x):
        # Initialize hidden state and cell state with zeros
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)
        
        # Forward propagate LSTM
        out, _ = self.lstm(x, (h0, c0))
        
        # We only care about the last time step's output
        out = self.fc(out[:, -1, :])
        return out

print("✅ Model Class Defined.")