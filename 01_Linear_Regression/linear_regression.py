import torch
from torch import nn

# 01 Prepare dataset
x_data = torch.tensor([[1.0], [2.0], [3.0]])
y_data = torch.tensor([[3.0], [5.0], [7.0]])

# 02 Define model
class LinearModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 1)

    def forward(self, x):
        y_pred = self.linear(x)
        return y_pred

model = LinearModel()

# 03 Define loss function and optimizer
criterion = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

# 04 Training loop
for epoch in range(1000):
    # Forward
    y_pred = model(x_data)
    loss = criterion(y_pred, y_data)

    # Backward
    optimizer.zero_grad()
    loss.backward()

    # Update
    optimizer.step()

    # Print loss every 100 epochs
    if (epoch + 1) % 100 == 0:
        print(f"epoch: {epoch+1}, loss: {loss.item():.6f}")

# Output learned parameters
print("\nLearned parameters:")
print("weight =", model.linear.weight.item())
print("bias   =", model.linear.bias.item())

# Test prediction
x_test = torch.tensor([[4.0]])
y_test = model(x_test)
print("\nPrediction:")
print(f"x = 4.0, y_pred = {y_test.item():.4f}")