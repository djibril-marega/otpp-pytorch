from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.optim as optim

# code for OPPT optimzer test
# simple logistic regression model for testing

X, y = make_classification(
    n_samples=1000,
    n_features=20,
    random_state=42
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

class LogisticRegressionModel(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)
    
    def forward(self, x):
        return torch.sigmoid(self.linear(x))


# Convert data to tensor
X_train_t = torch.tensor(X_train, dtype=torch.float32)
y_train_t = torch.tensor(y_train.reshape(-1,1), dtype=torch.float32)

X_test_t = torch.tensor(X_test, dtype=torch.float32)
y_test_t = torch.tensor(y_test.reshape(-1,1), dtype=torch.float32)

# parameters definition
n_features = X_train.shape[1]
weights = torch.randn(n_features, 1, requires_grad=True)
bias = torch.randn(1, requires_grad=True)
model_params = {'coef_': weights, 'intercept_': bias}

stop_steps = 10
steps_list = [torch.full((1,), float('inf')).clone() for _ in range(stop_steps)]
steps_list_index = 0
def is_stop_steps(stop_steps, obj_func_n, steps_list, epsilon=1e-3):
    global steps_list_index 
    if steps_list_index == stop_steps:
        steps_list_index = 0
    
    steps_list[steps_list_index] = obj_func_n
    print(steps_list)

    steps_list_index +=1
    return torch.std(torch.tensor(steps_list), unbiased=False) < epsilon


# sigmoïde function + log-loss + régularization L2
def objective(weights, bias, X, y, reg=0.01):
    logits = X @ weights + bias
    bce = nn.BCEWithLogitsLoss()
    log_loss = bce(logits, y)
    l2 = reg * (weights ** 2).sum()

    return log_loss + l2

model = LogisticRegressionModel(X_train.shape[1])
learning_rate = 0.1
optimizer = optim.SGD([weights, bias], lr=learning_rate)
n_epochs = 5000
for epoch in range(n_epochs):
    model.train()
    #otpp.optimize() optimization classique
    obj_func_n=objective(weights, bias, X_train_t, y_train_t, reg=0.01)
    optimizer.zero_grad()
    obj_func_n.backward()
    optimizer.step()
    print(f"epoch -> {epoch} -> LOG LOSS: {obj_func_n}")
    if is_stop_steps(stop_steps, obj_func_n, steps_list, epsilon=1e-3):
         break

print(f"BEST PARAMS : weights -> {weights} et {bias}")
#print(f"params_low finale: {otpp.params_low}")
#print(f"params_high2 finale: {otpp.params_high2}")
#print(f"params_high1 finale: {otpp.params_high1}")