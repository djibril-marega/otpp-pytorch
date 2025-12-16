from otpp_pytorch import OTPP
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

# sigmoïde function + log-loss + régularization L2
def objective(weights, bias, X, y, reg=0.01):
    logits = X @ weights + bias
    bce = nn.BCEWithLogitsLoss()
    log_loss = bce(logits, y)
    l2 = reg * (weights ** 2).sum()

    return log_loss + l2

model = LogisticRegressionModel(X_train.shape[1])
hyper_params = { 'learning_rate': 0.1 }
otpp = OTPP(X_train_t, y_train_t, model, model_params, objective, optim.SGD, learning_rate=0.1, delta=1, epsilon=1e-3)
n_epochs = 5000
for epoch in range(n_epochs):
    model.train()
    otpp.optimize()
    print(f"nb epoch : {epoch} -> obj_low: {otpp.obj_low}, obj_high1: {otpp.obj_high1}, obj_high2 {otpp.obj_high2}")
    if otpp.is_stop_steps():
         break

otpp.get_best_params()
print(f"BEST PARAMS{otpp.best_params}")
#print(f"params_low finale: {otpp.params_low}")
#print(f"params_high2 finale: {otpp.params_high2}")
#print(f"params_high1 finale: {otpp.params_high1}")