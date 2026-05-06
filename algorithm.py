import torch
import torch.nn as nn


class AlgoModel(nn.Module):
    def __init__(
        self,
        input_size: int = 3806,
        num_neurons: int = 256,
        output_size: int = 1,
        num_layers: int = 5,
    ):
        super(AlgoModel, self).__init__()

        self.ln_in = nn.Linear(input_size, num_neurons)
        self.relu = nn.ReLU()
        self.tanh = nn.Tanh()

        self.hidden_layers = nn.ModuleList()
        for _ in range(num_layers):
            self.hidden_layers.append(nn.Linear(num_neurons, num_neurons))

        self.ln_out = nn.Linear(num_neurons, output_size)

        self.initialize_weights()

    def initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.relu(self.ln_in(x))

        for layer in self.hidden_layers:
            x = self.relu(layer(x))

        return self.tanh(self.ln_out(x))

    def predict(self, x):
        with torch.no_grad():
            return self.forward(x)
