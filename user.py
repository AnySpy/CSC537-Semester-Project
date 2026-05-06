import torch
import random
import torch.nn as nn


class UserModel(nn.Module):
    def __init__(
        self,
        input_size: int = 3806,
        num_neurons: int = 256,
        output_size: int = 1,
        num_layers: int = 5,
    ):
        super(UserModel, self).__init__()

        self.ln_in = nn.Linear(input_size, num_neurons)
        self.relu = nn.ReLU()
        self.tanh = nn.Tanh()

        self.hidden_layers = nn.ModuleList()
        for _ in range(num_layers):
            self.hidden_layers.append(nn.Linear(num_neurons, num_neurons))

        self.ln_out = nn.Linear(num_neurons, output_size)

        self.initialize_weights()

    def initialize_weights(self, intensity: int = 2):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
                with torch.no_grad():
                    m.weight *= intensity

    def forward(self, x):
        x = self.relu(self.ln_in(x))

        for layer in self.hidden_layers:
            x = self.relu(layer(x))

        return self.tanh(self.ln_out(x))

    def predict(self, x):
        with torch.no_grad():
            return self.forward(x)

    def output(self, x):
        # In TikTok terms
        if x > 0.75:
            val = 1.0  # Shared
        elif x > 0.50:
            val = 0.75  # Comment
        elif x > 0.25:
            val = 0.50  # Liked
        elif x > -0.25:
            val = 0.0  # Scrolled
        elif x > -0.50:
            val = -0.50  # "Not Interested" button
        elif x > -0.75:
            val = 0.75  # Hate Comment
        else:
            val = -1.0  # Closed app

        # Wrapping it in a tensor so MSELoss can work with it.
        return torch.tensor([[val]])


class PowerUserModel(UserModel):
    def __init__(self):
        super(PowerUserModel, self).__init__()

    def output(self, x):
        # In TikTok terms
        if x > 0.75:
            val = 1.0  # Shared
        elif x > 0.50:
            val = 0.75  # Comment
        elif x > 0.25:
            val = 0.50  # Liked
        elif x > -0.25:
            val = 0.0  # Scrolled
        elif x > -0.50:
            val = -0.50  # "Not Interested" button
        # ? Removed since a "power user" wouldn't leave hate comments on videos when metagaming the algorithm
        # elif x > -0.75:
        #     val = 0.75 # Hate Comment
        else:
            val = -1.0  # Closed app

        return torch.tensor([[val]])
    
class SentimentAwareUserModel(UserModel):
    def __init__(self):
        super(SentimentAwareUserModel, self).__init__()

    def output(self, x):
        if x > 0.75:
            val = 1.0
        elif x > 0.50:
            # Adding random noise to reflect imperfections in sentiment analysis
            val = x + random.uniform(-0.10, 0.10)
        elif x > 0.25:
            val = 0.50
        elif x > -0.25:
            val = 0.0
        elif x > -0.50:
            val = -0.50
        elif x > -0.75:
            val = x + random.uniform(-0.10, 0.10)
        else:
            val = -1.0

        return torch.tensor([[val]])
        


def evaluate(model: UserModel, input):
    model.train(False)
    with torch.no_grad():
        return model.predict(input)
