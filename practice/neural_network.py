import torch
from torch import nn

layer = nn.Linear(2, 4)

inputs = torch.tensor(
    [
        [1.0, 0.0],
        [0.0, 1.0],
    ]
)
outputs = layer(inputs)

print(outputs)
print(outputs.shape)

relu = nn.ReLU()
hidden = relu(outputs)
print(hidden)

output_layer = nn.Linear(4, 2)
scores = output_layer(hidden)
print(scores)

actions = ["run right", "jump right"]
choices = scores.argmax(dim=1).tolist()
for choice in choices:
    print(actions[choice])

with torch.no_grad():
    output_layer.bias[0] += 1.0

print("After mutation:", output_layer(hidden))