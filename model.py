import torch
import torch.nn as nn

GRID_INPUT_COUNT = 169
MODEL_INPUT_COUNT = GRID_INPUT_COUNT + 2
STALL_LIMIT = 120
REJUMP_ACTION = 7


class MarioNetwork(nn.Module):
    def __init__(self):
        super().__init__()

        hidden_count = 16
        action_count = REJUMP_ACTION + 1

        self.hidden = nn.Linear(MODEL_INPUT_COUNT, hidden_count)
        self.relu = nn.ReLU()
        self.output = nn.Linear(hidden_count, action_count)

        # Preserve our original weight initialization.
        nn.init.uniform_(self.hidden.weight, -0.1, 0.1)
        nn.init.uniform_(self.output.weight, -0.1, 0.1)
        nn.init.zeros_(self.hidden.bias)
        nn.init.zeros_(self.output.bias)

    def load_parameters(self, parameters):
        hidden_weights = []

        for saved_row in parameters["hidden_weights"]:
            weights = saved_row.copy()

            if not GRID_INPUT_COUNT <= len(weights) <= MODEL_INPUT_COUNT:
                raise ValueError(
                    f"Unexpected hidden weight count: {len(weights)}"
                )

            while len(weights) < MODEL_INPUT_COUNT:
                weights.append(0.0)

            hidden_weights.append(weights)

        hidden_biases = parameters["hidden_biases"].copy()

        output_weights = []

        for row in parameters["output_weights"]:
            output_weights.append(row.copy())

        output_biases = parameters["output_biases"].copy()

        # Maintain compatibility with older saved agents.
        if len(output_weights) == REJUMP_ACTION:
            output_weights.append([0.0] * len(hidden_weights))
            output_biases.append(0.0)

        with torch.no_grad():
            self.hidden.weight.copy_(torch.tensor(hidden_weights))
            self.hidden.bias.copy_(torch.tensor(hidden_biases))
            self.output.weight.copy_(torch.tensor(output_weights))
            self.output.bias.copy_(torch.tensor(output_biases))

    def get_parameters(self):
        # Preserve our existing JSON checkpoint format.
        return {
            "hidden_weights": self.hidden.weight.detach().tolist(),
            "hidden_biases": self.hidden.bias.detach().tolist(),
            "output_weights": self.output.weight.detach().tolist(),
            "output_biases": self.output.bias.detach().tolist()
        }

    @torch.no_grad()
    def forward(self, inputs, frames_without_progress=0, previous_a=False):
        network_inputs = inputs.copy()

        stall_input = frames_without_progress / STALL_LIMIT
        network_inputs.append(stall_input)
        network_inputs.append(float(previous_a))

        network_inputs = torch.tensor(network_inputs, dtype=torch.float32)

        hidden_outputs = self.relu(self.hidden(network_inputs))
        scores = self.output(hidden_outputs).tolist()

        normal_scores = scores[:REJUMP_ACTION]

        if previous_a:
            normal_scores.append(
                max(normal_scores) + scores[REJUMP_ACTION]
            )

        return normal_scores


if __name__ == "__main__":
    model = MarioNetwork()

    inputs = [0.0] * GRID_INPUT_COUNT
    inputs[84] = 2.0

    scores = model.forward(inputs, frames_without_progress=60)
    best_score = max(scores)
    chosen_action = scores.index(best_score)

    print("Action scores:", scores)
    print("Chosen action:", chosen_action)