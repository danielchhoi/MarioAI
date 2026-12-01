import random

GRID_INPUT_COUNT = 169
MODEL_INPUT_COUNT = GRID_INPUT_COUNT + 2
STALL_LIMIT = 120
REJUMP_ACTION = 7


def neuron(inputs, weights, bias):
    weighted_sum = 0.0

    for index in range(len(inputs)):
        weighted_sum += inputs[index] * weights[index]

    return weighted_sum + bias


def layer(inputs, weight_rows, biases):
    outputs = []

    for index in range(len(weight_rows)):
        output = neuron(inputs, weight_rows[index], biases[index])
        outputs.append(output)

    return outputs


class MarioNetwork:
    def __init__(self):
        hidden_count = 16
        action_count = REJUMP_ACTION + 1

        # Each hidden neuron has one weight for each input.
        self.hidden_weights = []

        for _ in range(hidden_count):
            weights = []

            for _ in range(MODEL_INPUT_COUNT):
                weight = random.uniform(-0.1, 0.1)
                weights.append(weight)

            self.hidden_weights.append(weights)

        self.hidden_biases = [0.0] * hidden_count

        # Each action gets one weight for each hidden neuron.
        self.output_weights = []

        for _ in range(action_count):
            weights = []

            for _ in range(hidden_count):
                weight = random.uniform(-0.1, 0.1)
                weights.append(weight)

            self.output_weights.append(weights)

        self.output_biases = [0.0] * action_count

    def load_parameters(self, parameters):
        self.hidden_weights = []

        for saved_row in parameters["hidden_weights"]:
            weights = saved_row.copy()

            if not GRID_INPUT_COUNT <= len(weights) <= MODEL_INPUT_COUNT:
                raise ValueError(f"Unexpected hidden weight count: {len(weights)}")

            # Older saves can be missing the stall input, the A input, or both.
            # Zero weights keep those agents' decisions the same when loaded.
            while len(weights) < MODEL_INPUT_COUNT:
                weights.append(0.0)

            self.hidden_weights.append(weights)

        self.hidden_biases = parameters["hidden_biases"]
        self.output_weights = []
        for row in parameters["output_weights"]:
            self.output_weights.append(row.copy())
        self.output_biases = parameters["output_biases"].copy()

        # A zero re-jump score keeps old agents' choices the same.
        if len(self.output_weights) == REJUMP_ACTION:
            self.output_weights.append([0.0] * len(self.hidden_weights))
            self.output_biases.append(0.0)

    def forward(self, inputs, frames_without_progress=0, previous_a=False):
        # Keep the original grid list intact.
        network_inputs = inputs.copy()

        # Turn the stall counter into a number between 0 and 1.
        stall_input = frames_without_progress / STALL_LIMIT
        network_inputs.append(stall_input)

        # 1 if the last controller action held A, otherwise 0.
        network_inputs.append(float(previous_a))

        hidden_totals = layer(
            network_inputs, self.hidden_weights, self.hidden_biases
        )

        # ReLU turns negative numbers into zero.
        hidden_outputs = []

        for value in hidden_totals:
            hidden_outputs.append(max(0.0, value))

        scores = layer(hidden_outputs, self.output_weights, self.output_biases)
        normal_scores = scores[:REJUMP_ACTION]

        if previous_a:
            # Re-jump's output is its margin over the best normal move.
            # At zero, the normal move wins the tie.
            normal_scores.append(max(normal_scores) + scores[REJUMP_ACTION])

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
