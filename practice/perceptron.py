import random

class perceptron:
    def __init__(self, n, learning_rate = 0.01):
        self.weights = [random.uniform(-1,1) for _ in range(n)]
        self.learning_rate = learning_rate

    def feed_forward(self, inputs):
        total = sum (value * weight for value, weight in zip(inputs, self.weights))
        return 1 if total > 0 else -1

    def train(self, inputs, desired):
        guess = self.feed_forward(inputs)
        error = desired - guess
        for index, value in enumerate(inputs):
            self.weights[index] += error * value * self.learning_rate

    def f(x):
        return 0.5*x-1

    
