import random
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from practice.perceptron import perceptron


def f(x):
    return 0.5 * x - 1


random.seed(7)
x_limit = 320
y_limit = 120

points = [
    (random.uniform(-x_limit, x_limit), random.uniform(-y_limit, y_limit), 1)
    for _ in range(2000)
]
perceptron = perceptron(3, learning_rate=0.0001)

fig, ax = plt.subplots()
ax.set(
    xlim=(-x_limit, x_limit),
    ylim=(-y_limit, y_limit),
    xlabel="x",
    ylabel="y",
    title="The perceptron",
)
x_ends = [-x_limit, x_limit]
ax.plot(x_ends, [f(x) for x in x_ends], color="black")
dots = ax.scatter(
    [p[0] for p in points],
    [p[1] for p in points],
    s=9,
    edgecolors="black",
    linewidths=0.25,
)


def update(frame):
    point = points[frame % len(points)]
    x, y, _ = point
    perceptron.train(point, 1 if y > f(x) else -1)
    dots.set_facecolors(
        ["gray" if perceptron.feed_forward(p) > 0 else "white" for p in points]
    )
    return (dots,)


animation = FuncAnimation(fig, update, interval=30, cache_frame_data=False)
plt.show()
