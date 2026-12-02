"""Train or replay Mario with a single population."""

import argparse
import json
import random
import torch
from copy import deepcopy
from pathlib import Path

import gym_super_mario_bros
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from nes_py.wrappers import JoypadSpace

from inspect_mario import center_grid, read_grid
from model import MarioNetwork, REJUMP_ACTION, STALL_LIMIT


POPULATION_SIZE = 20
WATCH_COUNT = 50
GRID_COLUMNS = 10
MAX_FRAMES = 2000
POPULATION_FILE = "simple_population.json"
BEST_AGENT_FILE = "best_agent.json"


def make_game(level="1-1", render_mode=None):
    game = gym_super_mario_bros.make(
        f"SuperMarioBros-{level}-v0", render_mode=render_mode
    )
    return JoypadSpace(game, SIMPLE_MOVEMENT)


def choose_action(game, model, frames_without_progress=0, previous_a=False):
    grid, mario_row, mario_column = read_grid(game.unwrapped.ram)
    centered_grid = center_grid(grid, mario_row, mario_column)

    inputs = []
    for row in centered_grid:
        for tile in row:
            inputs.append(tile)

    scores = model.forward(inputs, frames_without_progress, previous_a)
    best_score = max(scores)
    return scores.index(best_score)


class Episode:
    """One agent's attempt, advanced one frame at a time."""

    def __init__(self, game, model):
        self.game = game
        self.model = model
        game.reset()
        ram = game.unwrapped.ram
        self.start_x = int(ram[109]) * 256 + int(ram[134])
        self.farthest_x = self.start_x
        self.stall_frames = 0
        self.previous_action = 0
        self.queued_jump = None
        self.frame = 0

    def step(self):
        if self.queued_jump is not None:
            action = self.queued_jump
            self.queued_jump = None
        else:
            previous_buttons = SIMPLE_MOVEMENT[self.previous_action]
            previous_a = "A" in previous_buttons
            action = choose_action(
                self.game, self.model, self.stall_frames, previous_a
            )

            if action == REJUMP_ACTION:
                # Release A for one frame, then repeat the original buttons.
                self.queued_jump = self.previous_action
                release_buttons = previous_buttons.copy()
                release_buttons.remove("A")
                action = SIMPLE_MOVEMENT.index(release_buttons or ["NOOP"])

        _, _, terminated, truncated, info = self.game.step(action)
        self.frame += 1
        self.previous_action = action

        if info["x_pos"] > self.farthest_x:
            self.farthest_x = info["x_pos"]
            self.stall_frames = 0
        else:
            self.stall_frames += 1

        distance = self.farthest_x - self.start_x
        if info["flag_get"]:
            frames_left = MAX_FRAMES - self.frame
            speed_multiplier = 1 + frames_left / MAX_FRAMES
            return distance * 3 * speed_multiplier

        if (info["death"] or terminated or truncated
                or self.stall_frames >= STALL_LIMIT or self.frame >= MAX_FRAMES):
            return distance

        return None


def evaluate(game, model, show_game=False):
    if show_game:
        import cv2

    episode = Episode(game, model)
    while True:
        fitness = episode.step()

        if show_game:
            image = cv2.cvtColor(game.render(), cv2.COLOR_RGB2BGR)
            image = cv2.resize(
                image, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST
            )
            cv2.imshow("Mario AI Replay", image)
            key = cv2.waitKey(16) & 0xFF
            if fitness is None and key in (ord("q"), 27):
                return None

        if fitness is not None:
            return fitness


def draw_training_grid(games):
    import cv2

    views = []
    for game in games:
        frame = cv2.cvtColor(game.render(), cv2.COLOR_RGB2BGR)
        views.append(cv2.resize(frame, (128, 120), interpolation=cv2.INTER_NEAREST))

    # Fill any unused spots in the last row with blank tiles.
    blank = views[0].copy()
    blank[:] = 0
    while len(views) % GRID_COLUMNS != 0:
        views.append(blank)

    rows = []
    for start in range(0, len(views), GRID_COLUMNS):
        rows.append(cv2.hconcat(views[start:start + GRID_COLUMNS]))

    cv2.imshow("Mario AI Training", cv2.vconcat(rows))
    key = cv2.waitKey(16) & 0xFF
    return key in (ord("q"), 27)


def evaluate_batch(games, models):
    episodes = []
    for game, model in zip(games, models, strict=True):
        episodes.append(Episode(game, model))

    scores = [None] * len(episodes)
    while None in scores:
        for index, episode in enumerate(episodes):
            if scores[index] is None:
                scores[index] = episode.step()

        if draw_training_grid(games):
            raise KeyboardInterrupt

    return scores


def make_child(first_parent, second_parent):
    child = deepcopy(first_parent)

    with torch.no_grad():
        for child_parameter, other_parameter in zip(
            child.parameters(), second_parent.parameters(), strict=True
        ):
            # Uniform crossover with a 50% probability.
            crossover_mask = torch.rand_like(child_parameter) < 0.5

            child_parameter[crossover_mask] = other_parameter[crossover_mask]

            # Each parameter has a 5% chance of mutation.
            mutation_mask = torch.rand_like(child_parameter) < 0.05

            mutation_values = torch.empty_like(child_parameter)
            mutation_values.uniform_(-0.1, 0.1)

            child_parameter[mutation_mask] += mutation_values[mutation_mask]

    return child


def breed_population(ranked):
    # The top half can breed. The winner also survives unchanged.
    population_size = len(ranked)
    parent_count = max(2, population_size // 2)
    parents = []
    for _, model in ranked[:parent_count]:
        parents.append(model)

    next_population = [parents[0]]
    while len(next_population) < population_size:
        if random.random() < 0.75:
            first_parent, second_parent = random.sample(parents, 2)
        else:
            first_parent = random.choice(parents)
            second_parent = first_parent
        next_population.append(make_child(first_parent, second_parent))

    return next_population


def read_json(filename):
    try:
        with open(filename) as file:
            return json.load(file)
    except FileNotFoundError:
        return None


def save_json(filename, data):
    # Finish writing the new checkpoint before replacing the old one.
    temporary_path = Path(filename + ".tmp")
    with temporary_path.open("w") as file:
        json.dump(data, file, separators=(",", ":"))

    temporary_path.replace(filename)


def restore_model(parameters):
    model = MarioNetwork()
    model.load_parameters(parameters)
    return model


def checkpoint_files(level):
    if level == "1-2":
        return "simple_population_1_2.json", "best_agent_1_2.json"
    return POPULATION_FILE, BEST_AGENT_FILE


def load_1_1_seeds():
    saved = read_json(POPULATION_FILE)
    if saved is not None:
        return saved["agents"]

    saved = read_json("generational_population_50.json")
    if saved is not None:
        agents = []
        for group in saved["groups"]:
            agents.extend(group)
        return agents

    return []


def load_population(level, population_file, champion):
    saved = read_json(population_file)
    if saved is not None:
        population = []
        for parameters in saved["agents"]:
            population.append(restore_model(parameters))
        if len(population) < 2:
            raise ValueError("Training needs at least two saved agents.")
        return saved["generation"], population

    if level == "1-2":
        seeds = load_1_1_seeds()
        if len(seeds) >= 2:
            print(f"Starting 1-2 with {len(seeds)} agents from 1-1.", flush=True)
            return 0, [restore_model(parameters) for parameters in seeds]
        if champion is None:
            champion = read_json(BEST_AGENT_FILE)

    population = []
    if champion is not None:
        population.append(restore_model(champion["parameters"]))

    while len(population) < POPULATION_SIZE:
        population.append(MarioNetwork())

    return 0, population


def train(generations, level="1-1", watch=False):
    population_file, best_agent_file = checkpoint_files(level)
    champion = read_json(best_agent_file)
    best_fitness = champion["fitness"] if champion is not None else -1
    generation, population = load_population(level, population_file, champion)
    stop_generation = generation + generations

    if watch:
        import cv2
        print("Press Q or Esc to stop watching and training.", flush=True)

    games = []
    batch_size = min(WATCH_COUNT, len(population)) if watch else 1
    render_mode = "rgb_array" if watch else None

    try:
        for _ in range(batch_size):
            games.append(make_game(level, render_mode=render_mode))

        while generation < stop_generation:
            ranked = []
            if watch:
                for start in range(0, len(population), batch_size):
                    batch = population[start:start + batch_size]
                    print(f"World {level} | Generation {generation + 1} | "
                          f"Agents {start + 1}–{start + len(batch)}", flush=True)
                    scores = evaluate_batch(games[:len(batch)], batch)
                    ranked.extend(zip(scores, batch))
            else:
                for model in population:
                    fitness = evaluate(games[0], model)
                    ranked.append((fitness, model))

            ranked.sort(key=lambda result: result[0], reverse=True)

            fitness, winner = ranked[0]
            if fitness > best_fitness:
                save_json(best_agent_file, {
                    "fitness": fitness,
                    "parameters": winner.get_parameters(),
                })
                best_fitness = fitness

            population = breed_population(ranked)
            generation += 1
            save_json(population_file, {
                "generation": generation,
                "agents": [model.get_parameters() for model in population],
            })
            print(f"World {level} | Generation {generation} | "
                  f"Best: {fitness} | Record: {best_fitness}",
                  flush=True)
    except KeyboardInterrupt:
        print("\nStopped. Training resumes from the last saved generation.")
    finally:
        for game in games:
            game.close()
        if watch:
            cv2.destroyAllWindows()


def replay(level):
    import cv2

    _, best_agent_file = checkpoint_files(level)
    champion = read_json(best_agent_file)
    if champion is None and level == "1-2":
        champion = read_json(BEST_AGENT_FILE)
        if champion is not None:
            print("Replaying the 1-1 champion on 1-2.")

    if champion is None:
        raise SystemExit("No saved champion. Train an agent first.")

    model = restore_model(champion["parameters"])
    game = make_game(level, render_mode="rgb_array")
    try:
        fitness = evaluate(game, model, show_game=True)
        if fitness is not None:
            print(f"Replay fitness: {fitness}")
    finally:
        game.close()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true", help="Show up to 50 agents training.")
    parser.add_argument("--generations", type=int, default=10)
    parser.add_argument("--level", choices=("1-1", "1-2"), default="1-1")
    parser.add_argument("--replay", nargs="?", const="1-1", choices=("1-1", "1-2"))
    args = parser.parse_args()

    if args.generations < 1:
        parser.error("--generations must be positive.")

    if args.replay is not None:
        if args.watch:
            parser.error("--watch is for training. --replay already opens a window.")
        replay(args.replay)
    else:
        train(args.generations, args.level, watch=args.watch)


if __name__ == "__main__":
    main()
