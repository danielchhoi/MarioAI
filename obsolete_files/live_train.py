import argparse
import json
import random
from copy import deepcopy
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from queue import Queue

import gym_super_mario_bros
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from nes_py.wrappers import JoypadSpace

from inspect_mario import center_grid, read_grid
from model import MarioNetwork, REJUMP_ACTION, STALL_LIMIT


GROUP_SIZES = (7, 7, 6)
WORKER_COUNT = 8
MAX_FRAMES = 2000
SAVE_INTERVAL = 20
TRAINING_LEVEL = "SuperMarioBros-1-1-v0"
POPULATION_FILE = "steady_state_population.json"
LEGACY_POPULATION_FILE = "training_population.json"
BEST_AGENT_FILE = "best_agent.json"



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


def choose_parents(population, fitness_scores):
    agent_indices = list(range(len(population)))

    # Higher scores give an agent a better chance of being picked.
    selection_weights = []
    for fitness in fitness_scores:
        selection_weights.append(fitness + 1)

    first_index = random.choices(agent_indices, weights=selection_weights)[0]

    # Remove the first parent from the second draw.
    selection_weights[first_index] = 0
    second_index = random.choices(agent_indices, weights=selection_weights)[0]

    return population[first_index], population[second_index]


def make_child(first_parent, second_parent):
    child = deepcopy(first_parent)

    weight_layers = [
        (child.hidden_weights, second_parent.hidden_weights),
        (child.output_weights, second_parent.output_weights),
    ]

    for child_layer, second_parent_layer in weight_layers:
        for row_index in range(len(child_layer)):
            child_row = child_layer[row_index]
            second_parent_row = second_parent_layer[row_index]

            for index in range(len(child_row)):
                if random.random() < 0.5:
                    child_row[index] = second_parent_row[index]

                if random.random() < 0.05:
                    child_row[index] += random.uniform(-0.1, 0.1)

    bias_layers = [
        (child.hidden_biases, second_parent.hidden_biases),
        (child.output_biases, second_parent.output_biases),
    ]

    for child_biases, second_parent_biases in bias_layers:
        for index in range(len(child_biases)):
            if random.random() < 0.5:
                child_biases[index] = second_parent_biases[index]

            if random.random() < 0.05:
                child_biases[index] += random.uniform(-0.1, 0.1)

    return child


def make_game(render_mode=None):
    game = gym_super_mario_bros.make(TRAINING_LEVEL, render_mode=render_mode)
    return JoypadSpace(game, SIMPLE_MOVEMENT)


class Episode:
    """One agent's attempt at the level."""

    def __init__(self, game, model):
        self.game = game
        self.model = model
        game.reset()

        ram = game.unwrapped.ram
        self.start_x = int(ram[109]) * 256 + int(ram[134])
        self.farthest_x = self.start_x
        self.frame = 0
        self.stall_frames = 0
        self.previous_action = 0  # NOOP
        self.queued_jump = None

    def step(self):
        """Take one turn. Return the final fitness when the run ends."""
        if self.queued_jump is not None:
            # Finish the re-jump by pressing A again on this frame.
            action = self.queued_jump
            self.queued_jump = None
        else:
            previous_buttons = SIMPLE_MOVEMENT[self.previous_action]
            previous_a = "A" in previous_buttons
            action = choose_action(self.game, self.model, self.stall_frames, previous_a)

            if action == REJUMP_ACTION:
                # Keep the other buttons held while releasing A for one frame.
                self.queued_jump = self.previous_action
                release_buttons = previous_buttons.copy()
                release_buttons.remove("A")
                if not release_buttons:
                    release_buttons = ["NOOP"]
                action = SIMPLE_MOVEMENT.index(release_buttons)

        _, _, terminated, truncated, info = self.game.step(action)
        self.frame += 1
        self.previous_action = action

        current_x = info["x_pos"]
        if current_x > self.farthest_x:
            self.farthest_x = current_x
            self.stall_frames = 0
        else:
            self.stall_frames += 1

        distance = self.farthest_x - self.start_x
        if info["flag_get"]:
            frames_left = MAX_FRAMES - self.frame
            speed_multiplier = 1 + frames_left / MAX_FRAMES
            return distance * 3 * speed_multiplier

        if (
            info["death"]
            or terminated
            or truncated
            or self.stall_frames >= STALL_LIMIT
            or self.frame >= MAX_FRAMES
        ):
            return distance

        return None


def evaluate(game, model, show_game=False):
    episode = Episode(game, model)

    while True:
        fitness = episode.step()

        if show_game:
            game.render()

        if fitness is not None:
            return fitness


def evaluate_population(games, population, show_game=False, show_population=False):
    """Evaluate a fixed batch when comparing agents under the same rules."""
    episodes = []
    for game, model in zip(games, population, strict=True):
        episodes.append(Episode(game, model))

    scores = [None] * len(episodes)

    while None in scores:
        for index, episode in enumerate(episodes):
            if scores[index] is None:
                scores[index] = episode.step()

        if show_game:
            games[0].render()

        if show_population:
            draw_population(games)

    return scores


def draw_population(games):
    import cv2

    views = []
    for game in games:
        views.append(game.render())

    rows = []
    for first_column in range(0, len(views), 5):
        rows.append(cv2.hconcat(views[first_column:first_column + 5]))

    grid = cv2.vconcat(rows)
    display = cv2.cvtColor(grid, cv2.COLOR_RGB2BGR)
    display = cv2.resize(display, None, fx=0.75, fy=0.75)
    cv2.imshow("Mario AI Training", display)

    key = cv2.waitKey(1)
    return key == ord("q") or key == 27


worker_game = None


def score_headless_agent(model):
    global worker_game

    if worker_game is None:
        worker_game = make_game()

    return evaluate(worker_game, model)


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


class TrainingPopulation:
    def __init__(self):
        saved_agent = read_json(BEST_AGENT_FILE)
        self.best_fitness = -1
        if saved_agent is not None:
            self.best_fitness = saved_agent["fitness"]

        saved = read_json(POPULATION_FILE)
        if saved is None:
            saved = read_json(LEGACY_POPULATION_FILE)
            if saved is not None:
                print("Imported the previous groups into steady-state training.")

        self.completed_runs = 0
        self.groups = []
        self.parents = []
        self.slots = []

        if saved is None:
            saved_groups = [[] for _ in GROUP_SIZES]
            saved_parents = [[] for _ in GROUP_SIZES]
            if saved_agent is not None:
                saved_groups[0].append(saved_agent["parameters"])
        else:
            saved_groups = saved["groups"]
            saved_parents = saved.get("parents", [[] for _ in GROUP_SIZES])
            self.completed_runs = saved.get("completed_runs", 0)

        if len(saved_groups) != len(GROUP_SIZES) or len(saved_parents) != len(GROUP_SIZES):
            raise ValueError("The saved population must have three groups.")

        for group_index, group_size in enumerate(GROUP_SIZES):
            group = []
            for parameters in saved_groups[group_index]:
                group.append(restore_model(parameters))

            if len(group) > group_size:
                raise ValueError("A saved group is larger than its configured size.")

            while len(group) < group_size:
                group.append(MarioNetwork())

            self.groups.append(group)

            parent_pool = []
            for entry in saved_parents[group_index]:
                parent = restore_model(entry["parameters"])
                parent_pool.append((entry["fitness"], parent))
            self.parents.append(parent_pool)

            for index in range(group_size):
                self.slots.append((group_index, index))

    def model_at(self, slot):
        group_index, index = self.slots[slot]
        return self.groups[group_index][index]

    def finish_run(self, slot, fitness):
        group_index, index = self.slots[slot]
        group = self.groups[group_index]
        model = group[index]
        parent_pool = self.parents[group_index]

        if fitness > self.best_fitness:
            save_json(BEST_AGENT_FILE, {"fitness": fitness, "parameters": vars(model)})
            self.best_fitness = fitness
            print(f"Saved a new best agent: {fitness:.2f}", flush=True)

        # Keep the best completed agents as parents for this group.
        parent_pool.insert(0, (fitness, model))
        parent_pool.sort(key=lambda entry: entry[0], reverse=True)
        del parent_pool[GROUP_SIZES[group_index]:]

        if len(parent_pool) < 2:
            group[index] = MarioNetwork()
        else:
            parent_scores = []
            parent_models = []
            for score, parent in parent_pool:
                parent_scores.append(score)
                parent_models.append(parent)

            first_parent, second_parent = choose_parents(parent_models, parent_scores)
            group[index] = make_child(first_parent, second_parent)

        self.completed_runs += 1

        if self.completed_runs % SAVE_INTERVAL == 0:
            self.save()
            group_bests = []
            for pool in self.parents:
                best = pool[0][0] if pool else None
                group_bests.append(best)

            print(
                f"Completed runs: {self.completed_runs} | Group bests: {group_bests}",
                flush=True,
            )

    def save(self):
        saved_groups = []
        for group in self.groups:
            saved_groups.append([vars(model) for model in group])

        saved_parents = []
        for pool in self.parents:
            entries = []
            for fitness, model in pool:
                entries.append({"fitness": fitness, "parameters": vars(model)})
            saved_parents.append(entries)

        save_json(
            POPULATION_FILE,
            {
                "completed_runs": self.completed_runs,
                "groups": saved_groups,
                "parents": saved_parents,
            },
        )


def report_result(results, slot, fitness):
    results.put((slot, fitness, None))


def report_worker_error(results, slot, error):
    results.put((slot, None, error))


def submit_slot(pool, results, population, slot):
    pool.apply_async(
        score_headless_agent,
        (population.model_at(slot),),
        callback=partial(report_result, results, slot),
        error_callback=partial(report_worker_error, results, slot),
    )


def train_headless(population, run_limit):
    results = Queue()
    submitted = 0
    finished = 0

    with get_context("spawn").Pool(processes=WORKER_COUNT) as pool:
        for slot in range(len(population.slots)):
            if run_limit and submitted >= run_limit:
                break

            submit_slot(pool, results, population, slot)
            submitted += 1

        while finished < submitted:
            slot, fitness, error = results.get()
            if error is not None:
                raise error

            population.finish_run(slot, fitness)
            finished += 1

            # Refill this slot as soon as its result is available.
            if not run_limit or submitted < run_limit:
                submit_slot(pool, results, population, slot)
                submitted += 1


def train_live(population, run_limit):
    import cv2

    games = []
    episodes = []
    finished = 0
    display_frame = 0

    try:
        for slot in range(len(population.slots)):
            game = make_game(render_mode="rgb_array")
            games.append(game)
            episodes.append(Episode(game, population.model_at(slot)))

        while not run_limit or finished < run_limit:
            for slot, episode in enumerate(episodes):
                fitness = episode.step()
                if fitness is None:
                    continue

                population.finish_run(slot, fitness)
                finished += 1

                if run_limit and finished >= run_limit:
                    return

                # The other agents keep their games and play on.
                episodes[slot] = Episode(games[slot], population.model_at(slot))

            display_frame += 1
            if display_frame % 4 == 0 and draw_population(games):
                return
    finally:
        for game in games:
            game.close()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--runs",
        type=int,
        default=0,
        help="Stop after this many completed attempts. Zero runs until stopped.",
    )
    args = parser.parse_args()
    if args.runs < 0:
        parser.error("--runs must be zero or a positive integer")

    population = TrainingPopulation()
    # Put the 1-1 winner in the first slot of Group 1.
    winner = read_json("best_agent_1_1_clear.json")
    if winner is None:
        raise SystemExit("Missing best_agent_1_1_clear.json.")

    population.groups[0][0] = restore_model(winner["parameters"])
    print(
        f"{len(population.slots)} agents | Groups: {GROUP_SIZES} | "
        f"Completed runs: {population.completed_runs}",
        flush=True,
    )

    try:
        if args.headless:
            print(f"Headless training with {WORKER_COUNT} workers.", flush=True)
            train_headless(population, args.runs)
        else:
            print("Press Q in the game window or Control+C in Terminal to stop.", flush=True)
            train_live(population, args.runs)
    except KeyboardInterrupt:
        print("\nTraining stopped.", flush=True)
    finally:
        population.save()
        print(f"Population saved after {population.completed_runs} completed runs.", flush=True)


if __name__ == "__main__":
    main()
