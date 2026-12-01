import argparse
from copy import deepcopy
from pathlib import Path
import random

import train


EXPERIMENT = Path("width_comparison")
STARTING_POINT = EXPERIMENT / "starting_point.json"
WIDTH = 32


def grow_network(parameters, width, expansion_random):
    # Loading also upgrades older input and output formats.
    model = train.restore_model(deepcopy(parameters))
    old_width = len(model.hidden_weights)
    if old_width > width:
        raise ValueError(f"Cannot reduce a {old_width}-neuron network to {width}.")

    input_count = len(model.hidden_weights[0])

    for _ in range(width - old_width):
        weights = []
        for _ in range(input_count):
            weights.append(expansion_random.uniform(-0.1, 0.1))

        model.hidden_weights.append(weights)
        model.hidden_biases.append(0.0)

        # Each new neuron starts with zero effect on every action.
        for output_weights in model.output_weights:
            output_weights.append(0.0)

    return vars(model)


def load_starting_point():
    starting_point = train.read_json(STARTING_POINT)
    if starting_point is not None:
        return starting_point

    population = train.read_json(train.POPULATION_FILE)
    champion = train.read_json(train.BEST_AGENT_FILE)

    if population is None or champion is None:
        raise SystemExit("Run this next to train.py and its existing population and champion saves.")

    groups = population["groups"]
    parents = population["parents"]
    if [len(group) for group in groups] != list(train.GROUP_SIZES):
        raise SystemExit("The starting population does not match the trainer's group sizes.")
    if len(parents) != len(groups) or any(len(pool) < 2 for pool in parents):
        raise SystemExit("Each starting group needs at least two saved parents.")
    if len(champion["parameters"]["hidden_weights"]) != 16:
        raise SystemExit("The comparison needs a 16-neuron starting champion.")

    starting_point = {"population": population, "champion": champion}
    EXPERIMENT.mkdir(exist_ok=True)
    train.save_json(str(STARTING_POINT), starting_point)
    return starting_point


def prepare_branch(starting_point, width):
    directory = EXPERIMENT / str(width)
    directory.mkdir(exist_ok=True)
    population_file = directory / "population.json"
    champion_file = directory / "best_agent.json"

    if not population_file.exists():
        expansion_random = random.Random(32)
        original = starting_point["population"]
        groups = []
        parents = []

        for original_group in original["groups"]:
            group = []
            for parameters in original_group:
                group.append(grow_network(parameters, width, expansion_random))
            groups.append(group)

        for original_pool in original["parents"]:
            pool = []
            for parent in original_pool:
                pool.append({
                    "fitness": parent["fitness"],
                    "parameters": grow_network(
                        parent["parameters"], width, expansion_random
                    ),
                })
            parents.append(pool)

        train.save_json(
            str(population_file),
            {"completed_runs": 0, "groups": groups, "parents": parents},
        )

    if not champion_file.exists():
        champion = starting_point["champion"]
        parameters = grow_network(champion["parameters"], width, random.Random(32))
        train.save_json(str(champion_file), {
            "fitness": champion["fitness"],
            "parameters": parameters,
        })

    return population_file, champion_file


def run_branch(starting_point, width, total_runs, workers, seed):
    random.seed(seed)
    population_file, champion_file = prepare_branch(starting_point, width)
    train.POPULATION_FILE = str(population_file)
    train.BEST_AGENT_FILE = str(champion_file)
    train.WORKER_COUNT = workers

    population = train.TrainingPopulation()
    remaining = total_runs - population.completed_runs
    if remaining > 0:
        print(
            f"Width {width} | {population.completed_runs}/{total_runs} attempts | "
            f"{workers} workers",
            flush=True,
        )
        try:
            train.train_headless(population, remaining)
        finally:
            population.save()

    return population.completed_runs, population.best_fitness


def watch(width):
    checkpoint = EXPERIMENT / str(width) / "best_agent.json"
    saved = train.read_json(checkpoint)
    if saved is None:
        raise SystemExit(f"Run training first to save a {width}-neuron agent.")

    game = train.make_game(render_mode="human")
    try:
        model = train.restore_model(saved["parameters"])
        fitness = train.evaluate(game, model, show_game=True)
        print(f"Width {width} | replay fitness {fitness}")
    finally:
        game.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=1000, help="Total attempts for the 32-neuron population.")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()

    if args.runs < 1 or args.workers < 1:
        parser.error("--runs and --workers must be positive.")

    if args.watch:
        watch(WIDTH)
        return

    starting_point = load_starting_point()
    print(f"Starting champion: {starting_point['champion']['fitness']}", flush=True)

    try:
        completed, best = run_branch(
            starting_point, WIDTH, args.runs, args.workers, args.seed
        )
        print(f"Width {WIDTH} finished | attempts {completed} | best {best}", flush=True)
    except KeyboardInterrupt:
        print("\nTraining paused. Run the same command to resume.", flush=True)


if __name__ == "__main__":
    main()
