import argparse
import random
from copy import deepcopy
from functools import partial

import train


WALL_GROUP = 0  # Group 1
PRACTICE_STARTS = (2300, 2340, 2370)

practice_game = None
practice_starts = []


def make_small_child(parent):
    child = deepcopy(parent)

    # Each row is a list of weights or biases we can change.
    rows = child.hidden_weights + child.output_weights
    rows += [child.hidden_biases, child.output_biases]

    positions = []
    for row in rows:
        for index in range(len(row)):
            positions.append((row, index))

    mutation_count = random.randint(1, 5)
    for row, index in random.sample(positions, mutation_count):
        row[index] += random.uniform(-0.1, 0.1)

    return child


def prepare_practice(champion_parameters):
    global practice_game, practice_starts

    practice_game = train.make_game()
    champion = train.restore_model(champion_parameters)
    episode = train.Episode(practice_game, champion)

    for target_x in PRACTICE_STARTS:
        while episode.farthest_x < target_x:
            if episode.step() is not None:
                raise RuntimeError(f"The saved champion stopped before x={target_x}.")

        state = practice_game.unwrapped.dump_state()
        history = (
            episode.frame,
            episode.start_x,
            episode.farthest_x,
            episode.stall_frames,
            episode.previous_action,
            episode.queued_jump,
        )
        practice_starts.append((state, history))


def score_practice(model, full_fitness, champion_parameters):
    # Skip the drills for agents that didn't reach the area from spawn.
    if full_fitness < 2330:
        return 0, 0

    if practice_game is None:
        prepare_practice(champion_parameters)

    distances = []
    for state, history in practice_starts:
        episode = train.Episode(practice_game, model)
        practice_game.unwrapped.load_state(state)

        (
            episode.frame,
            episode.start_x,
            episode.farthest_x,
            episode.stall_frames,
            episode.previous_action,
            episode.queued_jump,
        ) = history

        while episode.step() is None:
            pass

        distances.append(episode.farthest_x - episode.start_x)

    return min(distances), sum(distances)


def score_wall_agent(model, champion_parameters):
    full_fitness = train.score_headless_agent(model)
    drill_score = score_practice(model, full_fitness, champion_parameters)
    return full_fitness, drill_score


class OvernightPopulation(train.TrainingPopulation):
    def __init__(self, champion_parameters):
        super().__init__()
        self.champion_parameters = champion_parameters
        self.practice_scores = {}

        # Grade the saved parents too, so new children compete fairly.
        for fitness, model in self.parents[WALL_GROUP]:
            self.practice_scores[id(model)] = score_practice(
                model, fitness, champion_parameters
            )

    def finish_run(self, slot, result):
        group_index, index = self.slots[slot]

        if group_index != WALL_GROUP:
            super().finish_run(slot, result)
            return

        fitness, drill_score = result
        group = self.groups[group_index]
        model = group[index]
        parent_pool = self.parents[group_index]

        if fitness > self.best_fitness:
            train.save_json(
                train.BEST_AGENT_FILE,
                {"fitness": fitness, "parameters": vars(model)},
            )
            self.best_fitness = fitness
            print(f"Saved a new best agent: {fitness:.2f}", flush=True)

        self.practice_scores[id(model)] = drill_score
        parent_pool.insert(0, (fitness, model))

        def rank_parent(entry):
            full_fitness, parent = entry
            return full_fitness, self.practice_scores[id(parent)]

        parent_pool.sort(key=rank_parent, reverse=True)
        del parent_pool[train.GROUP_SIZES[group_index]:]

        self.practice_scores = {
            id(parent): self.practice_scores[id(parent)]
            for _, parent in parent_pool
        }

        scores = [score for score, _ in parent_pool]
        models = [parent for _, parent in parent_pool]
        parent = random.choices(models, weights=[score + 1 for score in scores])[0]
        group[index] = make_small_child(parent)

        self.completed_runs += 1

        if self.completed_runs % train.SAVE_INTERVAL == 0:
            self.save()
            group_bests = [pool[0][0] if pool else None for pool in self.parents]
            wall_best = self.practice_scores[id(parent_pool[0][1])]
            print(
                f"Completed runs: {self.completed_runs} | "
                f"Group bests: {group_bests} | "
                f"Group 1 worst practice distance: {wall_best[0]}",
                flush=True,
            )


def submit_slot(pool, results, population, slot):
    group_index, _ = population.slots[slot]
    model = population.model_at(slot)

    if group_index == WALL_GROUP:
        scorer = score_wall_agent
        arguments = (model, population.champion_parameters)
    else:
        scorer = train.score_headless_agent
        arguments = (model,)

    pool.apply_async(
        scorer,
        arguments,
        callback=partial(train.report_result, results, slot),
        error_callback=partial(train.report_worker_error, results, slot),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--runs", type=int, default=0,
        help="Additional attempts. Zero runs until stopped.",
    )
    args = parser.parse_args()

    if args.runs < 0:
        parser.error("--runs must be zero or a positive integer.")

    train.GROUP_SIZES = (17, 17, 16)
    train.WORKER_COUNT = 12
    train.LEGACY_POPULATION_FILE = "steady_state_population.json"
    train.POPULATION_FILE = "overnight_population_50.json"
    train.submit_slot = submit_slot

    saved = train.read_json(train.BEST_AGENT_FILE)
    if saved is None:
        raise SystemExit("Missing best_agent.json.")

    parameters = saved["parameters"]
    if len(parameters["hidden_weights"]) != 16:
        raise SystemExit("This trainer expects a 16-neuron champion.")

    population = OvernightPopulation(parameters)
    print(
        f"50 agents | 12 workers | Resuming at {population.completed_runs} attempts",
        flush=True,
    )

    try:
        train.train_headless(population, args.runs)
    except KeyboardInterrupt:
        print("\nTraining stopped.", flush=True)
    finally:
        population.save()
        if practice_game is not None:
            practice_game.close()
        print(f"Population saved after {population.completed_runs} attempts.")


if __name__ == "__main__":
    main()