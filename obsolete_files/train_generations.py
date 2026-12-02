import argparse
import random
from multiprocessing import get_context

import train


GROUP_SIZES = (17, 17, 16)
WORKER_COUNT = 12
STALE_LIMIT = 100
POPULATION_FILE = "generational_population_50.json"
OVERNIGHT_FILE = "overnight_population_50.json"


def load_population():
    saved = train.read_json(POPULATION_FILE)

    if saved is not None:
        groups = []
        for saved_group in saved["groups"]:
            groups.append([
                train.restore_model(parameters) for parameters in saved_group
            ])

        return groups, saved["generation"], saved["group_records"], saved["stale"]

    overnight = train.read_json(OVERNIGHT_FILE)
    if overnight is None:
        raise SystemExit(f"Missing {OVERNIGHT_FILE}. Save your overnight run first.")

    groups = []
    for saved_group, saved_parents in zip(
        overnight["groups"], overnight["parents"], strict=True
    ):
        group = [train.restore_model(parameters) for parameters in saved_group]

        # Make sure the group's strongest saved parent gets a slot.
        if saved_parents:
            elite = max(saved_parents, key=lambda entry: entry["fitness"])
            group[0] = train.restore_model(elite["parameters"])

        groups.append(group)

    return groups, 0, [None] * len(groups), [0] * len(groups)


def breed_group(ranked, size):
    # Round up when the group has an odd number of agents.
    parent_count = (size + 1) // 2
    parents = [model for _, model in ranked[:parent_count]]

    # Keep the winner unchanged.
    next_group = [parents[0]]

    while len(next_group) < size:
        if random.random() < 0.75:
            first, second = random.sample(parents, 2)
        else:
            first = random.choice(parents)
            # Crossing a parent with itself is a copy plus mutation.
            second = first

        next_group.append(train.make_child(first, second))

    return next_group


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--generations",
        type=int,
        default=0,
        help="Additional generations. Zero runs until stopped.",
    )
    args = parser.parse_args()

    if args.generations < 0:
        parser.error("--generations must be zero or positive.")

    groups, generation, group_records, stale = load_population()

    if tuple(len(group) for group in groups) != GROUP_SIZES:
        raise SystemExit("Expected groups of 17, 17, and 16 agents.")

    if any(len(model.hidden_weights) != 16 for group in groups for model in group):
        raise SystemExit("This trainer expects 16 hidden neurons per agent.")

    saved_champion = train.read_json(train.BEST_AGENT_FILE)
    best_fitness = saved_champion["fitness"] if saved_champion else -1
    stop_generation = generation + args.generations

    print(f"50 agents | 12 workers | Starting generation {generation + 1}", flush=True)

    try:
        with get_context("spawn").Pool(WORKER_COUNT) as workers:
            while args.generations == 0 or generation < stop_generation:
                population = [model for group in groups for model in group]
                scores = workers.map(train.score_headless_agent, population, chunksize=1)

                winner_index = scores.index(max(scores))
                if scores[winner_index] > best_fitness:
                    best_fitness = scores[winner_index]
                    train.save_json(
                        train.BEST_AGENT_FILE,
                        {
                            "fitness": best_fitness,
                            "parameters": vars(population[winner_index]),
                        },
                    )
                    print(f"Saved a new best agent: {best_fitness}", flush=True)

                next_groups = []
                group_bests = []
                start = 0

                for index, group in enumerate(groups):
                    end = start + len(group)
                    ranked = sorted(
                        zip(scores[start:end], group),
                        key=lambda entry: entry[0],
                        reverse=True,
                    )
                    start = end

                    group_best = ranked[0][0]
                    group_bests.append(group_best)

                    if group_records[index] is None or group_best > group_records[index]:
                        group_records[index] = group_best
                        stale[index] = 0
                    else:
                        stale[index] += 1

                    if stale[index] >= STALE_LIMIT:
                        next_groups.append([train.MarioNetwork() for _ in group])
                        group_records[index] = None
                        stale[index] = 0
                        print(f"Restarted stagnant Group {index + 1}.", flush=True)
                    else:
                        next_groups.append(breed_group(ranked, len(group)))

                generation += 1
                groups = next_groups
                train.save_json(
                    POPULATION_FILE,
                    {
                        "generation": generation,
                        "groups": [[vars(model) for model in group] for group in groups],
                        "group_records": group_records,
                        "stale": stale,
                    },
                )
                print(
                    f"Generation {generation} | Group bests: {group_bests} | "
                    f"Overall best: {best_fitness}",
                    flush=True,
                )

    except KeyboardInterrupt:
        print("\nStopped. The next run resumes from the last completed generation.")


if __name__ == "__main__":
    main()