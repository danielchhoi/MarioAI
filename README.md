# Mario AI

A neuroevolution agent that learns to play Super Mario Bros. with a genetic algorithm and a PyTorch network. The best agent clears World 1-1, and I'm working on 1-2 now.

![Mario AI clearing 1-1](demo.gif)

## Inputs

The agent doesn't use pixels. Every frame I read the NES RAM (inspect_mario.py) and build a 13x13 tile grid centered on Mario: 0 empty, 1 solid, -1 enemy, 2 Mario. That's 169 values. Two more get added: frames since Mario last made progress, and whether A was held last frame. That gives 171 inputs.

## Network

model.py: 171 → 16 (ReLU) → 8. The outputs are the 7 SIMPLE_MOVEMENT actions plus a re-jump action. No gradient training. The weights only change through evolution.

## Genetic algorithm

- **Fitness:** max x-distance reached. Clearing the level multiplies the score by 3, with a bonus for finishing faster. A run ends on death, 120 frames with no progress or 2,000 frames.
- **Elitism:** the best agent is copied into the next generation unchanged, so the population never regresses.
- **Selection:** the top half of the ranked population are the parents.
- **Crossover:** uniform, 50% per weight from each parent (75% of the time two different parents, otherwise one parent cloned).
- **Mutation:** each weight has a 5% chance of a ±0.1 change.

For 1-1 I trained 50 agents split into **3 isolated breeding pools** (17/17/16). Each pool bred on its own with its own elite, which kept the genetic variation up so the whole population couldn't converge on one strategy. If a pool went 100 generations without beating its record, I reset it to random networks. That run went over 13,000 generations (obsolete_files/train_generations.py).

main.py is the current trainer. It runs one population, and for 1-2 it seeds that population with the agents from the 1-1 pools.

## Getting unstuck

Early agents would run into a pipe and hold right forever. I fixed it in two steps:

1. **Stall input.** The network gets frames-without-progress as an input, so it can tell when its current action isn't working.
2. **Re-jump action.** In Mario you can't jump again while A is held. You have to release it and press again, which the original 7 actions couldn't do. The 8th output releases A for one frame and then repeats the previous buttons.

Older checkpoints still load. Missing input and output weights get padded with zeros.

## Results

| Level | Status | Checkpoint |
|---|---|---|
| 1-1 | Cleared | best_agent.json |
| 1-2 | In progress, partway through the level | best_agent_1_2.json |

## Run it

```bash
pip install -r requirements.txt

python main.py --replay 1-1                 # watch the best agent
python main.py --generations 10             # train headless
python main.py --watch --generations 10     # train and watch up to 50 agents at once
python main.py --level 1-2 --generations 10
```

Checkpoints are written atomically (temp file, then replace), so training can be stopped any time and resumes from the last generation. Q or Esc closes the window.

## Files

- main.py: trainer, GA, replay
- model.py: network
- inspect_mario.py: RAM → tile grid
- obsolete_files/: earlier trainers, including the 3-pool version
- practice/: perceptron from scratch and PyTorch basics

Python · PyTorch · [gym-super-mario-bros](https://github.com/Kautenja/gym-super-mario-bros) · nes-py · OpenCV
