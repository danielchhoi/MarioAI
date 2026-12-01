import json
import gym_super_mario_bros
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from nes_py.wrappers import JoypadSpace
from train import evaluate
from model import MarioNetwork

with open("best_agent.json") as file:
    saved = json.load(file)

model = MarioNetwork()
parameters = saved["parameters"]
model.load_parameters(saved["parameters"])

print("Loaded agent with fitness:", saved["fitness"])

level = input("Which level? Enter 1-1 or 1-2: ")
game_name = f"SuperMarioBros-{level}-v0"

game = gym_super_mario_bros.make(game_name, render_mode="human")
game = JoypadSpace(game, SIMPLE_MOVEMENT)

try:
    fitness = evaluate(game, model, show_game=True)
    print("Replay fitness:", fitness)
finally:
    game.close()