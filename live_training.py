import cv2
import gym_super_mario_bros
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from nes_py.wrappers import JoypadSpace

from model import MarioNetwork
from train import choose_action

agent_count = 10
games = []
models = []
finished = [False] * agent_count

try:
    # Give each agent its own copy of the game and its own network.
    for _ in range(agent_count):
        game = gym_super_mario_bros.make(
            "SuperMarioBros-1-1-v0",
            render_mode="rgb_array",
        )
        game = JoypadSpace(game, SIMPLE_MOVEMENT)
        games.append(game)
        game.reset()

        models.append(MarioNetwork())

    for frame in range(1, 121):
        # Give every active agent one turn.
        for agent_index in range(agent_count):
            if finished[agent_index]:
                continue

            game = games[agent_index]
            model = models[agent_index]

            action = choose_action(game, model)
            step_result = game.step(action)
            step_info = step_result[-1]

            if step_info["death"] or step_info["flag_get"]:
                finished[agent_index] = True

            if frame % 30 == 0:
                print(
                    "Frame", frame,
                    "| Agent", agent_index + 1,
                    "| x:", step_info["x_pos"],
                )

        # Get a picture from each game after the agents have moved.
        views = []
        for game in games:
            views.append(game.render())

        # Make two rows of five game screens.
        top_row = cv2.hconcat(views[:5])
        bottom_row = cv2.hconcat(views[5:])
        combined_view = cv2.vconcat([top_row, bottom_row])

        display_view = cv2.cvtColor(combined_view, cv2.COLOR_RGB2BGR)
        cv2.imshow("Ten Mario Agents", display_view)
        cv2.waitKey(16)

finally:
    for game in games:
        game.close()

    cv2.destroyAllWindows()