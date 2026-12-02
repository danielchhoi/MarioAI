import cv2
import gym_super_mario_bros
from nes_py.wrappers import JoypadSpace

import train


def main():
    saved = train.read_json(train.BEST_AGENT_FILE)
    if saved is None:
        raise SystemExit("Could not find best_agent.json.")

    print("Loaded agent with fitness:", saved["fitness"])
    level = input("Which level? Enter 1-1 or 1-2: ").strip()
    if level not in ("1-1", "1-2"):
        raise SystemExit("Enter 1-1 or 1-2.")

    model = train.restore_model(saved["parameters"])
    game = gym_super_mario_bros.make(
        f"SuperMarioBros-{level}-v0",
        render_mode="rgb_array",
    )
    game = JoypadSpace(game, train.SIMPLE_MOVEMENT)

    try:
        episode = train.Episode(game, model)

        while True:
            fitness = episode.step()

            frame = game.render()
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            frame = cv2.resize(frame, None, fx=2, fy=2,
                               interpolation=cv2.INTER_NEAREST)
            cv2.imshow("Mario AI Replay", frame)
            key = cv2.waitKey(16) & 0xFF

            if fitness is not None:
                print("Replay fitness:", fitness)
                break

            if key in (ord("q"), 27):
                print("Replay stopped.")
                break
    finally:
        game.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()