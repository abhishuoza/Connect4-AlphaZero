"""Play against a trained AlphaZero Connect 4 agent in the terminal."""

import sys
import numpy as np
import torch
from config import Config
from game import Connect4
from model import Connect4Net
from mcts import MCTS
from utils import load_checkpoint


def play(checkpoint_path: str):
    config = Config()
    config.num_simulations = 400  # more sims for stronger play against a human

    model = Connect4Net(config).to(config.device)
    load_checkpoint(checkpoint_path, model)
    model.eval()

    game = Connect4(config)
    mcts = MCTS(model, config)

    print("Connect 4 — You are O (player -1), AI is X (player 1)")
    print("Enter column number (0-6) to play.\n")
    print(game)
    print()

    while not game.is_terminal():
        if game.current_player == 1:
            # AI's turn
            pi = mcts.search(game, add_noise=False)
            action = np.argmax(pi)
            print(f"AI plays column {action}")
        else:
            # Human's turn
            valid = game.get_valid_moves()
            while True:
                try:
                    action = int(input("Your move (0-6): "))
                    if 0 <= action < config.cols and valid[action]:
                        break
                    print("Invalid move, try again.")
                except (ValueError, EOFError):
                    print("Enter a number 0-6.")

        game.make_move(action)
        print()
        print(game)
        print()

    winner = game.check_winner()
    if winner == 1:
        print("AI wins!")
    elif winner == -1:
        print("You win!")
    else:
        print("It's a draw!")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python play.py <checkpoint_path>")
        print("Example: python play.py checkpoints/checkpoint_0049.pt")
        sys.exit(1)
    play(sys.argv[1])
