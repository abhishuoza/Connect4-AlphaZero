"""AlphaZero training pipeline for Connect 4.

The training loop:
  1. Self-play: best model plays against itself (with MCTS) to generate training data
  2. Train: improve the neural network on the accumulated replay buffer
  3. Evaluate: pit the new model against the current best in an arena
  4. If the new model wins enough (>55%), it becomes the new best
  5. Repeat

This is fundamentally different from model-free RL:
  - No environment reward signal driving learning directly
  - Instead, the network learns from MCTS (a planning algorithm that uses
    the network itself), creating a self-improving loop
  - The "reward" is implicit: winning the game gives outcome +1/-1,
    which trains the value head, which improves MCTS, which improves
    the policy targets, which improves the policy head
"""

import copy
import os
import torch
from config import Config
from model import Connect4Net
from self_play import run_self_play
from trainer import Trainer
from arena import Arena
from utils import ReplayBuffer, save_checkpoint


def main():
    config = Config()
    print(f"Using device: {config.device}")
    print(f"Config: {config}")
    print()

    # Initialize model and optimizer
    model = Connect4Net(config).to(config.device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )

    # The "best model" starts as the initial random network
    best_model = copy.deepcopy(model)

    replay_buffer = ReplayBuffer(config.replay_buffer_size)

    os.makedirs(config.checkpoint_dir, exist_ok=True)

    for iteration in range(config.num_iterations):
        print(f"\n{'='*60}")
        print(f"  Iteration {iteration + 1}/{config.num_iterations}")
        print(f"{'='*60}")

        # --- 1. Self-Play ---
        print("\n[1/3] Self-play: generating training data...")
        best_model.eval()
        examples = run_self_play(best_model, config)
        replay_buffer.push(examples)
        print(f"  Generated {len(examples)} examples "
              f"(buffer size: {len(replay_buffer)})")

        # --- 2. Training ---
        print("\n[2/3] Training neural network...")
        model.load_state_dict(best_model.state_dict())  # start from best
        model.train()
        trainer = Trainer(model, optimizer, config)
        losses = trainer.train(replay_buffer)
        print(f"  Policy loss: {losses['policy_loss']:.4f}")
        print(f"  Value loss:  {losses['value_loss']:.4f}")

        # --- 3. Arena Evaluation ---
        print("\n[3/3] Arena: new model vs best model...")
        model.eval()
        arena = Arena(config)
        new_wins, old_wins, draws = arena.compare(model, best_model, config.arena_games)

        total_decisive = new_wins + old_wins
        win_rate = new_wins / total_decisive if total_decisive > 0 else 0.5

        print(f"  New wins: {new_wins}, Old wins: {old_wins}, Draws: {draws}")
        print(f"  Win rate: {win_rate:.1%} (threshold: {config.win_threshold:.0%})")

        if win_rate > config.win_threshold:
            print("  >> NEW MODEL ACCEPTED <<")
            best_model = copy.deepcopy(model)
            path = save_checkpoint(best_model, optimizer, iteration, config.checkpoint_dir)
            print(f"  Saved checkpoint: {path}")
        else:
            print("  >> New model rejected, keeping previous best <<")

    print("\n" + "=" * 60)
    print("Training complete!")
    print(f"Checkpoints saved in: {config.checkpoint_dir}/")


if __name__ == "__main__":
    main()
