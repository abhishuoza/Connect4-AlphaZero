"""AlphaZero training pipeline for Connect 4.

The training loop (following the original AlphaZero paper, which removed
model gating that was present in AlphaGo Zero):
  1. Self-play: current model plays against itself to generate training data
  2. Train: improve the neural network on the accumulated replay buffer
  3. The trained model becomes the new current model (always accept)
  4. Repeat

Supports resuming from the latest checkpoint via --resume flag.
"""

import argparse
import glob
import os
import torch
from config import Config
from model import Connect4Net
from self_play import run_self_play
from trainer import Trainer
from utils import ReplayBuffer, save_checkpoint, load_checkpoint


def find_latest_checkpoint(checkpoint_dir: str) -> str | None:
    """Find the most recent checkpoint file by iteration number."""
    pattern = os.path.join(checkpoint_dir, "checkpoint_*.pt")
    files = sorted(glob.glob(pattern))
    return files[-1] if files else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true",
                        help="Resume from latest checkpoint")
    args = parser.parse_args()

    config = Config()
    print(f"Using device: {config.device}")
    print(f"Config: {config}")
    print()

    # Initialize model
    model = Connect4Net(config).to(config.device)
    replay_buffer = ReplayBuffer(config.replay_buffer_size)
    start_iteration = 0

    os.makedirs(config.checkpoint_dir, exist_ok=True)

    # Resume from checkpoint if requested
    if args.resume:
        ckpt_path = find_latest_checkpoint(config.checkpoint_dir)
        if ckpt_path:
            checkpoint = load_checkpoint(ckpt_path, model)
            start_iteration = checkpoint["iteration"] + 1
            # Load replay buffer if it exists
            buf_path = os.path.join(config.checkpoint_dir, "replay_buffer.npz")
            if os.path.exists(buf_path):
                replay_buffer.load(buf_path)
            print(f"Resumed from {ckpt_path} (iteration {start_iteration})")
            print(f"  Replay buffer: {len(replay_buffer)} examples")
        else:
            print("No checkpoint found, starting from scratch.")

    for iteration in range(start_iteration, config.num_iterations):
        print(f"\n{'='*60}")
        print(f"  Iteration {iteration + 1}/{config.num_iterations}")
        print(f"{'='*60}")

        # --- 1. Self-Play ---
        print("\n[1/2] Self-play: generating training data...")
        model.eval()
        examples = run_self_play(model, config)
        replay_buffer.push(examples)
        print(f"  Generated {len(examples)} examples "
              f"(buffer size: {len(replay_buffer)})")

        # --- 2. Training ---
        print("\n[2/2] Training neural network...")
        optimizer = torch.optim.Adam(
            model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )
        model.train()
        trainer = Trainer(model, optimizer, config)
        losses = trainer.train(replay_buffer)
        print(f"  Policy loss: {losses['policy_loss']:.4f}")
        print(f"  Value loss:  {losses['value_loss']:.4f}")

        # Save checkpoint + replay buffer
        path = save_checkpoint(model, optimizer, iteration, config.checkpoint_dir)
        replay_buffer.save(os.path.join(config.checkpoint_dir, "replay_buffer.npz"))
        print(f"  Saved checkpoint: {path}")

    print("\n" + "=" * 60)
    print("Training complete!")
    print(f"Checkpoints saved in: {config.checkpoint_dir}/")


if __name__ == "__main__":
    main()
