import os
import random
from collections import deque
import numpy as np
import torch


class ReplayBuffer:
    """Fixed-size buffer of (board, policy, value) training examples.

    Uses a deque so the oldest examples are automatically evicted when
    the buffer is full. This means the network always trains on a mix
    of recent and slightly older data, which stabilizes training.
    """

    def __init__(self, max_size: int):
        self.buffer = deque(maxlen=max_size)

    def push(self, examples: list[tuple[np.ndarray, np.ndarray, float]]) -> None:
        """Add a batch of (board, policy, value) examples."""
        self.buffer.extend(examples)

    def sample(self, batch_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample a random batch. Returns (boards, policies, values) as numpy arrays."""
        batch = random.sample(self.buffer, min(batch_size, len(self.buffer)))
        boards, policies, values = zip(*batch)
        return (
            np.array(boards, dtype=np.float32),
            np.array(policies, dtype=np.float32),
            np.array(values, dtype=np.float32).reshape(-1, 1),
        )

    def __len__(self) -> int:
        return len(self.buffer)

    def save(self, path: str) -> None:
        data = list(self.buffer)
        np.savez_compressed(
            path,
            boards=np.array([x[0] for x in data]),
            policies=np.array([x[1] for x in data]),
            values=np.array([x[2] for x in data]),
        )

    def load(self, path: str) -> None:
        data = np.load(path)
        for b, p, v in zip(data["boards"], data["policies"], data["values"]):
            self.buffer.append((b, p, float(v)))


def save_checkpoint(model: torch.nn.Module, optimizer: torch.optim.Optimizer,
                    iteration: int, checkpoint_dir: str) -> str:
    """Save model and optimizer state. Returns the checkpoint path."""
    os.makedirs(checkpoint_dir, exist_ok=True)
    path = os.path.join(checkpoint_dir, f"checkpoint_{iteration:04d}.pt")
    torch.save({
        "iteration": iteration,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }, path)
    return path


def load_checkpoint(path: str, model: torch.nn.Module,
                    optimizer: torch.optim.Optimizer | None = None) -> dict:
    """Load a checkpoint. Returns the checkpoint dict."""
    checkpoint = torch.load(path, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint
