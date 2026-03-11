from dataclasses import dataclass
import torch


@dataclass
class Config:
    # --- Game ---
    rows: int = 6
    cols: int = 7
    win_length: int = 4

    # --- Neural Net ---
    num_res_blocks: int = 5
    num_filters: int = 128

    # --- MCTS ---
    num_simulations: int = 200
    c_puct: float = 1.5
    dirichlet_alpha: float = 1.0
    dirichlet_epsilon: float = 0.25

    # --- Self-Play ---
    num_self_play_games: int = 100
    temp_threshold: int = 15

    # --- Training ---
    batch_size: int = 256
    learning_rate: float = 0.001
    weight_decay: float = 1e-4
    num_epochs: int = 10
    replay_buffer_size: int = 50_000

    # --- Pipeline ---
    num_iterations: int = 50
    arena_games: int = 40
    win_threshold: float = 0.55
    checkpoint_dir: str = "checkpoints"

    # --- Hardware ---
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
