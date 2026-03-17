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
    policy_head_filters: int = 32
    value_head_filters: int = 32

    # --- MCTS ---
    num_simulations: int = 400
    c_puct: float = 2.0
    dirichlet_alpha: float = 1.0
    dirichlet_epsilon: float = 0.25

    # --- Self-Play ---
    num_self_play_games: int = 500
    temp_threshold: int = 15
    use_symmetry: bool = True

    # --- Training ---
    batch_size: int = 1024
    learning_rate: float = 0.001
    weight_decay: float = 1e-4
    num_epochs: int = 5
    replay_buffer_size: int = 200_000

    # --- Parallel Self-Play ---
    num_parallel_games: int = 32

    # --- Pipeline ---
    num_iterations: int = 80
    checkpoint_dir: str = "checkpoints"

    # --- Hardware ---
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
