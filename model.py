import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import Config


class ResidualBlock(nn.Module):
    """Standard residual block: conv-bn-relu-conv-bn + skip connection."""

    def __init__(self, num_filters: int):
        super().__init__()
        self.conv1 = nn.Conv2d(num_filters, num_filters, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(num_filters)
        self.conv2 = nn.Conv2d(num_filters, num_filters, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(num_filters)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = F.relu(out + residual)
        return out


class Connect4Net(nn.Module):
    """ResNet with dual policy + value heads for AlphaZero.

    Input:  (batch, 3, 6, 7) canonical board encoding
    Output: policy logits (batch, 7), value (batch, 1)
    """

    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        nf = config.num_filters
        rows, cols = config.rows, config.cols

        # Initial convolution
        self.conv_block = nn.Sequential(
            nn.Conv2d(3, nf, 3, padding=1, bias=False),
            nn.BatchNorm2d(nf),
            nn.ReLU(),
        )

        # Residual tower
        self.res_blocks = nn.Sequential(
            *[ResidualBlock(nf) for _ in range(config.num_res_blocks)]
        )

        # Policy head: conv 1x1 → flatten → linear → 7 move logits
        pf = config.policy_head_filters
        self.policy_head = nn.Sequential(
            nn.Conv2d(nf, pf, 1, bias=False),
            nn.BatchNorm2d(pf),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(pf * rows * cols, cols),
        )

        # Value head: conv 1x1 → flatten → linear → relu → linear → tanh
        vf = config.value_head_filters
        self.value_head = nn.Sequential(
            nn.Conv2d(nf, vf, 1, bias=False),
            nn.BatchNorm2d(vf),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(vf * rows * cols, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass. Returns (policy_logits, value)."""
        x = self.conv_block(x)
        x = self.res_blocks(x)
        policy_logits = self.policy_head(x)  # (batch, 7)
        value = self.value_head(x)           # (batch, 1)
        return policy_logits, value

    @torch.no_grad()
    def predict(self, canonical_board: np.ndarray, valid_moves: np.ndarray) -> tuple[np.ndarray, float]:
        """Single-board inference for MCTS.

        Args:
            canonical_board: (3, 6, 7) float32 numpy array
            valid_moves: (7,) binary mask of legal columns

        Returns:
            probs: (7,) move probability distribution (0 for invalid moves)
            value: scalar float in [-1, 1]
        """
        self.eval()
        board_tensor = torch.from_numpy(canonical_board).unsqueeze(0).to(
            next(self.parameters()).device
        )
        policy_logits, value = self(board_tensor)

        # Mask invalid moves to -inf so softmax gives them 0 probability
        policy_logits = policy_logits.squeeze(0)
        mask = torch.from_numpy(valid_moves).bool().to(policy_logits.device)
        policy_logits[~mask] = float("-inf")
        probs = F.softmax(policy_logits, dim=0).cpu().numpy()

        return probs, value.item()

    @torch.no_grad()
    def predict_batch(self, boards: np.ndarray, valid_moves_list: np.ndarray
                      ) -> tuple[np.ndarray, np.ndarray]:
        """Batched inference for parallel MCTS.

        Args:
            boards: (N, 3, 6, 7) float32 numpy array
            valid_moves_list: (N, 7) binary masks

        Returns:
            all_probs: (N, 7) move probabilities per board
            all_values: (N,) scalar values
        """
        self.eval()
        device = next(self.parameters()).device
        boards_t = torch.from_numpy(boards).to(device)
        policy_logits, values = self(boards_t)

        # Mask invalid moves per board
        mask = torch.from_numpy(valid_moves_list).bool().to(device)
        policy_logits[~mask] = float("-inf")
        all_probs = F.softmax(policy_logits, dim=1).cpu().numpy()
        all_values = values.squeeze(1).cpu().numpy()

        return all_probs, all_values
