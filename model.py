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
        self.policy_head = nn.Sequential(
            nn.Conv2d(nf, 2, 1, bias=False),
            nn.BatchNorm2d(2),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(2 * rows * cols, cols),
        )

        # Value head: conv 1x1 → flatten → linear → relu → linear → tanh
        self.value_head = nn.Sequential(
            nn.Conv2d(nf, 1, 1, bias=False),
            nn.BatchNorm2d(1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(rows * cols, 64),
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
