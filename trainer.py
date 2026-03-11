import torch
import torch.nn.functional as F
from config import Config
from utils import ReplayBuffer


class Trainer:
    """Trains the neural network on self-play data.

    Loss = MSE(predicted_value, actual_outcome) + CrossEntropy(predicted_policy, MCTS_policy)

    The policy loss teaches the network to mimic MCTS's move selection.
    The value loss teaches it to predict game outcomes. Together, they
    create the self-improvement loop: better network → better MCTS →
    better training data → better network.
    """

    def __init__(self, model: torch.nn.Module, optimizer: torch.optim.Optimizer,
                 config: Config):
        self.model = model
        self.optimizer = optimizer
        self.config = config

    def train(self, replay_buffer: ReplayBuffer) -> dict:
        """Train for config.num_epochs over the replay buffer.

        Returns dict with average losses for logging.
        """
        self.model.train()
        total_policy_loss = 0.0
        total_value_loss = 0.0
        num_batches = 0

        for epoch in range(self.config.num_epochs):
            # Shuffle through the entire buffer in batches
            num_batches_per_epoch = max(1, len(replay_buffer) // self.config.batch_size)

            for _ in range(num_batches_per_epoch):
                boards, target_pis, target_vs = replay_buffer.sample(self.config.batch_size)

                # Move to device
                boards_t = torch.from_numpy(boards).to(self.config.device)
                target_pis_t = torch.from_numpy(target_pis).to(self.config.device)
                target_vs_t = torch.from_numpy(target_vs).to(self.config.device)

                # Forward pass
                policy_logits, pred_values = self.model(boards_t)

                # Policy loss: cross-entropy with MCTS policy
                # We use -sum(target * log_softmax(pred)) which is the standard
                # cross-entropy between two distributions
                log_probs = F.log_softmax(policy_logits, dim=1)
                policy_loss = -torch.mean(torch.sum(target_pis_t * log_probs, dim=1))

                # Value loss: mean squared error
                value_loss = F.mse_loss(pred_values, target_vs_t)

                # Total loss (L2 regularization is handled by weight_decay in optimizer)
                loss = policy_loss + value_loss

                # Backward pass
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                num_batches += 1

        return {
            "policy_loss": total_policy_loss / max(1, num_batches),
            "value_loss": total_value_loss / max(1, num_batches),
            "total_loss": (total_policy_loss + total_value_loss) / max(1, num_batches),
        }
