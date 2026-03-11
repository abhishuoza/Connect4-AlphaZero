import math
import numpy as np
import torch
from config import Config
from game import Connect4


class MCTSNode:
    """A node in the MCTS search tree.

    Each node stores statistics for the actions (columns) available from it:
      N[a] = visit count for action a
      W[a] = total value accumulated for action a
      Q[a] = mean value = W[a] / N[a]
      P[a] = prior probability from the neural network
    """

    def __init__(self, state: Connect4, parent: "MCTSNode | None" = None,
                 action_taken: int | None = None, prior: float = 0.0):
        self.state = state
        self.parent = parent
        self.action_taken = action_taken
        self.prior = prior

        self.children: dict[int, MCTSNode] = {}
        self.visit_count = 0
        self.value_sum = 0.0

    @property
    def q_value(self) -> float:
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count

    def is_expanded(self) -> bool:
        return len(self.children) > 0

    def select_child(self, c_puct: float) -> tuple[int, "MCTSNode"]:
        """Pick the child that maximizes PUCT.

        PUCT(a) = Q(a) + c_puct * P(a) * sqrt(N_parent) / (1 + N(a))

        Q(a) is exploitation: prefer moves that have led to high values.
        The second term is exploration: prefer moves with high prior
        probability (P) that haven't been visited much (low N).
        """
        best_score = -float("inf")
        best_action = -1
        best_child = None

        sqrt_parent = math.sqrt(self.visit_count)

        for action, child in self.children.items():
            puct = child.q_value + c_puct * child.prior * sqrt_parent / (1 + child.visit_count)
            if puct > best_score:
                best_score = puct
                best_action = action
                best_child = child

        return best_action, best_child

    def expand(self, policy: np.ndarray, valid_moves: np.ndarray) -> None:
        """Create child nodes for each valid action using the network's policy."""
        for action in range(len(policy)):
            if valid_moves[action]:
                child_state = self.state.clone()
                child_state.make_move(action)
                self.children[action] = MCTSNode(
                    state=child_state,
                    parent=self,
                    action_taken=action,
                    prior=policy[action],
                )

    def backpropagate(self, value: float) -> None:
        """Update this node and all ancestors with the evaluation result.

        CRITICAL: the value is negated at each level because what's good
        for one player is bad for the other. If the leaf evaluation says
        "current player is winning by +0.8", then:
          - The parent (who just moved) gets +0.8 (it was their good move)
          - The grandparent gets -0.8 (bad for them)
          - And so on...
        """
        self.visit_count += 1
        self.value_sum += value
        if self.parent is not None:
            self.parent.backpropagate(-value)


class MCTS:
    """Monte Carlo Tree Search guided by a neural network.

    Instead of random rollouts (like vanilla MCTS), we use the neural
    network to evaluate leaf positions and guide the search with its
    policy output. This is the core innovation of AlphaZero.
    """

    def __init__(self, model, config: Config):
        self.model = model
        self.config = config

    @torch.no_grad()
    def search(self, state: Connect4, add_noise: bool = True) -> np.ndarray:
        """Run MCTS from the given state.

        Args:
            state: current game state
            add_noise: if True, add Dirichlet noise to root priors (for self-play exploration)

        Returns:
            pi: move probability distribution of shape (cols,), proportional to visit counts
        """
        root = MCTSNode(state)

        # Expand root with the neural network's policy
        valid_moves = state.get_valid_moves()
        policy, _ = self.model.predict(state.get_canonical_board(), valid_moves)
        root.expand(policy, valid_moves)

        # Add Dirichlet noise to root priors for exploration during self-play
        if add_noise:
            noise = np.random.dirichlet([self.config.dirichlet_alpha] * len(root.children))
            for i, child in enumerate(root.children.values()):
                child.prior = (1 - self.config.dirichlet_epsilon) * child.prior + \
                              self.config.dirichlet_epsilon * noise[i]

        # Run simulations
        for _ in range(self.config.num_simulations):
            node = root

            # SELECT: walk down the tree picking the best child
            while node.is_expanded() and not node.state.is_terminal():
                _, node = node.select_child(self.config.c_puct)

            # EVALUATE the leaf
            if node.state.is_terminal():
                # Game is over — use actual outcome instead of network estimate
                winner = node.state.check_winner()
                if winner is None:
                    value = 0.0  # draw
                else:
                    # Value from the perspective of the node's current player.
                    # If the winner is the current player, value = +1.
                    # But the current player hasn't moved yet — the winner is
                    # the player who just moved (the parent's player), so
                    # the current player lost → value = -1.
                    value = -1.0
            else:
                # EXPAND + EVALUATE: use neural net
                child_valid = node.state.get_valid_moves()
                child_policy, value = self.model.predict(
                    node.state.get_canonical_board(), child_valid
                )
                node.expand(child_policy, child_valid)

            # BACKUP: propagate value up the tree (negated at each level)
            node.backpropagate(value)

        # Build the move probability distribution from root visit counts
        action_probs = np.zeros(self.config.cols)
        for action, child in root.children.items():
            action_probs[action] = child.visit_count

        # Normalize to get a probability distribution
        action_probs /= action_probs.sum()
        return action_probs

