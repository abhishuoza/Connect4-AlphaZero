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

    def select_child(self, c_puct: float) -> tuple[int, "MCTSNode | None"]:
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
            puct = (-child.q_value) + c_puct * child.prior * sqrt_parent / (1 + child.visit_count)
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
          - The leaf gets +0.8 (good for the leaf's current player)
          - The parent gets -0.8 (bad for the parent's current player)
          - The grandparent gets +0.8 (good again)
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

    Supports two modes:
    - search(): single-game, calls model.predict() internally (used by play)
    - select_leaf() / get_action_probs(): decoupled mode for parallel batched
      self-play, where evaluation is done externally in batches
    """

    def __init__(self, model, config: Config):
        self.model = model
        self.config = config

    def _init_root(self, state: Connect4, add_noise: bool) -> MCTSNode:
        """Create and expand root node, optionally adding Dirichlet noise."""
        root = MCTSNode(state)
        valid_moves = state.get_valid_moves()
        policy, _ = self.model.predict(state.get_canonical_board(), valid_moves)
        root.expand(policy, valid_moves)

        if add_noise:
            noise = np.random.dirichlet([self.config.dirichlet_alpha] * len(root.children))
            for i, child in enumerate(root.children.values()):
                child.prior = (1 - self.config.dirichlet_epsilon) * child.prior + \
                              self.config.dirichlet_epsilon * noise[i]
        return root

    @staticmethod
    def select_leaf(root: MCTSNode, c_puct: float) -> tuple[MCTSNode, float | None]:
        """Walk down the tree to find a leaf for evaluation.

        Returns:
            (leaf_node, terminal_value)
            If terminal_value is not None, the leaf is a terminal state
            and no neural net evaluation is needed.
        """
        node = root
        while node.is_expanded() and not node.state.is_terminal():
            _, node = node.select_child(c_puct)

        if node.state.is_terminal():
            winner = node.state.check_winner()
            value = 0.0 if winner is None else -1.0
            return node, value

        return node, None

    @staticmethod
    def get_action_probs(root: MCTSNode, num_cols: int) -> np.ndarray:
        """Extract move probability distribution from root visit counts."""
        action_probs = np.zeros(num_cols)
        for action, child in root.children.items():
            action_probs[action] = child.visit_count
        total = action_probs.sum()
        if total > 0:
            action_probs /= total
        return action_probs

    @torch.no_grad()
    def search(self, state: Connect4, add_noise: bool = True) -> np.ndarray:
        """Run MCTS from the given state (single-game mode).

        Args:
            state: current game state
            add_noise: if True, add Dirichlet noise to root priors

        Returns:
            pi: move probability distribution of shape (cols,)
        """
        root = self._init_root(state, add_noise)

        for _ in range(self.config.num_simulations):
            leaf, terminal_value = self.select_leaf(root, self.config.c_puct)

            if terminal_value is not None:
                leaf.backpropagate(terminal_value)
            else:
                child_valid = leaf.state.get_valid_moves()
                child_policy, value = self.model.predict(
                    leaf.state.get_canonical_board(), child_valid
                )
                leaf.expand(child_policy, child_valid)
                leaf.backpropagate(value)

        return self.get_action_probs(root, self.config.cols)

