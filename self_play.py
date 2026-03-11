import numpy as np
from tqdm import tqdm
from config import Config
from game import Connect4
from mcts import MCTS


def execute_self_play_game(
    model, config: Config
) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Play one complete self-play game.

    The model plays against itself using MCTS. Each position is recorded
    along with the MCTS policy. After the game ends, we retroactively
    label each position with the outcome from that player's perspective.

    Returns:
        List of (canonical_board, mcts_policy, outcome) tuples.
        outcome is +1 if the position's player won, -1 if lost, 0 for draw.
    """
    game = Connect4(config)
    mcts = MCTS(model, config)
    memory = []  # (canonical_board, pi, current_player)
    move_count = 0

    while not game.is_terminal():
        # Get MCTS move probabilities
        pi = mcts.search(game, add_noise=True)

        # Store training example (outcome unknown yet)
        memory.append((game.get_canonical_board(), pi, game.current_player))

        # Sample or pick the best move based on temperature
        if move_count < config.temp_threshold:
            # Temperature = 1: sample proportionally to visit counts
            # This adds diversity to self-play games, especially in openings
            action = np.random.choice(len(pi), p=pi)
        else:
            # Temperature → 0: always pick the most-visited move
            # Late-game play should be as strong as possible
            action = np.argmax(pi)

        game.make_move(action)
        move_count += 1

    # Determine game outcome
    winner = game.check_winner()

    # Build training examples with the correct outcome labels
    examples = []
    for board, pi, player in memory:
        if winner is None:
            outcome = 0.0  # draw
        elif winner == player:
            outcome = 1.0  # this player won
        else:
            outcome = -1.0  # this player lost
        examples.append((board, pi, outcome))

    return examples


def run_self_play(
    model, config: Config
) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Run multiple self-play games and collect all training examples."""
    all_examples = []

    for _ in tqdm(range(config.num_self_play_games), desc="Self-play"):
        examples = execute_self_play_game(model, config)
        all_examples.extend(examples)

    return all_examples
