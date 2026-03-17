import numpy as np
from tqdm import tqdm
from config import Config
from game import Connect4
from mcts import MCTS, MCTSNode


def execute_self_play_game(
    model, config: Config
) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Play one complete self-play game (single-game mode, used as fallback)."""
    game = Connect4(config)
    mcts = MCTS(model, config)
    memory = []
    move_count = 0

    while not game.is_terminal():
        pi = mcts.search(game, add_noise=True)
        memory.append((game.get_canonical_board(), pi, game.current_player))

        if move_count < config.temp_threshold:
            action = np.random.choice(len(pi), p=pi)
        else:
            action = np.argmax(pi)

        game.make_move(action)
        move_count += 1

    winner = game.check_winner()
    examples = []
    for board, pi, player in memory:
        if winner is None:
            outcome = 0.0
        elif winner == player:
            outcome = 1.0
        else:
            outcome = -1.0
        examples.append((board, pi, outcome))
        if config.use_symmetry:
            examples.append((board[:, :, ::-1].copy(), pi[::-1].copy(), outcome))

    return examples


def run_self_play_parallel(
    model, config: Config
) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Run self-play with batched neural net inference across parallel games.

    Instead of playing one game at a time (each MCTS simulation = one GPU call
    with batch size 1), we run N games simultaneously. At each MCTS simulation
    step, we collect all N leaf positions and evaluate them in a single batched
    GPU call. This is ~N times more GPU-efficient.
    """
    N = config.num_parallel_games
    all_examples = []
    games_completed = 0

    pbar = tqdm(total=config.num_self_play_games, desc="Self-play")

    while games_completed < config.num_self_play_games:
        # How many games to run in this batch
        batch_n = min(N, config.num_self_play_games - games_completed)

        examples = _play_parallel_batch(model, config, batch_n)
        all_examples.extend(examples)
        games_completed += batch_n
        pbar.update(batch_n)

    pbar.close()
    return all_examples


def _play_parallel_batch(
    model, config: Config, num_games: int
) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Play num_games simultaneously with batched MCTS inference.

    All games share the same model and run their MCTS simulations in lockstep:
    1. Each game selects a leaf in its own tree (pure CPU, fast)
    2. All leaves are batched into one GPU forward pass
    3. Each game expands its leaf and backpropagates

    This keeps the GPU busy with larger batches instead of one board at a time.
    """
    mcts = MCTS(model, config)

    # Initialize all games
    games = [Connect4(config) for _ in range(num_games)]
    memories = [[] for _ in range(num_games)]  # per-game (board, pi, player)
    move_counts = [0] * num_games
    active = [True] * num_games

    while any(active):
        # --- For each active game, initialize a new MCTS root ---
        roots = [None] * num_games
        for i in range(num_games):
            if active[i]:
                roots[i] = mcts._init_root(games[i], add_noise=True)

        # --- Run all MCTS simulations with batched evaluation ---
        for _ in range(config.num_simulations):
            # Phase 1: SELECT leaves across all active games (CPU)
            leaves = []
            leaf_indices = []  # which game each leaf belongs to
            terminal_leaves = []  # (game_idx, leaf, value)

            for i in range(num_games):
                if not active[i]:
                    continue
                leaf, terminal_value = MCTS.select_leaf(roots[i], config.c_puct)
                if terminal_value is not None:
                    terminal_leaves.append((i, leaf, terminal_value))
                else:
                    leaves.append(leaf)
                    leaf_indices.append(i)

            # Phase 2: EVALUATE all non-terminal leaves in one GPU batch
            if leaves:
                boards = np.stack([l.state.get_canonical_board() for l in leaves])
                valids = np.stack([l.state.get_valid_moves().astype(np.float32) for l in leaves])
                policies, values = model.predict_batch(boards, valids)

                for j, leaf in enumerate(leaves):
                    leaf.expand(policies[j], valids[j].astype(np.int8))
                    leaf.backpropagate(values[j])

            # Phase 3: BACKUP terminal leaves
            for _, leaf, value in terminal_leaves:
                leaf.backpropagate(value)

        # --- Extract MCTS policies and make moves ---
        for i in range(num_games):
            if not active[i]:
                continue

            pi = MCTS.get_action_probs(roots[i], config.cols)
            memories[i].append((
                games[i].get_canonical_board(),
                pi,
                games[i].current_player,
            ))

            if move_counts[i] < config.temp_threshold:
                action = np.random.choice(len(pi), p=pi)
            else:
                action = np.argmax(pi)

            games[i].make_move(action)
            move_counts[i] += 1

            if games[i].is_terminal():
                active[i] = False

    # --- Build training examples with outcome labels ---
    all_examples = []
    for i in range(num_games):
        winner = games[i].check_winner()
        for board, pi, player in memories[i]:
            if winner is None:
                outcome = 0.0
            elif winner == player:
                outcome = 1.0
            else:
                outcome = -1.0
            all_examples.append((board, pi, outcome))
            # Horizontal flip: Connect 4 is symmetric about center column
            if config.use_symmetry:
                all_examples.append((board[:, :, ::-1].copy(), pi[::-1].copy(), outcome))

    return all_examples


def run_self_play(
    model, config: Config
) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Run self-play — uses parallel batched mode if num_parallel_games > 1."""
    if config.num_parallel_games > 1:
        return run_self_play_parallel(model, config)

    all_examples = []
    for _ in tqdm(range(config.num_self_play_games), desc="Self-play"):
        examples = execute_self_play_game(model, config)
        all_examples.extend(examples)
    return all_examples
