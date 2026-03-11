import numpy as np
from tqdm import tqdm
from config import Config
from game import Connect4
from mcts import MCTS


class Arena:
    """Pit two models against each other to compare strength.

    Each model plays half the games as player 1 and half as player 2,
    to account for Connect 4's first-player advantage.
    Uses MCTS with temperature=0 (deterministic best play) and no
    Dirichlet noise for a fair, deterministic comparison.
    """

    def __init__(self, config: Config):
        self.config = config

    def play_game(self, model1, model2, model1_starts: bool = True) -> int:
        """Play one game. Returns +1 if model1 wins, -1 if model2 wins, 0 for draw."""
        game = Connect4(self.config)
        mcts1 = MCTS(model1, self.config)
        mcts2 = MCTS(model2, self.config)

        # Assign which model plays which color
        if model1_starts:
            models = {1: mcts1, -1: mcts2}
        else:
            models = {1: mcts2, -1: mcts1}

        while not game.is_terminal():
            current_mcts = models[game.current_player]
            # Temperature=0: always pick the best move. No exploration noise.
            pi = current_mcts.search(game, add_noise=False)
            action = np.argmax(pi)
            game.make_move(action)

        winner = game.check_winner()
        if winner is None:
            return 0  # draw

        # Map game winner back to model1/model2
        if model1_starts:
            return 1 if winner == 1 else -1
        else:
            return 1 if winner == -1 else -1

    def compare(self, new_model, old_model, num_games: int) -> tuple[int, int, int]:
        """Compare two models over num_games.

        Returns (new_wins, old_wins, draws).
        """
        new_wins = 0
        old_wins = 0
        draws = 0

        half = num_games // 2

        for i in tqdm(range(num_games), desc="Arena"):
            # First half: new model starts. Second half: old model starts.
            new_starts = i < half
            result = self.play_game(new_model, old_model, model1_starts=new_starts)

            if result == 1:
                new_wins += 1
            elif result == -1:
                old_wins += 1
            else:
                draws += 1

        return new_wins, old_wins, draws
