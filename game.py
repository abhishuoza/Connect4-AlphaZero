import numpy as np
from config import Config


class Connect4:
    """Connect 4 game environment.

    Board is stored as a (6, 7) numpy array:
      0 = empty, 1 = player 1, -1 = player 2

    Canonical encoding for the neural net is a (3, 6, 7) float32 tensor:
      Plane 0: current player's pieces
      Plane 1: opponent's pieces
      Plane 2: all 1s if current player is player 1, all 0s if player -1
    This way the network always sees "my pieces vs their pieces" regardless
    of which side it's playing.
    """

    def __init__(self, config: Config | None = None):
        cfg = config or Config()
        self.rows = cfg.rows
        self.cols = cfg.cols
        self.win_length = cfg.win_length
        self.board = np.zeros((self.rows, self.cols), dtype=np.int8)
        self.current_player = 1
        self._last_move = None  # (row, col) of last placed piece

    # ------------------------------------------------------------------
    # Core game logic
    # ------------------------------------------------------------------

    def get_valid_moves(self) -> np.ndarray:
        """Return a binary mask of shape (cols,): 1 if the column is playable."""
        return (self.board[0] == 0).astype(np.int8)

    def make_move(self, col: int) -> None:
        """Drop a piece into `col`. Raises ValueError if the column is full."""
        if self.board[0, col] != 0:
            raise ValueError(f"Column {col} is full")
        # Find the lowest empty row (gravity)
        row = np.max(np.where(self.board[:, col] == 0))
        self.board[row, col] = self.current_player
        self._last_move = (row, col)
        self.current_player *= -1  # switch player

    def check_winner(self) -> int | None:
        """Return the winner (1 or -1) or None if no winner yet.

        Only checks from the last-placed piece for efficiency.
        """
        if self._last_move is None:
            return None
        r, c = self._last_move
        player = self.board[r, c]
        directions = [(0, 1), (1, 0), (1, 1), (1, -1)]
        for dr, dc in directions:
            count = 1
            # Check in the positive direction
            for i in range(1, self.win_length):
                nr, nc = r + dr * i, c + dc * i
                if 0 <= nr < self.rows and 0 <= nc < self.cols and self.board[nr, nc] == player:
                    count += 1
                else:
                    break
            # Check in the negative direction
            for i in range(1, self.win_length):
                nr, nc = r - dr * i, c - dc * i
                if 0 <= nr < self.rows and 0 <= nc < self.cols and self.board[nr, nc] == player:
                    count += 1
                else:
                    break
            if count >= self.win_length:
                return player
        return None

    def is_draw(self) -> bool:
        """Board is full with no winner."""
        return np.all(self.board != 0) and self.check_winner() is None

    def is_terminal(self) -> bool:
        """Game is over (someone won or board is full)."""
        return self.check_winner() is not None or np.all(self.board != 0)

    # ------------------------------------------------------------------
    # Neural net encoding
    # ------------------------------------------------------------------

    def get_canonical_board(self) -> np.ndarray:
        """Encode the board from the current player's perspective.

        Returns a (3, 6, 7) float32 array:
          [0] = current player's pieces (1.0 where they have a piece)
          [1] = opponent's pieces
          [2] = color plane (all 1s if current player is player 1, else all 0s)
        """
        canonical = np.zeros((3, self.rows, self.cols), dtype=np.float32)
        canonical[0] = (self.board == self.current_player).astype(np.float32)
        canonical[1] = (self.board == -self.current_player).astype(np.float32)
        if self.current_player == 1:
            canonical[2] = 1.0
        return canonical

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def clone(self) -> "Connect4":
        """Deep copy of the game state."""
        new = Connect4.__new__(Connect4)
        new.rows = self.rows
        new.cols = self.cols
        new.win_length = self.win_length
        new.board = self.board.copy()
        new.current_player = self.current_player
        new._last_move = self._last_move
        return new

    def __str__(self) -> str:
        symbols = {0: ".", 1: "X", -1: "O"}
        header = " ".join(str(i) for i in range(self.cols))
        rows = []
        for r in range(self.rows):
            rows.append(" ".join(symbols[self.board[r, c]] for c in range(self.cols)))
        return header + "\n" + "\n".join(rows)
