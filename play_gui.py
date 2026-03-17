"""Play against a trained AlphaZero Connect 4 agent with a pygame GUI."""

import sys
import threading
import numpy as np
import torch
import pygame

from config import Config
from game import Connect4
from model import Connect4Net
from mcts import MCTS
from utils import load_checkpoint

# ---------------------------------------------------------------------------
# Colors
# ---------------------------------------------------------------------------
BLUE = (30, 80, 170)
DARK_BLUE = (20, 55, 120)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (220, 40, 40)
YELLOW = (240, 200, 30)
GRAY = (180, 180, 180)
DARK_GRAY = (100, 100, 100)
GREEN = (50, 180, 80)
BG = (235, 235, 240)
SHADOW = (0, 0, 0, 40)

# ---------------------------------------------------------------------------
# Layout constants
# ---------------------------------------------------------------------------
ROWS, COLS = 6, 7
CELL_SIZE = 90
RADIUS = 36
TOP_MARGIN = 100          # space above the board for hover piece + status text
BOTTOM_MARGIN = 60        # space below the board for the "Play Again" button
BOARD_WIDTH = COLS * CELL_SIZE
BOARD_HEIGHT = ROWS * CELL_SIZE
WIN_WIDTH = BOARD_WIDTH + 40      # 20px padding each side
WIN_HEIGHT = TOP_MARGIN + BOARD_HEIGHT + BOTTOM_MARGIN
BOARD_X = (WIN_WIDTH - BOARD_WIDTH) // 2
BOARD_Y = TOP_MARGIN

FPS = 60
ANIM_SPEED = 18  # pixels per frame for drop animation


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def col_center_x(col: int) -> int:
    """Screen x-coordinate for the center of a column."""
    return BOARD_X + col * CELL_SIZE + CELL_SIZE // 2


def row_center_y(row: int) -> int:
    """Screen y-coordinate for the center of a row."""
    return BOARD_Y + row * CELL_SIZE + CELL_SIZE // 2


def get_col_from_mouse(mx: int) -> int | None:
    """Return the column index (0-6) under the mouse, or None if outside."""
    if mx < BOARD_X or mx >= BOARD_X + BOARD_WIDTH:
        return None
    return (mx - BOARD_X) // CELL_SIZE


def piece_color(player: int) -> tuple:
    return RED if player == -1 else YELLOW


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------

class Connect4GUI:
    def __init__(self, checkpoint_path: str):
        pygame.init()
        self.screen = pygame.display.set_mode((WIN_WIDTH, WIN_HEIGHT))
        pygame.display.set_caption("Connect 4 — AlphaZero")
        self.clock = pygame.time.Clock()

        self.font = pygame.font.SysFont("Segoe UI", 28, bold=True)
        self.small_font = pygame.font.SysFont("Segoe UI", 20)
        self.big_font = pygame.font.SysFont("Segoe UI", 36, bold=True)

        # AI setup
        self.checkpoint_path = checkpoint_path
        self.config = Config()
        self.config.num_simulations = 400
        self.model = Connect4Net(self.config).to(self.config.device)
        load_checkpoint(self.checkpoint_path, self.model)
        self.model.eval()
        self.mcts = MCTS(self.model, self.config)

        self.human_player = -1  # -1 = human goes second, 1 = human goes first
        self._reset_game()

    def _reset_game(self):
        self.game = Connect4(self.config)
        self.winner = None          # 1, -1, or 0 for draw
        self.hover_col = None
        self.ai_action = None
        self.ai_thinking = False

        # Animation state
        self.anim_col = None
        self.anim_row_target = None
        self.anim_y = None
        self.anim_player = None

        # Player 1 always goes first; determine if that's human or AI
        if self.human_player == 1:
            self.state = "human_turn"
        else:
            self.state = "ai_turn"
            self._start_ai_turn()

    # ------------------------------------------------------------------
    # AI
    # ------------------------------------------------------------------

    def _start_ai_turn(self):
        self.state = "ai_turn"
        self.ai_thinking = True
        # Run MCTS in a background thread so the UI stays responsive
        t = threading.Thread(target=self._ai_think, daemon=True)
        t.start()

    def _ai_think(self):
        pi = self.mcts.search(self.game, add_noise=False)
        self.ai_action = int(np.argmax(pi))
        self.ai_thinking = False

    # ------------------------------------------------------------------
    # Animation
    # ------------------------------------------------------------------

    def _start_drop_animation(self, col: int, player: int):
        """Begin animating a piece dropping into `col`."""
        self.state = "animating"
        self.anim_col = col
        self.anim_player = player
        # Find the target row (lowest empty)
        board = self.game.board
        self.anim_row_target = int(np.max(np.where(board[:, col] == 0)))
        self.anim_y = float(TOP_MARGIN - CELL_SIZE)  # start above the board

    def _tick_animation(self):
        """Advance the drop animation by one frame. Returns True when done."""
        target_y = row_center_y(self.anim_row_target)
        self.anim_y += ANIM_SPEED
        if self.anim_y >= target_y:
            self.anim_y = target_y
            return True
        return False

    def _finish_animation(self):
        """Commit the move after the animation finishes."""
        self.game.make_move(self.anim_col)

        ai_player = -self.human_player

        # Check terminal
        w = self.game.check_winner()
        if w is not None:
            self.winner = w
            self.state = "game_over"
        elif self.game.is_draw():
            self.winner = 0
            self.state = "game_over"
        elif self.game.current_player == ai_player:
            self._start_ai_turn()
        else:
            self.state = "human_turn"

        self.anim_col = None
        self.anim_row_target = None
        self.anim_y = None
        self.anim_player = None

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------

    def _draw(self):
        self.screen.fill(BG)
        self._draw_status()
        self._draw_board()
        self._draw_hover()
        self._draw_animating_piece()
        if self.state == "game_over":
            self._draw_game_over()
        pygame.display.flip()

    def _draw_board(self):
        """Draw the blue board with circular holes / pieces."""
        # Board background with slight rounded-rect feel
        board_rect = pygame.Rect(BOARD_X - 4, BOARD_Y - 4,
                                 BOARD_WIDTH + 8, BOARD_HEIGHT + 8)
        pygame.draw.rect(self.screen, DARK_BLUE, board_rect, border_radius=12)
        board_rect_inner = pygame.Rect(BOARD_X, BOARD_Y,
                                       BOARD_WIDTH, BOARD_HEIGHT)
        pygame.draw.rect(self.screen, BLUE, board_rect_inner, border_radius=10)

        for r in range(ROWS):
            for c in range(COLS):
                cx = col_center_x(c)
                cy = row_center_y(r)
                val = self.game.board[r, c]
                if val == 0:
                    # Empty hole — draw a dark circle to look like a cut-out
                    pygame.draw.circle(self.screen, BG, (cx, cy), RADIUS)
                else:
                    color = piece_color(val)
                    # Shadow
                    pygame.draw.circle(self.screen, DARK_GRAY, (cx, cy + 3), RADIUS)
                    # Piece
                    pygame.draw.circle(self.screen, color, (cx, cy), RADIUS)
                    # Highlight
                    pygame.draw.circle(self.screen, tuple(min(c + 50, 255) for c in color),
                                       (cx - 8, cy - 8), RADIUS // 3)

    def _draw_hover(self):
        """Draw the hovering piece above the board when it's the human's turn."""
        if self.state != "human_turn" or self.hover_col is None:
            return
        valid = self.game.get_valid_moves()
        if not valid[self.hover_col]:
            return
        cx = col_center_x(self.hover_col)
        cy = TOP_MARGIN // 2 + 12
        color = piece_color(self.human_player)
        alpha_surf = pygame.Surface((RADIUS * 2 + 4, RADIUS * 2 + 4), pygame.SRCALPHA)
        # Semi-transparent piece
        pygame.draw.circle(alpha_surf, (*color, 160),
                           (RADIUS + 2, RADIUS + 2), RADIUS)
        self.screen.blit(alpha_surf, (cx - RADIUS - 2, cy - RADIUS - 2))

    def _draw_animating_piece(self):
        """Draw the piece mid-drop."""
        if self.anim_y is None:
            return
        cx = col_center_x(self.anim_col)
        cy = int(self.anim_y)
        color = piece_color(self.anim_player)
        pygame.draw.circle(self.screen, DARK_GRAY, (cx, cy + 3), RADIUS)
        pygame.draw.circle(self.screen, color, (cx, cy), RADIUS)
        pygame.draw.circle(self.screen, tuple(min(c + 50, 255) for c in color),
                           (cx - 8, cy - 8), RADIUS // 3)

    def _draw_status(self):
        """Draw status text and player indicator at the top."""
        if self.state == "ai_turn":
            dots = "." * (1 + (pygame.time.get_ticks() // 400) % 3)
            text = self.font.render(f"AI is thinking{dots}", True, DARK_GRAY)
        elif self.state == "human_turn":
            text = self.font.render("Your turn — click a column", True, BLACK)
        elif self.state == "animating":
            text = self.font.render("", True, BLACK)
        elif self.state == "game_over":
            text = self.font.render("", True, BLACK)
        else:
            text = self.font.render("", True, BLACK)
        rect = text.get_rect(center=(WIN_WIDTH // 2, 28))
        self.screen.blit(text, rect)

        # Player color indicator
        you_color = piece_color(self.human_player)
        label = self.small_font.render("You:", True, DARK_GRAY)
        self.screen.blit(label, (10, 60))
        pygame.draw.circle(self.screen, you_color, (10 + label.get_width() + 14, 60 + label.get_height() // 2), 10)

    def _draw_game_over(self):
        """Draw a semi-transparent overlay with the result and Play Again / Switch Sides buttons."""
        # Overlay
        overlay = pygame.Surface((WIN_WIDTH, WIN_HEIGHT), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 120))
        self.screen.blit(overlay, (0, 0))

        # Result text
        ai_player = -self.human_player
        if self.winner == self.human_player:
            msg = "You win!"
            color = GREEN
        elif self.winner == ai_player:
            msg = "AI wins!"
            color = YELLOW
        else:
            msg = "It's a draw!"
            color = WHITE

        text = self.big_font.render(msg, True, color)
        rect = text.get_rect(center=(WIN_WIDTH // 2, WIN_HEIGHT // 2 - 40))
        self.screen.blit(text, rect)

        # Play Again button
        btn_w, btn_h = 170, 44
        gap = 16
        total_w = btn_w * 2 + gap
        left_x = (WIN_WIDTH - total_w) // 2

        self.play_again_rect = pygame.Rect(left_x, WIN_HEIGHT // 2 + 20, btn_w, btn_h)
        pygame.draw.rect(self.screen, WHITE, self.play_again_rect, border_radius=8)
        pygame.draw.rect(self.screen, DARK_GRAY, self.play_again_rect, width=2, border_radius=8)
        btn_text = self.small_font.render("Play Again", True, BLACK)
        btn_rect = btn_text.get_rect(center=self.play_again_rect.center)
        self.screen.blit(btn_text, btn_rect)

        # Switch Sides button
        self.switch_rect = pygame.Rect(left_x + btn_w + gap, WIN_HEIGHT // 2 + 20, btn_w, btn_h)
        pygame.draw.rect(self.screen, WHITE, self.switch_rect, border_radius=8)
        pygame.draw.rect(self.screen, DARK_GRAY, self.switch_rect, width=2, border_radius=8)
        btn_text2 = self.small_font.render("Switch Sides", True, BLACK)
        btn_rect2 = btn_text2.get_rect(center=self.switch_rect.center)
        self.screen.blit(btn_text2, btn_rect2)

    # ------------------------------------------------------------------
    # Event handling
    # ------------------------------------------------------------------

    def _handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False

            if event.type == pygame.MOUSEMOTION:
                self.hover_col = get_col_from_mouse(event.pos[0])

            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if self.state == "human_turn":
                    col = get_col_from_mouse(event.pos[0])
                    if col is not None:
                        valid = self.game.get_valid_moves()
                        if valid[col]:
                            self._start_drop_animation(col, player=self.human_player)

                elif self.state == "game_over":
                    if hasattr(self, "play_again_rect") and \
                       self.play_again_rect.collidepoint(event.pos):
                        self._reset_game()
                    elif hasattr(self, "switch_rect") and \
                         self.switch_rect.collidepoint(event.pos):
                        self.human_player *= -1
                        self._reset_game()

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False
                if self.state == "game_over" and event.key == pygame.K_RETURN:
                    self._reset_game()

        return True

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self):
        running = True
        while running:
            running = self._handle_events()

            # Check if AI finished thinking
            if self.state == "ai_turn" and not self.ai_thinking and self.ai_action is not None:
                action = self.ai_action
                self.ai_action = None
                self._start_drop_animation(action, player=-self.human_player)

            # Advance drop animation
            if self.state == "animating":
                if self._tick_animation():
                    self._finish_animation()

            self._draw()
            self.clock.tick(FPS)

        pygame.quit()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    if len(sys.argv) < 2:
        print("Usage: python play_gui.py <checkpoint_path>")
        print("Example: python play_gui.py checkpoints/checkpoint_0049.pt")
        sys.exit(1)
    gui = Connect4GUI(sys.argv[1])
    gui.run()


if __name__ == "__main__":
    main()
