import random
import tkinter as tk
from typing import Dict, List, Optional, Tuple


wall = 0
empty = 1
food = 2
snake_body = 3
snake_head = 4

directions: Dict[str, Tuple[int, int]] = {
    "up": (-1, 0),
    "down": (1, 0),
    "left": (0, -1),
    "right": (0, 1),
}
opposite_directions = {
    "up": "down",
    "down": "up",
    "left": "right",
    "right": "left",
}
action_names = {
    "w": "up",
    "a": "left",
    "s": "down",
    "d": "right",
    "up": "up",
    "down": "down",
    "left": "left",
    "right": "right",
}
cell_symbols = {
    wall: "#",
    empty: " ",
    food: "*",
    snake_body: "o",
    snake_head: "@",
}


class SnakeGame:

    def __init__(self, width: int = 12, height: int = 12, seed: Optional[int] = None):
        if width < 4:
            raise ValueError("width must be at least 4")
        if height < 3:
            raise ValueError("height must be at least 3")

        self.width = width
        self.height = height
        self._random = random.Random(seed)
        self.snake: List[Tuple[int, int]] = []
        self.direction = "right"
        self.food: Optional[Tuple[int, int]] = None
        self.score = 0
        self.game_over = False
        self.won = False

        middle_row = height // 2 + 1
        head_column = width // 2 + 1
        self.snake = [
            (middle_row, head_column),
            (middle_row, head_column - 1),
            (middle_row, head_column - 2),
        ]
        self.board: List[List[int]] = []
        self._update_board()
        self._place_food()
        self._update_board()

    @property
    def is_over(self) -> bool:
        """Return whether the game has ended in a collision or a win."""
        return self.game_over or self.won

    def step(self, action: str) -> None:
        """Advance the game by one cell in response to an action.

        Actions may be ``up``, ``down``, ``left``, or ``right``; ``w``, ``s``,
        ``a``, and ``d`` are accepted as aliases. Reversing direction is not
        allowed. Invalid actions raise ``ValueError`` without changing state.
        """
        if self.is_over:
            raise RuntimeError("the game has ended")

        direction = action_names.get(action.lower())
        if direction is None:
            raise ValueError("action must be up, down, left, right, or WASD")
        if direction == opposite_directions[self.direction]:
            raise ValueError("the snake cannot reverse direction")

        row_delta, column_delta = directions[direction]
        head_row, head_column = self.snake[0]
        next_head = (head_row + row_delta, head_column + column_delta)
        eating = next_head == self.food

        if self.board[next_head[0]][next_head[1]] == wall:
            self.game_over = True
            return

        occupied_segments = self.snake if eating else self.snake[:-1]
        if next_head in occupied_segments:
            self.game_over = True
            return

        self.direction = direction
        self.snake.insert(0, next_head)
        if eating:
            self.score += 1
            self.food = None
        else:
            self.snake.pop()

        self._update_board()
        if eating:
            self._place_food()
            self._update_board()

    def render(self) -> str:
        """Return a text representation of the current board."""
        return "\n".join("".join(cell_symbols[cell] for cell in row) for row in self.board)

    def _update_board(self) -> None:
        self.board = [
            [wall] * (self.width + 2)
            for _ in range(self.height + 2)
        ]
        for row in range(1, self.height + 1):
            for column in range(1, self.width + 1):
                self.board[row][column] = empty

        if self.food is not None:
            self.board[self.food[0]][self.food[1]] = food
        for row, column in self.snake[1:]:
            self.board[row][column] = snake_body
        head_row, head_column = self.snake[0]
        self.board[head_row][head_column] = snake_head

    def _place_food(self) -> None:
        empty_cells = [
            (row, column)
            for row in range(1, self.height + 1)
            for column in range(1, self.width + 1)
            if self.board[row][column] == empty
        ]
        if not empty_cells:
            self.won = True
            self.food = None
            return
        self.food = self._random.choice(empty_cells)


def main() -> None:

    game = SnakeGame()

    BLOCK_SIZE = 40
    WIDTH = (game.width + 2) * BLOCK_SIZE
    HEIGHT = (game.height + 2) * BLOCK_SIZE

    colors = {
        wall: "#006400",       # Dark green
        empty: "#00AF00",      # Green
        food: "#C80000",       # Red
        snake_body: "#000096", # Dark blue
        snake_head: "#0000FF"  # Blue
    }

    root = tk.Tk()
    root.title("Snake Map")

    score_label = tk.Label(root, text="Score: 0", font=("Arial", 12))
    score_label.pack(pady=5)

    canvas = tk.Canvas(
        root,
        width=WIDTH,
        height=HEIGHT,
        highlightthickness=0,
        bg="black"
    )
    canvas.pack()

    status_label = tk.Label(
        root,
        text="Use W/A/S/D or arrow keys to move. Press Escape to quit.",
        font=("Arial", 10)
    )
    status_label.pack(pady=5)

    def draw_map() -> None:
        canvas.delete("all")

        for row in range(len(game.board)):
            for column in range(len(game.board[row])):
                cell = game.board[row][column]
                color = colors[cell]

                x1 = column * BLOCK_SIZE
                y1 = row * BLOCK_SIZE
                x2 = x1 + BLOCK_SIZE
                y2 = y1 + BLOCK_SIZE

                canvas.create_rectangle(
                    x1, y1, x2, y2,
                    fill=color,
                    outline=color
                )

        score_label.config(text="Score: " + str(game.score))

        if game.game_over:
            status_label.config(text="Game over! Final score: " + str(game.score))
        elif game.won:
            status_label.config(text="You filled the board! Final score: " + str(game.score))

    def handle_key(event) -> None:
        key = event.keysym.lower()

        if key == "escape":
            root.destroy()
            return

        if game.is_over:
            return

        key_actions = {
            "w": "w",
            "a": "a",
            "s": "s",
            "d": "d",
            "up": "up",
            "down": "down",
            "left": "left",
            "right": "right"
        }

        action = key_actions.get(key)
        if action is not None:
            try:
                game.step(action)
            except ValueError:
                pass

            draw_map()

    root.bind("<KeyPress>", handle_key)
    draw_map()
    root.mainloop()


if __name__ == "__main__":
    main()
