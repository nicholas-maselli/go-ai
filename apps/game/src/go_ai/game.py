from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import IntEnum


Coordinate = tuple[int, int]
BoardSnapshot = tuple[tuple[int, ...], ...]


class IllegalMoveError(ValueError):
    """Raised when a move violates the rules of Go."""


class Stone(IntEnum):
    EMPTY = 0
    BLACK = 1
    WHITE = 2

    @property
    def opponent(self) -> "Stone":
        if self is Stone.BLACK:
            return Stone.WHITE
        if self is Stone.WHITE:
            return Stone.BLACK
        return Stone.EMPTY

    @property
    def label(self) -> str:
        return {
            Stone.EMPTY: "empty",
            Stone.BLACK: "black",
            Stone.WHITE: "white",
        }[self]

    @property
    def symbol(self) -> str:
        return {
            Stone.EMPTY: ".",
            Stone.BLACK: "B",
            Stone.WHITE: "W",
        }[self]


@dataclass(frozen=True, slots=True)
class Move:
    row: int = -1
    col: int = -1
    is_pass: bool = False

    @classmethod
    def pass_turn(cls) -> "Move":
        return cls(is_pass=True)


@dataclass(frozen=True, slots=True)
class ScoreBreakdown:
    black_stones: int
    white_stones: int
    black_territory: int
    white_territory: int
    black_captures: int
    white_captures: int
    komi: float

    @property
    def black_area(self) -> int:
        return self.black_stones + self.black_territory

    @property
    def white_area(self) -> int:
        return self.white_stones + self.white_territory

    @property
    def black_score(self) -> float:
        return float(self.black_area)

    @property
    def white_score(self) -> float:
        return self.white_area + self.komi

    @property
    def winner(self) -> str:
        if self.black_score > self.white_score:
            return "black"
        if self.white_score > self.black_score:
            return "white"
        return "tie"

    def area_for(self, color: Stone) -> float:
        if color is Stone.BLACK:
            return self.black_score
        if color is Stone.WHITE:
            return self.white_score
        return 0.0

    def to_dict(self) -> dict[str, float | int | str]:
        return {
            "black_stones": self.black_stones,
            "white_stones": self.white_stones,
            "black_territory": self.black_territory,
            "white_territory": self.white_territory,
            "black_captures": self.black_captures,
            "white_captures": self.white_captures,
            "black_score": self.black_score,
            "white_score": self.white_score,
            "komi": self.komi,
            "winner": self.winner,
        }


@dataclass(slots=True)
class GameState:
    size: int = 9
    komi: float = 6.5
    board: list[list[Stone]] = field(init=False)
    next_player: Stone = field(default=Stone.BLACK, init=False)
    captures: dict[Stone, int] = field(init=False)
    consecutive_passes: int = field(default=0, init=False)
    move_count: int = field(default=0, init=False)
    game_over: bool = field(default=False, init=False)
    history: list[BoardSnapshot] = field(init=False)
    last_move: Move | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if self.size not in {9, 13, 19}:
            raise ValueError("Board size must be 9, 13, or 19.")
        self.board = [[Stone.EMPTY for _ in range(self.size)] for _ in range(self.size)]
        self.captures = {Stone.BLACK: 0, Stone.WHITE: 0}
        self.history = [self.snapshot()]

    def clone(self) -> "GameState":
        clone = GameState(size=self.size, komi=self.komi)
        clone.board = [row[:] for row in self.board]
        clone.next_player = self.next_player
        clone.captures = dict(self.captures)
        clone.consecutive_passes = self.consecutive_passes
        clone.move_count = self.move_count
        clone.game_over = self.game_over
        clone.history = list(self.history)
        clone.last_move = self.last_move
        return clone

    def snapshot(self) -> BoardSnapshot:
        return tuple(tuple(int(cell) for cell in row) for row in self.board)

    def to_dict(self) -> dict[str, object]:
        score = self.score_game()
        return {
            "size": self.size,
            "board": [[cell.symbol for cell in row] for row in self.board],
            "next_player": self.next_player.label,
            "captures": {
                "black": self.captures[Stone.BLACK],
                "white": self.captures[Stone.WHITE],
            },
            "consecutive_passes": self.consecutive_passes,
            "move_count": self.move_count,
            "game_over": self.game_over,
            "last_move": None
            if self.last_move is None
            else {
                "row": self.last_move.row,
                "col": self.last_move.col,
                "is_pass": self.last_move.is_pass,
            },
            "score": score.to_dict(),
        }

    def is_on_board(self, row: int, col: int) -> bool:
        return 0 <= row < self.size and 0 <= col < self.size

    def neighbors(self, row: int, col: int) -> list[Coordinate]:
        candidates = ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1))
        return [(r, c) for r, c in candidates if self.is_on_board(r, c)]

    def play_move(self, row: int, col: int) -> None:
        if self.game_over:
            raise IllegalMoveError("The game is already over.")

        new_board, captured_count, new_snapshot = self._simulate_move(row, col, self.next_player)
        self.board = new_board
        self.captures[self.next_player] += captured_count
        self.history.append(new_snapshot)
        self.consecutive_passes = 0
        self.move_count += 1
        self.last_move = Move(row=row, col=col)
        self.next_player = self.next_player.opponent

    def pass_turn(self) -> None:
        if self.game_over:
            raise IllegalMoveError("The game is already over.")

        self.history.append(self.snapshot())
        self.consecutive_passes += 1
        self.move_count += 1
        self.last_move = Move.pass_turn()
        self.next_player = self.next_player.opponent
        if self.consecutive_passes >= 2:
            self.game_over = True

    def legal_moves(self, include_pass: bool = False) -> list[Move]:
        if self.game_over:
            return [Move.pass_turn()] if include_pass else []

        moves: list[Move] = []
        for row in range(self.size):
            for col in range(self.size):
                if self.is_legal_move(row, col):
                    moves.append(Move(row=row, col=col))
        if include_pass:
            moves.append(Move.pass_turn())
        return moves

    def validate_move(self, row: int, col: int) -> None:
        self._simulate_move(row, col, self.next_player)

    def is_legal_move(self, row: int, col: int) -> bool:
        try:
            self.validate_move(row, col)
            return True
        except IllegalMoveError:
            return False

    def total_liberties(self, color: Stone) -> int:
        visited: set[Coordinate] = set()
        total = 0
        for row in range(self.size):
            for col in range(self.size):
                if self.board[row][col] != color or (row, col) in visited:
                    continue
                group, liberties = self._collect_group(self.board, (row, col))
                visited.update(group)
                total += len(liberties)
        return total

    def group_liberties_at(self, row: int, col: int) -> int:
        if not self.is_on_board(row, col) or self.board[row][col] == Stone.EMPTY:
            return 0
        _, liberties = self._collect_group(self.board, (row, col))
        return len(liberties)

    def score_game(self) -> ScoreBreakdown:
        black_stones = 0
        white_stones = 0
        for row in self.board:
            for cell in row:
                if cell == Stone.BLACK:
                    black_stones += 1
                elif cell == Stone.WHITE:
                    white_stones += 1

        black_territory, white_territory = self._territory_counts()

        return ScoreBreakdown(
            black_stones=black_stones,
            white_stones=white_stones,
            black_territory=black_territory,
            white_territory=white_territory,
            black_captures=self.captures[Stone.BLACK],
            white_captures=self.captures[Stone.WHITE],
            komi=self.komi,
        )

    def _simulate_move(
        self,
        row: int,
        col: int,
        player: Stone,
    ) -> tuple[list[list[Stone]], int, BoardSnapshot]:
        if not self.is_on_board(row, col):
            raise IllegalMoveError("Move is outside the board.")
        if self.board[row][col] != Stone.EMPTY:
            raise IllegalMoveError("Point is already occupied.")

        new_board = [board_row[:] for board_row in self.board]
        new_board[row][col] = player
        captured_count = 0
        checked: set[Coordinate] = set()

        for neighbor in self.neighbors(row, col):
            nr, nc = neighbor
            if new_board[nr][nc] != player.opponent or neighbor in checked:
                continue
            group, liberties = self._collect_group(new_board, neighbor)
            checked.update(group)
            if liberties:
                continue
            captured_count += len(group)
            for gr, gc in group:
                new_board[gr][gc] = Stone.EMPTY

        own_group, own_liberties = self._collect_group(new_board, (row, col))
        if not own_liberties:
            raise IllegalMoveError("Suicide moves are not allowed.")

        new_snapshot = tuple(tuple(int(cell) for cell in board_row) for board_row in new_board)
        if len(self.history) >= 2 and new_snapshot == self.history[-2]:
            raise IllegalMoveError("Move violates the ko rule.")

        return new_board, captured_count, new_snapshot

    def _collect_group(
        self,
        board: list[list[Stone]],
        start: Coordinate,
    ) -> tuple[set[Coordinate], set[Coordinate]]:
        color = board[start[0]][start[1]]
        if color == Stone.EMPTY:
            return set(), set()

        group: set[Coordinate] = set()
        liberties: set[Coordinate] = set()
        queue: deque[Coordinate] = deque([start])

        while queue:
            row, col = queue.popleft()
            if (row, col) in group:
                continue
            group.add((row, col))
            for nr, nc in self.neighbors(row, col):
                neighbor_color = board[nr][nc]
                if neighbor_color == Stone.EMPTY:
                    liberties.add((nr, nc))
                elif neighbor_color == color and (nr, nc) not in group:
                    queue.append((nr, nc))

        return group, liberties

    def _territory_counts(self) -> tuple[int, int]:
        visited: set[Coordinate] = set()
        black_territory = 0
        white_territory = 0

        for row in range(self.size):
            for col in range(self.size):
                if self.board[row][col] != Stone.EMPTY or (row, col) in visited:
                    continue

                region, bordering_colors = self._empty_region((row, col))
                visited.update(region)

                if bordering_colors == {Stone.BLACK}:
                    black_territory += len(region)
                elif bordering_colors == {Stone.WHITE}:
                    white_territory += len(region)

        return black_territory, white_territory

    def _empty_region(self, start: Coordinate) -> tuple[set[Coordinate], set[Stone]]:
        queue: deque[Coordinate] = deque([start])
        region: set[Coordinate] = set()
        bordering_colors: set[Stone] = set()

        while queue:
            row, col = queue.popleft()
            if (row, col) in region:
                continue
            region.add((row, col))
            for nr, nc in self.neighbors(row, col):
                neighbor_color = self.board[nr][nc]
                if neighbor_color == Stone.EMPTY and (nr, nc) not in region:
                    queue.append((nr, nc))
                elif neighbor_color != Stone.EMPTY:
                    bordering_colors.add(neighbor_color)

        return region, bordering_colors

