"""Deterministic breadth-first search for optimal warehouse push plans."""

from collections import deque


_DIRECTIONS = (
    ("D", 1, 0),
    ("L", 0, -1),
    ("R", 0, 1),
    ("U", -1, 0),
)
_ALLOWED_CHARACTERS = frozenset("#.G@P$B")


class BoardError(ValueError):
    def __init__(self, code, row=None, column=None):
        super().__init__(code)
        self.code = code
        self.row = row
        self.column = column


def _parse(board):
    if not isinstance(board, list) or not board:
        raise BoardError("invalid_shape")

    height = len(board)
    width = None
    walls = set()
    goals = set()
    boxes = set()
    players = []

    for row_index, row in enumerate(board):
        if not isinstance(row, str) or not row:
            raise BoardError("invalid_shape", row=row_index)
        if width is None:
            width = len(row)
        elif len(row) != width:
            raise BoardError("invalid_shape", row=row_index)

    for row_index, row in enumerate(board):
        for column, cell in enumerate(row):
            if cell not in _ALLOWED_CHARACTERS:
                raise BoardError(
                    "invalid_character", row=row_index, column=column
                )
            position = (row_index, column)
            if cell == "#":
                walls.add(position)
            if cell in "GPB":
                goals.add(position)
            if cell in "$B":
                boxes.add(position)
            if cell in "@P":
                players.append(position)

    if len(players) != 1:
        raise BoardError("invalid_player_count")
    if not boxes:
        raise BoardError("invalid_box_count")
    if len(goals) != len(boxes):
        raise BoardError("goal_count_mismatch")

    return height, width, walls, goals, players[0], tuple(sorted(boxes))


def solve(board):
    """Return the shortest lexicographically canonical plan for a board."""
    height, width, walls, goals, player, boxes = _parse(board)

    if set(boxes) == goals:
        return {"status": "already_solved", "moves": []}

    start = (player, boxes)
    queue = deque([(player, boxes, ())])
    visited = {start}

    while queue:
        player, boxes, path = queue.popleft()
        box_set = set(boxes)

        for move, row_delta, column_delta in _DIRECTIONS:
            next_row = player[0] + row_delta
            next_column = player[1] + column_delta
            next_player = (next_row, next_column)
            if not (0 <= next_row < height and 0 <= next_column < width):
                continue
            if next_player in walls:
                continue

            next_boxes = boxes
            if next_player in box_set:
                beyond = (
                    next_row + row_delta,
                    next_column + column_delta,
                )
                if not (
                    0 <= beyond[0] < height
                    and 0 <= beyond[1] < width
                ):
                    continue
                if beyond in walls or beyond in box_set:
                    continue
                next_boxes = tuple(sorted(
                    (box_set - {next_player}) | {beyond}
                ))

            if set(next_boxes) == goals:
                return {
                    "status": "solved",
                    "moves": list(path + (move,)),
                }

            state = (next_player, next_boxes)
            if state in visited:
                continue
            visited.add(state)
            queue.append((next_player, next_boxes, path + (move,)))

    return {"status": "impossible", "moves": None}
