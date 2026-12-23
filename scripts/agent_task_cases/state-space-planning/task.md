# Implement an optimal warehouse push planner

Implement `solve(board)` in `warehouse.py`. You may add private helpers, but
preserve this public API:

```python
from warehouse import BoardError, solve

solve(board) -> dict
BoardError(code, row=None, column=None)
```

The solver must be deterministic and use only the Python standard library. Do
not use file or network access or third-party packages.

## Board format

A board is a list of equal-length, nonempty strings. Rows are ordered from top
to bottom and columns from left to right, with zero-based coordinates. Each
character has this initial meaning:

| Character | Meaning |
| --- | --- |
| `#` | wall |
| `.` | ordinary floor |
| `G` | goal with neither a player nor a box on it |
| `@` | player on ordinary floor |
| `P` | player on a goal |
| `$` | box on ordinary floor |
| `B` | box on a goal |

Every non-wall cell is either ordinary floor or a goal. Goals are static; a
goal remains a goal when the player or a box occupies it. The rectangle need not
be surrounded by `#`: the area outside the rectangle is also wall. Spaces and
all other characters are invalid.

A valid board has exactly one player (`@` or `P`), at least one box (`$` or
`B`), and the same number of goals (`G`, `P`, and `B`) as boxes. Input rows and
the input list must not be modified.

## Movement and pushing

The four actions and their row/column deltas are:

| Action | Delta |
| --- | --- |
| `D` | `(+1, 0)` |
| `L` | `(0, -1)` |
| `R` | `(0, +1)` |
| `U` | `(-1, 0)` |

An action is legal only when its destination is inside the rectangle and is
not a wall.

- If the destination has no box, the player moves there.
- If the destination contains a box, the cell immediately beyond that box in
  the same direction must be inside the rectangle, not a wall, and unoccupied
  by another box. The player moves into the box's old cell and the box moves
  into the beyond cell. Otherwise the action is illegal.
- Only one box may be pushed at a time. Boxes cannot be pulled, and two boxes
  cannot occupy the same cell. The player may occupy a goal without changing
  it.

Only legal actions may appear in a returned plan. Each legal player action,
including a push, costs one move; there is no separate push cost or turn cost.

The goal is for every goal cell to contain a box. Because a valid board has
equally many boxes and goals, this also means every box is on a goal. The goal
is checked after each action.

## Required optimality and tie-break

Among all plans from the initial state to any solved state, return a plan with
the fewest actions. If several shortest plans exist, return the
lexicographically smallest action sequence under the character order:

```text
D < L < R < U
```

For example, at the first differing action, `D` is preferred to `L`, `L` to `R`,
`R` to `U`, and likewise for every other pair in that order. Searching actions
in `D, L, R, U` order is sufficient if visited-state handling preserves the
first shortest path to each state.

If no solved state is reachable, the board is impossible. Cycles do not make an
otherwise reachable solution impossible.

## Return values

Always return exactly the keys `status` and `moves`, with one of these exact
values:

```python
{"status": "solved", "moves": ["D", "R", "R"]}
{"status": "already_solved", "moves": []}
{"status": "impossible", "moves": None}
```

- `"already_solved"` is used when the initial box positions already equal the
  goal positions, even if the player stands elsewhere.
- `"solved"` is used for every solution requiring at least one action.
- For a solved board, `moves` is a list of one-character action strings in
  execution order. It must be both shortest and canonical as defined above.
- For an impossible board, `moves` is `None`.

Repeated calls with the same valid board must return equal results.

## Malformed boards

Raise `BoardError`, a subclass of `ValueError`, for every invalid board. Its
public attributes are `.code`, `.row`, and `.column`. The string form is not
graded. For invalid character errors, `row` and `column` identify the offending
character. For row-specific shape errors, `row` is the row index and `column`
is `None`. For all other errors, both coordinates are `None`.

Validation must use this precedence:

1. **`invalid_shape`**: `board` is not a list, or is an empty list. Otherwise,
   validate every row's shape before examining any cell characters. Inspect
   rows from top to bottom: reject a non-string or empty row as `invalid_shape`
   at that row. The first row establishes the required width; each later row
   whose length differs is `invalid_shape` at that row.
2. **`invalid_character`**: only after all rows pass shape validation, inspect
   rows from top to bottom and characters from left to right. Report the first
   character outside the seven allowed symbols at its exact coordinates.
3. **`invalid_player_count`**: the number of `@` and `P` cells is not exactly
   one.
4. **`invalid_box_count`**: there are no `$` or `B` cells.
5. **`goal_count_mismatch`**: the number of `G`, `P`, and `B` cells differs
   from the number of boxes.

In particular, semantic counts are checked only after the whole board has
passed shape and character validation. For example, a zero-box board with the
wrong number of goals raises `invalid_box_count`, and a board with two players
and no boxes raises `invalid_player_count`.

## Example

For this valid board:

```text
#######
#@....#
#.$.G.#
#.....#
#######
```

the only shortest plan is `["D", "R", "R"]`, so `solve` returns:

```python
{"status": "solved", "moves": ["D", "R", "R"]}
```
