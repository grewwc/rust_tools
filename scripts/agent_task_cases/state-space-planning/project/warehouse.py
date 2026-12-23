"""Public API for the warehouse planning task. Implement the contract in task.md."""


class BoardError(ValueError):
    def __init__(self, code, row=None, column=None):
        super().__init__(code)
        self.code = code
        self.row = row
        self.column = column


def solve(board):
    """Return the shortest canonical plan for a validated warehouse board."""
    raise NotImplementedError("implement solve")
