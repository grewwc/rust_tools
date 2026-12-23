"""Public API for the expression-language case. Implement the contract in task.md."""


class ExpressionError(ValueError):
    def __init__(
        self,
        code,
        message,
        pos,
        end,
        line=1,
        column=1,
        end_line=1,
        end_column=1,
    ):
        super().__init__(f"{code} at {line}:{column}: {message}")
        self.code = code
        self.message = message
        self.pos = pos
        self.end = end
        self.line = line
        self.column = column
        self.end_line = end_line
        self.end_column = end_column


def evaluate(source, env=None):
    """Evaluate one complete expression and return its language value."""
    raise NotImplementedError("implement evaluate")
