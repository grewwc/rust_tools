"""Finite-domain constraint satisfaction solver."""


class CspError(ValueError):
    """A problem specification is malformed."""

    def __init__(self, code, path, detail=None):
        super().__init__(code)
        self.code = code
        self.path = path
        self.detail = detail


def solve(problem):
    """Return the lexicographically smallest solution, or None if unsat."""
    raise NotImplementedError("implement solve")
