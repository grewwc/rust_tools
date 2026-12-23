"""Public API for the strict CSV codec task. Implement the contract in task.md."""


class CsvError(ValueError):
    def __init__(self, code, position):
        super().__init__(f"{code} at byte {position}")
        self.code = code
        self.position = position


def parse_csv(data: bytes) -> list[list[str]]:
    """Parse UTF-8 CSV bytes according to task.md."""
    raise NotImplementedError("implement parse_csv")


def render_csv(rows) -> bytes:
    """Render rows as canonical CSV bytes according to task.md."""
    raise NotImplementedError("implement render_csv")
