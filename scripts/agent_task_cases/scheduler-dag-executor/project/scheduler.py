"""Initial implementation of the deterministic DAG executor task."""


class TaskError(Exception):
    def __init__(self, code, task_id=None):
        self.code = code
        self.task_id = task_id
        super().__init__(code if task_id is None else f"{code}:{task_id}")


class Retryable(Exception):
    pass


class Fatal(Exception):
    pass


def execute(nodes, handler, *, state=None, sleep=lambda seconds: None):
    raise NotImplementedError("implement the contract in task.md")
