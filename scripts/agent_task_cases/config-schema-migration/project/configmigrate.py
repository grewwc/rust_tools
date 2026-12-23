"""Public API for the versioned configuration migration task."""

CURRENT_VERSION = 3


class ConfigError(ValueError):
    def __init__(self, code, path=None, detail=None):
        super().__init__(code)
        self.code = code
        self.path = path
        self.detail = detail


def migrate_data(data, environ=None, expand=True):
    raise NotImplementedError("implement migrate_data")


def load_config(path, environ=None, expand=True):
    raise NotImplementedError("implement load_config")


def save_config(path, data, environ=None):
    raise NotImplementedError("implement save_config")


def main(argv=None):
    raise NotImplementedError("implement main")


if __name__ == "__main__":
    raise SystemExit(main())
