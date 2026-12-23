class TransientProviderError(Exception):
    pass


def run_with_retries(job, charge, max_attempts=3):
    for attempt in range(max_attempts):
        try:
            return charge(job)
        except TransientProviderError:
            if attempt == max_attempts - 1:
                raise
