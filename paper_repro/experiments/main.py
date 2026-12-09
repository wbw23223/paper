from .common import execute


def run(config: dict, quick: bool = False):
    return execute("main", config, config["datasets"], config["methods"], [config["concurrency"]], [config["workers"]], config["seeds"], quick)

