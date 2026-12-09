from .common import execute


def run(config: dict, quick: bool = False):
    return execute("load", config, config["datasets"], config["methods"], config["load_concurrency"], [config["workers"]], config["seeds"], quick)

