from .common import execute


def run(config: dict, quick: bool = False):
    return execute("quality_cost", config, config["datasets"], config["methods"], [8], [config["workers"]], config["seeds"], quick)

