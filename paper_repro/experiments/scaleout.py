from .common import execute


def run(config: dict, quick: bool = False):
    return execute("scaleout", config, ["MATH", "PubMedQA"], ["KVFlow", "DualMap", "CoFlow"], [config["concurrency"]], config["scale_workers"], config["scale_seeds"], quick)

