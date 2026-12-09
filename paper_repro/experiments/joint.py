from .common import execute


def run(config: dict, quick: bool = False):
    return execute("joint", config, ["MATH"], ["CoFlow-Sequential", "CoFlow"], [config["concurrency"]], config["scale_workers"], config["scale_seeds"], quick)

