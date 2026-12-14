from pathlib import Path

from paper_repro.paper_experiments.common.protocol import cli

SPEC = str(Path(__file__).with_name("protocol.json"))

if __name__ == "__main__":
    raise SystemExit(cli(SPEC, "prepare"))
