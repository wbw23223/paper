from . import ablation, joint, load, main, option_diversity, quality_cost, scaleout

REGISTRY = {
    "quality_cost": quality_cost.run,
    "main": main.run,
    "load": load.run,
    "ablation": ablation.run,
    "option_diversity": option_diversity.run,
    "joint": joint.run,
    "scaleout": scaleout.run,
}

