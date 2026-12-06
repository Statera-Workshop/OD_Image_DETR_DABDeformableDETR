"""detrex tools/train_net.py with FL36 registered and the config adapted in code (robust across projects):
every model.*.num_classes -> 36, datasets -> FL36, LR milestones rescaled to MAX_ITER (same proportions)."""
import os, sys
from omegaconf import DictConfig, ListConfig
DET = os.path.join(os.environ["UP"], "detrex"); sys.path[:0] = [DET, os.path.join(DET, "tools")]
from detectron2.data.datasets import register_coco_instances
for name, js in (("fl36_train", "trainval"), ("fl36_test", "test")):
    register_coco_instances(name, {}, f"{os.environ['COCOJ']}/{js}.json", f"{os.environ['FL36']}/JPEGImages")
from detectron2.config import LazyConfig
IT = int(os.environ["MAX_ITER"]); _load = LazyConfig.load
def setnc(n):
    if isinstance(n, DictConfig):
        for k in list(n.keys()):
            if k == "num_classes": n[k] = 36
            else:
                try: setnc(n[k])
                except Exception: pass
    elif isinstance(n, ListConfig):
        for v in n: setnc(v)
def load(*a, **k):
    cfg = _load(*a, **k)
    if "model" not in cfg or "dataloader" not in cfg: return cfg   # sub-config via get_config
    setnc(cfg.model)
    cfg.dataloader.train.dataset.names = "fl36_train"; cfg.dataloader.test.dataset.names = "fl36_test"
    cfg.dataloader.evaluator.output_dir = os.environ["OUT"]   # writes coco_instances_results.json
    try:
        sch = cfg.lr_multiplier.scheduler
        old = list(sch.milestones); sch.milestones = [max(1, int(x / old[-1] * IT)) for x in old]   # keep proportions
    except Exception as e: print("schedule not adapted:", e)
    return cfg
LazyConfig.load = staticmethod(load)
os.chdir(DET)
import train_net
from detectron2.engine import default_argument_parser, launch
args = default_argument_parser().parse_args()
launch(train_net.main, 1, args=(args,))
