import os

import torch

CHECKPOINT_DIR = "checkpoints"


def save_checkpoint(path, **kwargs):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(kwargs, path)
    print(f"  [checkpoint] saved {path}")


def load_checkpoint(path, map_location="cpu"):
    if not os.path.isfile(path):
        return None
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    print(f"  [checkpoint] loaded {path}")
    return ckpt


def find_latest_checkpoint(checkpoint_dir):
    if not os.path.isdir(checkpoint_dir):
        return None
    files = [f for f in os.listdir(checkpoint_dir) if f.endswith(".pt")]
    if not files:
        return None
    priority = ["policy_final.pt", "joint_final.pt"]
    for name in priority:
        if name in files:
            return os.path.join(checkpoint_dir, name)
    policy_ckpts = sorted(
        [f for f in files if f.startswith("policy_iter")],
        key=lambda f: int(f.replace("policy_iter", "").replace(".pt", "")),
        reverse=True,
    )
    if policy_ckpts:
        return os.path.join(checkpoint_dir, policy_ckpts[0])
    joint_ckpts = sorted(
        [f for f in files if f.startswith("joint_epoch")],
        key=lambda f: int(f.replace("joint_epoch", "").replace(".pt", "")),
        reverse=True,
    )
    if joint_ckpts:
        return os.path.join(checkpoint_dir, joint_ckpts[0])
    return None
