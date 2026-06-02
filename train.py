import numpy as np
import torch
import wandb

from checkpointing import CHECKPOINT_DIR, find_latest_checkpoint, load_checkpoint
from data import collect_trajectories
from maze_env import MazeEnv
from models import MazeAutoencoder, PolicyModel, WorldModel
from train_joint import train_joint
from train_policy import check_imagination, train_policy

# ── Entry Point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    torch.manual_seed(42)
    np.random.seed(42)

    env = MazeEnv()
    grid_h, grid_w = env.base_grid.shape

    cfg = dict(
        latent_dim=32,
        epochs=60,
        context_len=16,
        num_episodes=2000,
        max_steps=30,
        recon_weight=1.0,
        latent_weight=1.0,
        reward_weight=1.0,
        num_actions=env.NUM_ACTIONS,
        num_channels=env.NUM_CELL_TYPES,
        grid_h=grid_h,
        grid_w=grid_w,
        d_model=64,
        nhead=4,
        num_layers=2,
        max_seq_len=32,
        # ── Policy phase (PPO + BPTT) ─────────────────────────────────────────
        policy_iterations=500,          # iterations (each = episodes_per_iter rollouts + update)
        policy_episodes_per_iter=8,     # real episodes collected per iteration
        policy_ppo_epochs=4,            # PPO gradient epochs per iteration
        policy_gae_lambda=0.95,         # GAE λ
        policy_clip_eps=0.2,            # PPO clipping ε
        policy_max_steps=50,
        policy_lr=3e-4,
        policy_wm_lr=1e-4,
        policy_gamma=0.99,
        policy_value_weight=0.5,
        policy_entropy_weight=0.01,
        policy_log_interval=20,
        # ── Checkpointing ─────────────────────────────────────────────────────
        checkpoint_dir=CHECKPOINT_DIR,
        resume=True,  # True = auto-detect latest, str = specific path, False = fresh start
    )
    wandb.init(project="reasonerV1", config=cfg)

    checkpoint_dir = cfg["checkpoint_dir"]

    # ── Resolve resume path ───────────────────────────────────────────────────
    resume_path = None
    if cfg["resume"] is True:
        resume_path = find_latest_checkpoint(checkpoint_dir)
    elif cfg["resume"]:
        resume_path = cfg["resume"]
    ckpt = load_checkpoint(resume_path) if resume_path else None

    # ── Determine resume state ────────────────────────────────────────────────
    joint_start_epoch = 0
    joint_optimizer_state = None
    policy_start_iteration = 0
    policy_optimizer_state = None
    wm_optimizer_state = None
    skip_joint = False
    skip_policy = False

    if ckpt is not None:
        if "policy_model" in ckpt:
            skip_joint = True
            policy_start_iteration = ckpt.get("iteration", 0)
            if policy_start_iteration >= cfg["policy_iterations"]:
                skip_policy = True
                print("  Policy training already complete, skipping")
            else:
                policy_optimizer_state = ckpt.get("policy_optimizer")
                wm_optimizer_state = ckpt.get("wm_optimizer")
                print(f"  Resuming policy training from iteration {policy_start_iteration}")
        elif "autoencoder" in ckpt:
            joint_start_epoch = ckpt.get("epoch", 0)
            joint_optimizer_state = ckpt.get("optimizer")
            if joint_start_epoch >= cfg["epochs"]:
                skip_joint = True
                print("  Joint training already complete, skipping")
            else:
                print(f"  Resuming joint training from epoch {joint_start_epoch}")

    # ── Collect data ──────────────────────────────────────────────────────────
    print("Collecting data...")
    trajectories = collect_trajectories(
        env, num_episodes=cfg["num_episodes"], max_steps=cfg["max_steps"]
    )
    print(f"  Trajectories: {len(trajectories)}")

    # ── Build models ──────────────────────────────────────────────────────────
    print("\nTraining...")
    autoencoder = MazeAutoencoder(
        latent_dim=cfg["latent_dim"],
        num_channels=cfg["num_channels"],
        grid_size=cfg["grid_h"],
    )
    world_model = WorldModel(
        latent_dim=cfg["latent_dim"],
        num_actions=cfg["num_actions"],
        d_model=cfg["d_model"],
        nhead=cfg["nhead"],
        num_layers=cfg["num_layers"],
        max_seq_len=cfg["max_seq_len"],
    )

    if ckpt is not None:
        if "autoencoder" in ckpt:
            autoencoder.load_state_dict(ckpt["autoencoder"])
            world_model.load_state_dict(ckpt["world_model"])
        elif "world_model" in ckpt:
            world_model.load_state_dict(ckpt["world_model"])

    # ── Joint training ────────────────────────────────────────────────────────
    if not skip_joint:
        autoencoder, world_model = train_joint(
            world_model,
            autoencoder,
            trajectories,
            context_len=cfg["context_len"],
            epochs=cfg["epochs"],
            recon_weight=cfg["recon_weight"],
            latent_weight=cfg["latent_weight"],
            reward_weight=cfg["reward_weight"],
            start_epoch=joint_start_epoch,
            optimizer_state=joint_optimizer_state,
            checkpoint_dir=checkpoint_dir,
        )

    # ── Sanity check ──────────────────────────────────────────────────────────
    print("\nSanity check: one-step imagination vs reality")
    print("=" * 50)
    check_imagination(env, autoencoder, world_model)

    # ── Policy training ───────────────────────────────────────────────────────
    print("\nTraining policy model...")
    policy_model = PolicyModel(
        latent_dim=cfg["latent_dim"],
        num_actions=cfg["num_actions"],
        d_model=cfg["d_model"],
        nhead=cfg["nhead"],
        num_layers=cfg["num_layers"],
        max_seq_len=cfg["max_seq_len"],
    )

    if ckpt is not None and "policy_model" in ckpt:
        policy_model.load_state_dict(ckpt["policy_model"])

    if not skip_policy:
        policy_model = train_policy(
            policy_model,
            autoencoder,
            world_model,
            env,
            num_iterations=cfg["policy_iterations"],
            episodes_per_iter=cfg["policy_episodes_per_iter"],
            ppo_epochs=cfg["policy_ppo_epochs"],
            gae_lambda=cfg["policy_gae_lambda"],
            clip_eps=cfg["policy_clip_eps"],
            max_steps=cfg["policy_max_steps"],
            lr=cfg["policy_lr"],
            gamma=cfg["policy_gamma"],
            value_weight=cfg["policy_value_weight"],
            entropy_weight=cfg["policy_entropy_weight"],
            context_len=cfg["context_len"],
            wm_lr=cfg["policy_wm_lr"],
            log_interval=cfg["policy_log_interval"],
            start_iteration=policy_start_iteration,
            policy_optimizer_state=policy_optimizer_state,
            wm_optimizer_state=wm_optimizer_state,
            checkpoint_dir=checkpoint_dir,
        )
