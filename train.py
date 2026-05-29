import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import wandb
from torch.utils.data import DataLoader, Dataset

from maze_env import MazeEnv
from models import MazeAutoencoder, PolicyModel, WorldModel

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


# ── Data Collection ───────────────────────────────────────────────────────────
def collect_trajectories(env, num_episodes=2000, max_steps=30):
    """
    Random-policy rollout.
    Returns a list of (obs_list, action_list, reward_list) episodes.
    Each episode uses a freshly generated maze (env.reset() regenerates the layout).
    """
    trajs = []

    for _ in range(num_episodes):
        obs_seq, act_seq, rew_seq = [], [], []
        obs = env.reset()
        obs_seq.append(obs.copy())

        for _ in range(max_steps):
            action = np.random.randint(env.NUM_ACTIONS)
            obs, reward, done = env.step(action)
            act_seq.append(action)
            rew_seq.append(reward)
            obs_seq.append(obs.copy())
            if done:
                break

        if len(act_seq) >= 2:
            trajs.append((obs_seq, act_seq, rew_seq))

    return trajs


# ── Dataset ───────────────────────────────────────────────────────────────────
class TrajectoryDataset(Dataset):
    """
    Sliding-window sequences of length context_len extracted from trajectories.
    Each item is:
        obs_seq      (context_len, C, H, W) — observations at t..t+L-1
        act_seq      (context_len,)          — actions taken at t..t+L-1
        next_obs_seq (context_len, C, H, W) — observations at t+1..t+L
        rew_seq      (context_len,)          — rewards received at t..t+L-1
    """

    def __init__(self, trajectories, context_len=16):
        self.windows = []

        for obs_list, act_list, rew_list in trajectories:
            T = len(act_list)
            for start in range(T - context_len + 1):
                end = start + context_len
                self.windows.append(
                    (
                        np.array(obs_list[start:end], dtype=np.float32),
                        np.array(act_list[start:end], dtype=np.int64),
                        np.array(obs_list[start + 1 : end + 1], dtype=np.float32),
                        np.array(rew_list[start:end], dtype=np.float32),
                    )
                )

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        obs, acts, next_obs, rews = self.windows[idx]
        return (
            torch.from_numpy(obs),
            torch.from_numpy(acts),
            torch.from_numpy(next_obs),
            torch.from_numpy(rews),
        )


# ── Training ──────────────────────────────────────────────────────────────────
def train_joint(
    world_model,
    autoencoder,
    trajectories,
    context_len=16,
    epochs=100,
    batch_size=32,
    lr=1e-4,
    recon_weight=1.0,
    latent_weight=1.0,
    reward_weight=1.0,
    start_epoch=0,
    optimizer_state=None,
    checkpoint_dir=CHECKPOINT_DIR,
    checkpoint_interval=20,
):
    """
    Joint end-to-end training of the autoencoder and world model.

    Four losses are combined in every step:

      Imagination loss  — CrossEntropy(decoder(world_model(encoder(obs_t), a)), obs_t+1)
        Trains the full pipeline end-to-end. Pulls the latent space so that
        transitions are geometrically coherent: the encoder, world model, and
        decoder must all agree on what the next observation looks like.

      Reconstruction anchor — CrossEntropy(decoder(encoder(obs_t)), obs_t)
        Prevents the encoder from drifting so far that reconstruction breaks.
        Reuses the z_seq already computed for the imagination path — no extra
        encode call.

      Latent loss  — MSE(pred_z_next, encoder(next_obs).detach())
        Direct supervision for the world model: stay close to the encoder's
        actual output. z_next is detached so the encoder is not pulled toward
        the world model's predictions — the world model chases the encoder,
        not vice versa.

      Reward loss  — MSE(pred_r, actual_r)
        Trains the world model's reward head to predict the scalar reward
        received after taking the action at each timestep.

    Gradient clipping (max_norm=1.0) stabilises early training when all four
    components start from random initialisation simultaneously.
    """
    dataset = TrajectoryDataset(trajectories, context_len=context_len)
    if len(dataset) == 0:
        raise ValueError(
            f"No complete windows of length {context_len} found. "
            "Collect longer trajectories or reduce context_len."
        )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    all_params = list(autoencoder.parameters()) + list(world_model.parameters())
    optimizer = torch.optim.Adam(all_params, lr=lr)
    if optimizer_state is not None:
        optimizer.load_state_dict(optimizer_state)
    criterion = nn.CrossEntropyLoss()
    mse = nn.MSELoss()

    autoencoder.train()
    world_model.train()

    for epoch in range(start_epoch, epochs):
        total_imag_loss = 0.0
        total_recon_loss = 0.0
        total_latent_loss = 0.0
        total_reward_loss = 0.0
        total_imag_acc = 0.0
        total_recon_acc = 0.0
        total_latent_acc = 0.0
        total_norm = 0.0
        dim_stds = torch.zeros(autoencoder.latent_dim)

        for obs_seq, act_seq, next_obs_seq, rew_seq in loader:
            B, L, C, H, W = obs_seq.shape

            # Encode current obs — kept in graph so gradients reach the encoder
            z_seq = autoencoder.encode(obs_seq.view(B * L, C, H, W)).view(B, L, -1)

            # ── Imagination loss ──────────────────────────────────────────────
            pred_z_next, pred_r = world_model(z_seq, act_seq)  # (B, L, latent_dim), (B, L, 1)
            pred_obs_next = autoencoder.decode(
                pred_z_next.view(B * L, -1)
            )  # (B*L, C, H, W)
            target_next = next_obs_seq.view(B * L, C, H, W).argmax(dim=1)  # (B*L, H, W)
            imag_loss = criterion(pred_obs_next, target_next)

            # ── Reward loss ───────────────────────────────────────────────────
            reward_loss = mse(pred_r.squeeze(-1), rew_seq)  # (B, L) vs (B, L)

            # ── Latent loss (world model — z_next detached) ───────────────────
            z_next = autoencoder.encode(next_obs_seq.view(B * L, C, H, W)).view(
                B, L, -1
            )
            latent_loss = mse(pred_z_next, z_next.detach())

            # ── Reconstruction anchor (autoencoder) ───────────────────────────
            recon_logits = autoencoder.decode(z_seq.view(B * L, -1))  # (B*L, C, H, W)
            target_curr = obs_seq.view(B * L, C, H, W).argmax(dim=1)  # (B*L, H, W)
            recon_loss = criterion(recon_logits, target_curr)

            loss = (
                imag_loss
                + recon_weight * recon_loss
                + latent_weight * latent_loss
                + reward_weight * reward_loss
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0)
            optimizer.step()

            total_imag_loss += imag_loss.item()
            total_recon_loss += recon_loss.item()
            total_latent_loss += latent_loss.item()
            total_reward_loss += reward_loss.item()

            with torch.no_grad():
                total_imag_acc += (
                    (pred_obs_next.argmax(dim=1) == target_next).float().mean().item()
                )
                total_recon_acc += (
                    (recon_logits.argmax(dim=1) == target_curr).float().mean().item()
                )
                cos_sim = F.cosine_similarity(pred_z_next, z_next, dim=-1)
                total_latent_acc += cos_sim.mean().item()
                z_flat = z_seq.view(B * L, -1).detach().cpu()
                total_norm += z_flat.norm(dim=1).mean().item()
                dim_stds += z_flat.std(dim=0)

        n = len(loader)
        avg_imag_loss = total_imag_loss / n
        avg_recon_loss = total_recon_loss / n
        avg_latent_loss = total_latent_loss / n
        avg_reward_loss = total_reward_loss / n
        avg_imag_acc = total_imag_acc / n
        avg_recon_acc = total_recon_acc / n
        avg_latent_acc = total_latent_acc / n
        avg_norm = total_norm / n
        mean_stds = dim_stds / n
        dead_dims = (mean_stds < 0.01).sum().item()

        wandb.log(
            {
                "train/imagination_loss": avg_imag_loss,
                "train/recon_loss": avg_recon_loss,
                "train/latent_loss": avg_latent_loss,
                "train/reward_loss": avg_reward_loss,
                "train/imagination_acc": avg_imag_acc,
                "train/recon_acc": avg_recon_acc,
                "train/latent_acc": avg_latent_acc,
                "train/epoch": epoch + 1,
                "latent/mean_norm": avg_norm,
                "latent/mean_dim_std": mean_stds.mean().item(),
                "latent/dead_dims": dead_dims,
            }
        )

        if (epoch + 1) % 10 == 0:
            print(
                f"  Epoch {epoch + 1:3d} | "
                f"Imag loss: {avg_imag_loss:.4f} | Latent loss: {avg_latent_loss:.4f} | "
                f"Reward loss: {avg_reward_loss:.4f} | "
                f"Imag acc: {avg_imag_acc:.4f} | Recon acc: {avg_recon_acc:.4f} | Latent acc: {avg_latent_acc:.4f} | "
                f"Norm: {avg_norm:.3f} | Dead dims: {dead_dims}/{autoencoder.latent_dim}"
            )

        if (epoch + 1) % checkpoint_interval == 0:
            save_checkpoint(
                os.path.join(checkpoint_dir, f"joint_epoch{epoch + 1}.pt"),
                autoencoder=autoencoder.state_dict(),
                world_model=world_model.state_dict(),
                optimizer=optimizer.state_dict(),
                epoch=epoch + 1,
            )

    save_checkpoint(
        os.path.join(checkpoint_dir, "joint_final.pt"),
        autoencoder=autoencoder.state_dict(),
        world_model=world_model.state_dict(),
        optimizer=optimizer.state_dict(),
        epoch=epochs,
    )

    autoencoder.eval()
    world_model.eval()
    return autoencoder, world_model


# ── Policy Training (REINFORCE + value baseline, imagined rollouts) ───────────
def train_policy(
    policy_model,
    autoencoder,
    world_model,
    env,
    num_episodes=2000,
    max_steps=50,
    lr=3e-4,
    gamma=0.99,
    value_weight=0.5,
    entropy_weight=0.01,
    context_len=16,
    wm_lr=1e-4,
    log_interval=100,
    start_episode=0,
    policy_optimizer_state=None,
    wm_optimizer_state=None,
    checkpoint_dir=CHECKPOINT_DIR,
    checkpoint_interval=500,
):
    """
    On-policy REINFORCE with imagined rollouts and online world model calibration.

    The autoencoder encoder is frozen throughout. The world model is finetuned
    online via a per-step calibration loss against real environment transitions.

    Each episode step:
      1. Policy picks an action from the current imagined latent context.
      2. Imagined: world model predicts (z_next, r) — used as the REINFORCE reward
         and to advance the latent context (policy trains entirely in imagination).
      3. Real: the same action is applied to the real env to get (obs_next, r_real).
      4. Calibration loss — MSE(pred_z_next, encode(obs_next)) + MSE(pred_r, r_real)
         is backpropped through the world model only, keeping it grounded as the
         policy shifts the visited state distribution.

    The two optimizers don't interfere: calibration gradients touch only
    world_model params; REINFORCE gradients touch only policy_model params
    (the latent context is always built from detached tensors).

    Losses per episode:
      Policy loss    — -log π(a|z) * (G_t - V(z).detach())   [REINFORCE]
      Value loss     — MSE(V(z), G_t)                          [baseline]
      Entropy bonus  — -H[π(·|z)]                             [exploration]
      Calibration    — MSE(pred_z, z_real) + MSE(pred_r, r_real) per step [world model]
    """
    policy_optimizer = torch.optim.Adam(policy_model.parameters(), lr=lr)
    wm_optimizer     = torch.optim.Adam(world_model.parameters(), lr=wm_lr)
    if policy_optimizer_state is not None:
        policy_optimizer.load_state_dict(policy_optimizer_state)
    if wm_optimizer_state is not None:
        wm_optimizer.load_state_dict(wm_optimizer_state)
    mse = nn.MSELoss()

    autoencoder.eval()   # encoder frozen throughout
    world_model.train()  # world model updated by calibration loss
    policy_model.train()

    for episode in range(start_episode + 1, num_episodes + 1):
        # Encode the real initial observation to seed the imagination
        obs = env.reset()
        obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)  # (1, C, H, W)
        with torch.no_grad():
            z = autoencoder.encode(obs_t)  # (1, latent_dim)

        latent_buffer = [z.detach()]  # rolling window; gradients flow through policy only
        log_probs, values, rewards, entropies = [], [], [], []
        ep_cal_z_loss = 0.0
        ep_cal_r_loss = 0.0

        for _ in range(max_steps):
            # Build context window — at most context_len recent latents
            window = latent_buffer[-context_len:]
            z_seq = torch.cat(window, dim=0).unsqueeze(0)  # (1, T, latent_dim)

            act_logits, value = policy_model(z_seq)   # (1,T,A), (1,T,1)
            # Use only the prediction at the last (current) timestep
            logits_t = act_logits[0, -1, :]           # (num_actions,)
            value_t  = value[0, -1, 0]                # scalar

            dist = torch.distributions.Categorical(logits=logits_t)
            action = dist.sample()

            log_probs.append(dist.log_prob(action))
            values.append(value_t)
            entropies.append(dist.entropy())

            # ── Imagined + real transition in parallel ────────────────────────
            z_cur = latent_buffer[-1]           # (1, latent_dim)
            z_in  = z_cur.unsqueeze(0)          # (1, 1, latent_dim)
            a_in  = action.view(1, 1)           # (1, 1)

            # Imagined (with grad so calibration loss can backprop)
            pred_z_next, pred_r = world_model(z_in, a_in)  # (1,1,latent_dim), (1,1,1)

            # Real env step
            real_obs, real_reward, real_done = env.step(action.item())
            real_obs_t = torch.tensor(real_obs, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                z_real_next = autoencoder.encode(real_obs_t)  # (1, latent_dim)

            # ── World model calibration loss (per step) ─────────────────────
            cal_z_loss = mse(pred_z_next.squeeze(0), z_real_next.detach())
            cal_r_loss = mse(pred_r.squeeze(), torch.tensor(real_reward))
            cal_loss   = cal_z_loss + cal_r_loss
            wm_optimizer.zero_grad()
            cal_loss.backward()
            torch.nn.utils.clip_grad_norm_(world_model.parameters(), max_norm=1.0)
            wm_optimizer.step()

            ep_cal_z_loss += cal_z_loss.item()
            ep_cal_r_loss += cal_r_loss.item()

            # Advance imagined context (detached — policy gradients are independent)
            # Clamp to prevent unbounded world-model outputs from compounding
            # into NaN over successive rollout steps.
            z_next = pred_z_next[0].detach().clamp(-10.0, 10.0)  # (1, latent_dim)
            reward = pred_r[0, 0, 0].item()     # imagined reward for REINFORCE

            latent_buffer.append(z_next)
            rewards.append(reward)

            if reward > 0.5 or real_done:
                break

        # ── Compute discounted returns ────────────────────────────────────────
        T = len(rewards)
        returns = torch.zeros(T)
        G = 0.0
        for t in reversed(range(T)):
            G = rewards[t] + gamma * G
            returns[t] = G

        if T > 1:
            returns = (returns - returns.mean()) / (returns.std() + 1e-8)

        # ── Policy losses ────────────────────────────────────────────────
        log_probs_t = torch.stack(log_probs)   # (T,)
        values_t    = torch.stack(values)      # (T,)
        entropies_t = torch.stack(entropies)   # (T,)

        advantage   = returns - values_t.detach()
        policy_loss = -(log_probs_t * advantage).mean()
        value_loss  = nn.functional.mse_loss(values_t, returns)
        entropy_loss = -entropies_t.mean()

        loss = policy_loss + value_weight * value_loss + entropy_weight * entropy_loss

        policy_optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy_model.parameters(), max_norm=1.0)
        policy_optimizer.step()

        ep_return  = sum(rewards)
        ep_length  = T
        ep_success = float(rewards[-1] > 0.5)
        avg_cal_z  = ep_cal_z_loss / T
        avg_cal_r  = ep_cal_r_loss / T

        wandb.log(
            {
                "policy/episode": episode,
                "policy/imagined_return": ep_return,
                "policy/length": ep_length,
                "policy/imagined_success": ep_success,
                "policy/policy_loss": policy_loss.item(),
                "policy/value_loss": value_loss.item(),
                "policy/entropy": entropies_t.mean().item(),
                "policy/cal_z_loss": avg_cal_z,
                "policy/cal_r_loss": avg_cal_r,
            }
        )

        if episode % log_interval == 0:
            print(
                f"  Episode {episode:5d} | Imag return: {ep_return:.3f} | "
                f"Length: {ep_length:3d} | Imag success: {ep_success:.0f} | "
                f"π loss: {policy_loss.item():.4f} | V loss: {value_loss.item():.4f} | "
                f"Cal z: {avg_cal_z:.4f} | Cal r: {avg_cal_r:.4f}"
            )

        if episode % checkpoint_interval == 0:
            save_checkpoint(
                os.path.join(checkpoint_dir, f"policy_ep{episode}.pt"),
                policy_model=policy_model.state_dict(),
                world_model=world_model.state_dict(),
                policy_optimizer=policy_optimizer.state_dict(),
                wm_optimizer=wm_optimizer.state_dict(),
                episode=episode,
            )

    save_checkpoint(
        os.path.join(checkpoint_dir, "policy_final.pt"),
        policy_model=policy_model.state_dict(),
        world_model=world_model.state_dict(),
        policy_optimizer=policy_optimizer.state_dict(),
        wm_optimizer=wm_optimizer.state_dict(),
        episode=num_episodes,
    )

    policy_model.eval()
    world_model.eval()
    return policy_model


# ── Sanity Check ──────────────────────────────────────────────────────────────
def check_imagination(env, autoencoder, world_model):
    """
    One-step imagination: encode current obs, predict next latent,
    decode it, and compare to the real next obs.
    """
    action_names = ["up", "down", "left", "right"]
    obs = env.reset()

    print("Current state:")
    env.render()

    matches = {}
    for action in range(env.NUM_ACTIONS):
        with torch.no_grad():
            obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)  # (1, C, H, W)
            z = autoencoder.encode(obs_t)  # (1, latent_dim)
            z_seq = z.unsqueeze(1)  # (1, 1, latent_dim)
            a_seq = torch.tensor([[action]])  # (1, 1)
            pred_z, _ = world_model(z_seq, a_seq)
            pred_z = pred_z[:, -1, :]  # (1, latent_dim)
            pred_logits = autoencoder.decode(pred_z)  # (1, C, H, W)
            pred_grid = pred_logits.argmax(dim=1).squeeze().numpy()  # (H, W)

        env_copy = env.clone()
        env_copy.step(action)
        real_grid = env_copy._get_obs().argmax(axis=0)

        match = np.array_equal(pred_grid, real_grid)
        matches[action_names[action]] = int(match)
        symbols = {0: ".", 1: "W", 2: "A", 3: "G"}

        print(f"Action: {action_names[action]}  |  Match: {match}")
        print("  Imagined:               Real:")
        for i in range(len(real_grid)):
            pred_row = " ".join(symbols[int(v)] for v in pred_grid[i])
            real_row = " ".join(symbols[int(v)] for v in real_grid[i])
            print(f"  {pred_row}     {real_row}")
        print()

    accuracy = sum(matches.values()) / len(matches)
    wandb.log(
        {
            "eval/imagination_accuracy": accuracy,
            **{f"eval/match_{name}": v for name, v in matches.items()},
        }
    )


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
        [f for f in files if f.startswith("policy_ep")],
        key=lambda f: int(f.replace("policy_ep", "").replace(".pt", "")),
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
        # ── Policy phase ──────────────────────────────────────────────────────
        policy_episodes=3000,
        policy_max_steps=50,
        policy_lr=3e-4,
        policy_wm_lr=1e-4,
        policy_gamma=0.99,
        policy_value_weight=0.5,
        policy_entropy_weight=0.01,
        policy_log_interval=200,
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
    policy_start_episode = 0
    policy_optimizer_state = None
    wm_optimizer_state = None
    skip_joint = False
    skip_policy = False

    if ckpt is not None:
        if "policy_model" in ckpt:
            skip_joint = True
            policy_start_episode = ckpt.get("episode", 0)
            policy_optimizer_state = ckpt.get("policy_optimizer")
            wm_optimizer_state = ckpt.get("wm_optimizer")
            print(f"  Resuming policy training from episode {policy_start_episode}")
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

    # ── Joint training ────────────────────────────────────────────────────────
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
            num_episodes=cfg["policy_episodes"],
            max_steps=cfg["policy_max_steps"],
            lr=cfg["policy_lr"],
            gamma=cfg["policy_gamma"],
            value_weight=cfg["policy_value_weight"],
            entropy_weight=cfg["policy_entropy_weight"],
            context_len=cfg["context_len"],
            wm_lr=cfg["policy_wm_lr"],
            log_interval=cfg["policy_log_interval"],
            start_episode=policy_start_episode,
            policy_optimizer_state=policy_optimizer_state,
            wm_optimizer_state=wm_optimizer_state,
            checkpoint_dir=checkpoint_dir,
        )
