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


# ── Policy Training (PPO + BPTT world model calibration) ─────────────────────
def train_policy(
    policy_model,
    autoencoder,
    world_model,
    env,
    num_iterations=500,         # PPO iterations; each collects episodes_per_iter rollouts
    episodes_per_iter=8,        # real episodes collected per iteration
    ppo_epochs=4,               # gradient epochs over collected batch per iteration
    mini_batch_size=32,         # steps per PPO gradient update
    max_steps=50,
    lr=3e-4,
    gamma=0.99,
    gae_lambda=0.95,
    clip_eps=0.2,
    value_weight=0.5,
    entropy_weight=0.01,
    context_len=16,
    wm_lr=1e-4,
    log_interval=10,
    start_iteration=0,
    policy_optimizer_state=None,
    wm_optimizer_state=None,
    checkpoint_dir=CHECKPOINT_DIR,
    checkpoint_interval=50,
):
    """
    PPO with imagined rollouts (Option A) and BPTT world model calibration (Option D).

    Each iteration has two phases:

    Phase 1 — Rollout collection + WM BPTT calibration:
      For each of `episodes_per_iter` episodes:
        · Policy (eval/no-grad) picks actions from the imagined latent context.
        · The world model is unrolled with the full computation graph intact —
          z_live is NOT detached between steps, so each WM call chains onto
          the previous one's output.
        · The real env is stepped in parallel; z_real is encoded and detached.
        · After the episode, a single backward() through the fully unrolled WM
          computes mean_t [MSE(pred_z_t, z_real_t) + MSE(pred_r_t, r_real_t)].
          Gradients flow back through the entire chain (BPTT), giving explicit
          multi-step calibration signal rather than independent per-step updates.
          Using .mean() instead of .sum() keeps gradient magnitude independent
          of episode length.
        · Old log-probs, values, and imagined rewards are stored (all detached)
          for PPO.

    Phase 2 — PPO update (WM frozen):
      · GAE advantages are computed across all collected episodes.
      · `ppo_epochs` sweeps over the flattened step dataset in shuffled
        mini-batches of size `mini_batch_size`, updating the policy with the
        clipped surrogate objective + value loss + entropy bonus.
      · The world model is frozen (eval mode) so importance-sampling ratios
        remain valid across all PPO epochs — this is the key correctness property
        of Option A.

    Optimizer independence: WM gradients touch only world_model params (Phase 1);
    policy gradients touch only policy_model params (Phase 2); encoder never updated.
    """
    policy_optimizer = torch.optim.Adam(policy_model.parameters(), lr=lr)
    wm_optimizer     = torch.optim.Adam(world_model.parameters(), lr=wm_lr)
    if policy_optimizer_state is not None:
        policy_optimizer.load_state_dict(policy_optimizer_state)
    if wm_optimizer_state is not None:
        wm_optimizer.load_state_dict(wm_optimizer_state)
    mse = nn.MSELoss()

    autoencoder.eval()   # encoder frozen throughout

    for iteration in range(start_iteration + 1, num_iterations + 1):

        # ── Phase 1: Rollout collection + BPTT WM calibration ────────────────
        world_model.train()
        policy_model.eval()   # stable dropout during collection; old_log_probs must be consistent

        # Accumulators for the PPO batch (across all episodes this iteration)
        all_z_seqs  = []   # list[list[Tensor(1,T,D)]] — context window at each step
        all_actions = []   # list[list[LongTensor scalar]]
        all_old_lps = []   # list[list[Tensor scalar, detached]]
        all_rewards = []   # list[list[float]] — imagined rewards
        all_values  = []   # list[list[float]] — value estimates (detached)

        iter_cal_z   = 0.0
        iter_cal_r   = 0.0
        iter_returns   = []
        iter_lengths   = []
        iter_successes = []

        for _ in range(episodes_per_iter):
            obs   = env.reset()
            obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                z0 = autoencoder.encode(obs_t)      # (1, latent_dim)

            # z_live: the running imagined latent, kept in the WM computation
            # graph across every step so BPTT propagates calibration gradients
            # through the full unrolled episode trajectory.
            z_live = z0.detach()    # seed from real obs; no grad needed at t=0

            # latent_buffer: detached copies for building the policy's context
            # window — isolates policy gradients from the WM graph entirely.
            latent_buffer = [z0.detach()]

            # Per-episode BPTT storage
            bptt_pred_zs, bptt_real_zs = [], []
            bptt_pred_rs, bptt_real_rs = [], []

            # Per-episode PPO storage
            ep_z_seqs, ep_actions, ep_old_lps = [], [], []
            ep_rewards, ep_values = [], []

            for _ in range(max_steps):
                # ── Policy context (fully detached) ──────────────────────────
                window = latent_buffer[-context_len:]
                z_seq  = torch.cat(window, dim=0).unsqueeze(0)  # (1, T, D) — detached

                with torch.no_grad():
                    act_logits, value = policy_model(z_seq)
                logits_t = act_logits[0, -1, :]   # (num_actions,)
                value_t  = value[0, -1, 0]         # scalar

                dist   = torch.distributions.Categorical(logits=logits_t)
                action = dist.sample()

                # ── WM imagined step: z_live stays IN graph for BPTT ─────────
                z_in = z_live.unsqueeze(0)          # (1, 1, latent_dim)
                a_in = action.view(1, 1)
                pred_z_next, pred_r = world_model(z_in, a_in)  # (1,1,D), (1,1,1) — in graph

                # ── Real env step ─────────────────────────────────────────────
                real_obs, real_reward, real_done = env.step(action.item())
                real_obs_t = torch.tensor(real_obs, dtype=torch.float32).unsqueeze(0)
                with torch.no_grad():
                    z_real_next = autoencoder.encode(real_obs_t)    # (1, D) — detached

                # Accumulate BPTT targets (pred stays in graph; real is detached)
                bptt_pred_zs.append(pred_z_next.squeeze(0))        # (1, D) in graph
                bptt_real_zs.append(z_real_next.detach())
                bptt_pred_rs.append(pred_r.view(1))                 # (1,) in graph
                bptt_real_rs.append(torch.tensor([real_reward], dtype=torch.float32))

                # Advance z_live through the WM output — clamp for stability but
                # keep in graph so the next WM call chains onto this one (BPTT).
                z_live = pred_z_next[0].clamp(-10.0, 10.0)         # (1, D) — in graph

                # Advance the detached buffer for the policy
                latent_buffer.append(z_live.detach())

                imagined_reward = pred_r[0, 0, 0].item()

                # Store for PPO (all detached — no grad entanglement with WM)
                ep_z_seqs.append(z_seq)
                ep_actions.append(action.detach())
                ep_old_lps.append(dist.log_prob(action).detach())
                ep_rewards.append(imagined_reward)
                ep_values.append(value_t.item())

                if imagined_reward > 0.5 or real_done:
                    break

            T = len(ep_actions)

            # ── Single BPTT backward through the unrolled WM ──────────────────
            # Each pred_z_t was computed from the previous z_live, which was
            # computed from pred_z_{t-1}, forming a chain from z_0 through all
            # T world model calls. A single backward() here propagates
            # multi-step calibration gradients through the full chain at once.
            bptt_z_loss = torch.stack(
                [mse(pz, rz) for pz, rz in zip(bptt_pred_zs, bptt_real_zs)]
            ).mean()   # .mean() keeps gradient magnitude independent of episode length
            bptt_r_loss = torch.stack(
                [mse(pr, rr) for pr, rr in zip(bptt_pred_rs, bptt_real_rs)]
            ).mean()
            bptt_loss = bptt_z_loss + bptt_r_loss

            wm_optimizer.zero_grad()
            bptt_loss.backward()
            torch.nn.utils.clip_grad_norm_(world_model.parameters(), max_norm=1.0)
            wm_optimizer.step()

            iter_cal_z += bptt_z_loss.item() / T
            iter_cal_r += bptt_r_loss.item() / T

            all_z_seqs.append(ep_z_seqs)
            all_actions.append(ep_actions)
            all_old_lps.append(ep_old_lps)
            all_rewards.append(ep_rewards)
            all_values.append(ep_values)

            iter_returns.append(sum(ep_rewards))
            iter_lengths.append(T)
            iter_successes.append(float(ep_rewards[-1] > 0.5))

        # ── Phase 2: GAE + PPO update (WM frozen) ────────────────────────────
        world_model.eval()
        policy_model.train()

        # Compute GAE advantages per episode, then flatten into one step dataset
        flat_z_seqs, flat_actions, flat_old_lps = [], [], []
        flat_advantages, flat_returns = [], []

        for ep_idx in range(episodes_per_iter):
            ep_rewards = all_rewards[ep_idx]
            ep_values  = all_values[ep_idx]
            T = len(ep_rewards)

            advantages = torch.zeros(T)
            gae = 0.0
            for t in reversed(range(T)):
                v_next = ep_values[t + 1] if t + 1 < T else 0.0
                delta  = ep_rewards[t] + gamma * v_next - ep_values[t]
                gae    = delta + gamma * gae_lambda * gae
                advantages[t] = gae

            returns = advantages + torch.tensor(ep_values, dtype=torch.float32)
            if T > 1:
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            flat_z_seqs.extend(all_z_seqs[ep_idx])
            flat_actions.extend(all_actions[ep_idx])
            flat_old_lps.extend(all_old_lps[ep_idx])
            flat_advantages.append(advantages)
            flat_returns.append(returns)

        flat_actions    = torch.stack(flat_actions)       # (N,)
        flat_old_lps    = torch.stack(flat_old_lps)      # (N,)
        flat_advantages = torch.cat(flat_advantages)     # (N,)
        flat_returns    = torch.cat(flat_returns)        # (N,)
        N = len(flat_z_seqs)

        total_policy_loss = total_value_loss = total_entropy = 0.0
        num_updates = 0

        for _ in range(ppo_epochs):
            perm = torch.randperm(N)
            # Process in mini-batches to reduce gradient variance and improve throughput
            for mb_start in range(0, N, mini_batch_size):
                mb_indices = perm[mb_start : mb_start + mini_batch_size]

                mb_policy_loss = mb_value_loss = mb_entropy = torch.tensor(0.0)
                for idx in mb_indices:
                    z_seq  = flat_z_seqs[idx]       # (1, T, D) — detached
                    action = flat_actions[idx]
                    old_lp = flat_old_lps[idx]
                    adv    = flat_advantages[idx]
                    ret    = flat_returns[idx]

                    act_logits, value = policy_model(z_seq)
                    logits_t = act_logits[0, -1, :]
                    value_t  = value[0, -1, 0]

                    dist_new = torch.distributions.Categorical(logits=logits_t)
                    new_lp   = dist_new.log_prob(action)
                    entropy  = dist_new.entropy()

                    ratio = torch.exp(new_lp - old_lp)
                    surr1 = ratio * adv
                    surr2 = ratio.clamp(1 - clip_eps, 1 + clip_eps) * adv

                    mb_policy_loss = mb_policy_loss + (-torch.min(surr1, surr2))
                    mb_value_loss  = mb_value_loss  + nn.functional.mse_loss(value_t, ret)
                    mb_entropy     = mb_entropy     + entropy

                mb_size = len(mb_indices)
                loss = (
                    mb_policy_loss / mb_size
                    + value_weight  * (mb_value_loss  / mb_size)
                    - entropy_weight * (mb_entropy / mb_size)
                )

                policy_optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy_model.parameters(), max_norm=0.5)
                policy_optimizer.step()

                total_policy_loss += mb_policy_loss.item() / mb_size
                total_value_loss  += mb_value_loss.item()  / mb_size
                total_entropy     += mb_entropy.item()     / mb_size
                num_updates       += 1

        N_updates   = num_updates
        avg_return  = sum(iter_returns)   / episodes_per_iter
        avg_length  = sum(iter_lengths)   / episodes_per_iter
        avg_success = sum(iter_successes) / episodes_per_iter
        avg_cal_z   = iter_cal_z          / episodes_per_iter
        avg_cal_r   = iter_cal_r          / episodes_per_iter

        wandb.log(
            {
                "policy/iteration":       iteration,
                "policy/imagined_return": avg_return,
                "policy/length":          avg_length,
                "policy/success_rate":    avg_success,
                "policy/policy_loss":     total_policy_loss / N_updates,
                "policy/value_loss":      total_value_loss  / N_updates,
                "policy/entropy":         total_entropy     / N_updates,
                "policy/cal_z_loss":      avg_cal_z,
                "policy/cal_r_loss":      avg_cal_r,
            }
        )

        if iteration % log_interval == 0:
            print(
                f"  Iter {iteration:5d} | "
                f"Return: {avg_return:.3f} | "
                f"Length: {avg_length:.1f} | "
                f"Success: {avg_success:.2f} | "
                f"π loss: {total_policy_loss/N_updates:.4f} | "
                f"V loss: {total_value_loss/N_updates:.4f} | "
                f"H: {total_entropy/N_updates:.4f} | "
                f"Cal z: {avg_cal_z:.4f}"
            )

        if iteration % checkpoint_interval == 0:
            save_checkpoint(
                os.path.join(checkpoint_dir, f"policy_iter{iteration}.pt"),
                policy_model=policy_model.state_dict(),
                world_model=world_model.state_dict(),
                policy_optimizer=policy_optimizer.state_dict(),
                wm_optimizer=wm_optimizer.state_dict(),
                iteration=iteration,
            )

    save_checkpoint(
        os.path.join(checkpoint_dir, "policy_final.pt"),
        policy_model=policy_model.state_dict(),
        world_model=world_model.state_dict(),
        policy_optimizer=policy_optimizer.state_dict(),
        wm_optimizer=wm_optimizer.state_dict(),
        iteration=num_iterations,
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
