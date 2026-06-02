import os

import numpy as np
import torch
import torch.nn as nn
import wandb

from checkpointing import CHECKPOINT_DIR, save_checkpoint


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

        avg_return  = sum(iter_returns)   / episodes_per_iter
        avg_length  = sum(iter_lengths)   / episodes_per_iter
        avg_success = sum(iter_successes) / episodes_per_iter
        avg_cal_z   = iter_cal_z          / episodes_per_iter
        avg_cal_r   = iter_cal_r          / episodes_per_iter

        wandb.log(
            {
                "rollout/iteration":    iteration,
                "rollout/return":       avg_return,
                "rollout/length":       avg_length,
                "rollout/success_rate": avg_success,
                "rollout/cal_z_loss":   avg_cal_z,
                "rollout/cal_r_loss":   avg_cal_r,
            }
        )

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

        wandb.log(
            {
                "policy/iteration":   iteration,
                "policy/policy_loss": total_policy_loss / N_updates,
                "policy/value_loss":  total_value_loss  / N_updates,
                "policy/entropy":     total_entropy     / N_updates,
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
