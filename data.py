import numpy as np
import torch
from torch.utils.data import Dataset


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
