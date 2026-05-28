import numpy as np
import torch
import torch.nn as nn
import wandb
from torch.utils.data import DataLoader, Dataset

from maze_env import MazeEnv
from models import MazeAutoencoder, WorldModel


# ── Data Collection ───────────────────────────────────────────────────────────
def collect_trajectories(env, num_episodes=2000, max_steps=30):
    """
    Random-policy rollout.
    Returns a list of (obs_list, action_list) episodes.
    Each episode uses a freshly generated maze (env.reset() regenerates the layout).
    """
    trajs = []

    for _ in range(num_episodes):
        obs_seq, act_seq = [], []
        obs = env.reset()
        obs_seq.append(obs.copy())

        for _ in range(max_steps):
            action = np.random.randint(env.NUM_ACTIONS)
            obs, _, done = env.step(action)
            act_seq.append(action)
            obs_seq.append(obs.copy())
            if done:
                break

        if len(act_seq) >= 2:
            trajs.append((obs_seq, act_seq))

    return trajs


# ── Dataset ───────────────────────────────────────────────────────────────────
class TrajectoryDataset(Dataset):
    """
    Sliding-window sequences of length context_len extracted from trajectories.
    Each item is:
        obs_seq      (context_len, C, H, W) — observations at t..t+L-1
        act_seq      (context_len,)          — actions taken at t..t+L-1
        next_obs_seq (context_len, C, H, W) — observations at t+1..t+L
    """

    def __init__(self, trajectories, context_len=16):
        self.windows = []

        for obs_list, act_list in trajectories:
            T = len(act_list)
            for start in range(T - context_len + 1):
                end = start + context_len
                self.windows.append(
                    (
                        np.array(obs_list[start:end], dtype=np.float32),
                        np.array(act_list[start:end], dtype=np.int64),
                        np.array(obs_list[start + 1 : end + 1], dtype=np.float32),
                    )
                )

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        obs, acts, next_obs = self.windows[idx]
        return (
            torch.from_numpy(obs),
            torch.from_numpy(acts),
            torch.from_numpy(next_obs),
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
):
    """
    Joint end-to-end training of the autoencoder and world model.

    Three losses are combined in every step:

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

    Gradient clipping (max_norm=1.0) stabilises early training when all three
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
    criterion = nn.CrossEntropyLoss()
    mse = nn.MSELoss()

    autoencoder.train()
    world_model.train()

    for epoch in range(epochs):
        total_imag_loss = 0.0
        total_recon_loss = 0.0
        total_latent_loss = 0.0
        total_imag_acc = 0.0
        total_recon_acc = 0.0
        total_norm = 0.0
        dim_stds = torch.zeros(autoencoder.latent_dim)

        for obs_seq, act_seq, next_obs_seq in loader:
            B, L, C, H, W = obs_seq.shape

            # Encode current obs — kept in graph so gradients reach the encoder
            z_seq = autoencoder.encode(obs_seq.view(B * L, C, H, W)).view(B, L, -1)

            # ── Imagination loss ──────────────────────────────────────────────
            pred_z_next, _ = world_model(z_seq, act_seq)  # (B, L, latent_dim)
            pred_obs_next = autoencoder.decode(
                pred_z_next.view(B * L, -1)
            )  # (B*L, C, H, W)
            target_next = next_obs_seq.view(B * L, C, H, W).argmax(dim=1)  # (B*L, H, W)
            imag_loss = criterion(pred_obs_next, target_next)

            # ── Latent loss (world model only — z_next detached) ──────────────
            z_next = autoencoder.encode(next_obs_seq.view(B * L, C, H, W)).view(
                B, L, -1
            )
            latent_loss = mse(pred_z_next, z_next.detach())

            # ── Reconstruction anchor ─────────────────────────────────────────
            recon_logits = autoencoder.decode(z_seq.view(B * L, -1))  # (B*L, C, H, W)
            target_curr = obs_seq.view(B * L, C, H, W).argmax(dim=1)  # (B*L, H, W)
            recon_loss = criterion(recon_logits, target_curr)

            loss = imag_loss + recon_weight * recon_loss + latent_weight * latent_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(all_params, max_norm=1.0)
            optimizer.step()

            total_imag_loss += imag_loss.item()
            total_recon_loss += recon_loss.item()
            total_latent_loss += latent_loss.item()

            with torch.no_grad():
                total_imag_acc += (
                    (pred_obs_next.argmax(dim=1) == target_next).float().mean().item()
                )
                total_recon_acc += (
                    (recon_logits.argmax(dim=1) == target_curr).float().mean().item()
                )
                z_flat = z_seq.view(B * L, -1).detach().cpu()
                total_norm += z_flat.norm(dim=1).mean().item()
                dim_stds += z_flat.std(dim=0)

        n = len(loader)
        avg_imag_loss = total_imag_loss / n
        avg_recon_loss = total_recon_loss / n
        avg_latent_loss = total_latent_loss / n
        avg_imag_acc = total_imag_acc / n
        avg_recon_acc = total_recon_acc / n
        avg_norm = total_norm / n
        mean_stds = dim_stds / n
        dead_dims = (mean_stds < 0.01).sum().item()

        wandb.log(
            {
                "train/imagination_loss": avg_imag_loss,
                "train/recon_loss": avg_recon_loss,
                "train/latent_loss": avg_latent_loss,
                "train/imagination_acc": avg_imag_acc,
                "train/recon_acc": avg_recon_acc,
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
                f"Imag acc: {avg_imag_acc:.4f} | Recon acc: {avg_recon_acc:.4f} | "
                f"Norm: {avg_norm:.3f} | Dead dims: {dead_dims}/{autoencoder.latent_dim}"
            )

    autoencoder.eval()
    world_model.eval()
    return autoencoder, world_model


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
            pred_z, _ = world_model(z_seq, a_seq)[:, -1, :]  # (1, latent_dim)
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
        num_actions=env.NUM_ACTIONS,
        num_channels=env.NUM_CELL_TYPES,
        grid_h=grid_h,
        grid_w=grid_w,
        d_model=64,
        nhead=4,
        num_layers=2,
        max_seq_len=32,
    )
    wandb.init(project="reasonerV1", config=cfg)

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
    autoencoder, world_model = train_joint(
        world_model,
        autoencoder,
        trajectories,
        context_len=cfg["context_len"],
        epochs=cfg["epochs"],
        recon_weight=cfg["recon_weight"],
        latent_weight=cfg["latent_weight"],
    )

    # ── Sanity check ──────────────────────────────────────────────────────────
    print("\nSanity check: one-step imagination vs reality")
    print("=" * 50)
    check_imagination(env, autoencoder, world_model)
