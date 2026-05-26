import numpy as np
import torch
import torch.nn as nn
import wandb
from torch.utils.data import DataLoader, Dataset

from maze_env import MazeEnv
from models import MazeAutoencoder, WorldModel

# ── Data Collection ───────────────────────────────────────────────────────────


def collect_transitions(env, num_steps=20000):
    """
    Random-policy rollout.
    Returns a flat list of (obs, action, next_obs) tuples.
    Used to train the autoencoder — it just needs diverse observations.
    """
    data = []
    obs = env.reset()

    for _ in range(num_steps):
        action = np.random.randint(env.NUM_ACTIONS)
        next_obs, _, done = env.step(action)
        data.append((obs.copy(), action, next_obs.copy()))
        obs = next_obs if not done else env.reset()

    return data


def collect_trajectories(env, num_episodes=1000, max_steps=30):
    """
    Random-policy rollout.
    Returns a list of (obs_list, action_list) episodes.
    Used to train the world model — it needs sequential structure.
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


# ── Datasets ──────────────────────────────────────────────────────────────────


class ObsDataset(Dataset):
    """All unique observations from transitions, for autoencoder training."""

    def __init__(self, transitions):
        obs = [t[0] for t in transitions] + [t[2] for t in transitions]
        self.obs = torch.tensor(np.array(obs), dtype=torch.float32)

    def __len__(self):
        return len(self.obs)

    def __getitem__(self, idx):
        return self.obs[idx]


class TrajectoryDataset(Dataset):
    """
    Sliding-window sequences of length context_len extracted from trajectories.
    Each item is:
        obs_seq      (context_len, 4, 5, 5) — observations at t..t+L-1
        act_seq      (context_len,)          — actions taken at t..t+L-1
        next_obs_seq (context_len, 4, 5, 5) — observations at t+1..t+L
    """

    def __init__(self, trajectories, context_len=16):
        self.windows = []

        for obs_list, act_list in trajectories:
            T = len(act_list)
            # Only take complete windows of exactly context_len steps
            for start in range(T - context_len + 1):
                end = start + context_len
                self.windows.append(
                    (
                        np.array(obs_list[start:end], dtype=np.float32),  # (L, 4, 5, 5)
                        np.array(act_list[start:end], dtype=np.int64),  # (L,)
                        np.array(
                            obs_list[start + 1 : end + 1], dtype=np.float32
                        ),  # (L, 4, 5, 5)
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


# ── Training Loops ────────────────────────────────────────────────────────────


def train_autoencoder(autoencoder, transitions, epochs=50, batch_size=64, lr=1e-4):
    """
    Train the autoencoder to reconstruct grid observations.
    CrossEntropyLoss: each of the 25 cells is a 4-class prediction.
    """
    loader = DataLoader(ObsDataset(transitions), batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(autoencoder.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    autoencoder.train()
    for epoch in range(epochs):
        total_loss = 0.0
        total_acc = 0.0
        total_norm = 0.0
        dim_stds = torch.zeros(autoencoder.latent_dim)

        for batch in loader:  # (B, 4, 5, 5)
            logits, z = autoencoder(batch)  # logits: (B, 4, 5, 5), z: (B, latent_dim)
            target = batch.argmax(dim=1)  # (B, 5, 5)  class index per cell

            loss = criterion(logits, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            total_acc += (logits.argmax(dim=1) == target).float().mean().item()
            with torch.no_grad():
                total_norm += z.norm(dim=1).mean().item()
                dim_stds += z.std(dim=0).cpu()

        avg_loss = total_loss / len(loader)
        avg_acc = total_acc / len(loader)
        avg_norm = total_norm / len(loader)
        mean_stds = dim_stds / len(loader)
        dead_dims = (mean_stds < 0.01).sum().item()
        wandb.log(
            {
                "autoencoder/loss": avg_loss,
                "autoencoder/accuracy": avg_acc,
                "autoencoder/epoch": epoch + 1,
                "latent/mean_norm": avg_norm,
                "latent/mean_dim_std": mean_stds.mean().item(),
                "latent/dead_dims": dead_dims,
            }
        )
        if (epoch + 1) % 10 == 0:
            print(
                f"  [Autoencoder] Epoch {epoch + 1:3d} | Loss: {avg_loss:.4f} | Acc: {avg_acc:.4f} | "
                f"Norm: {avg_norm:.3f} | Dead dims: {dead_dims}/{autoencoder.latent_dim}"
            )

    autoencoder.eval()
    return autoencoder


def train_world_model(
    world_model,
    autoencoder,
    trajectories,
    context_len=16,
    epochs=50,
    batch_size=32,
    lr=1e-4,
):
    """
    Train the transformer world model to predict next latent states.
    The autoencoder is frozen — we encode observations and train on latent MSE.
    """
    dataset = TrajectoryDataset(trajectories, context_len=context_len)
    if len(dataset) == 0:
        raise ValueError(
            f"No complete windows of length {context_len} found. "
            "Collect longer trajectories or reduce context_len."
        )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(world_model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    world_model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        total_acc = 0.0
        total_norm = 0.0
        dim_stds = torch.zeros(world_model.latent_dim)

        for obs_seq, act_seq, next_obs_seq in loader:
            # obs_seq:      (B, L, C, H, W)
            # act_seq:      (B, L)
            # next_obs_seq: (B, L, C, H, W)
            B, L = act_seq.shape
            C, H, W = obs_seq.shape[2:]

            # Encode with frozen autoencoder
            with torch.no_grad():
                z_seq = autoencoder.encode(obs_seq.view(B * L, C, H, W)).view(B, L, -1)
                z_next = autoencoder.encode(next_obs_seq.view(B * L, C, H, W)).view(
                    B, L, -1
                )

            pred_z = world_model(z_seq, act_seq)  # (B, L, latent_dim)
            loss = criterion(pred_z, z_next)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

            with torch.no_grad():
                pred_grid = autoencoder.decode(pred_z.detach().view(B * L, -1)).argmax(
                    dim=1
                )
                real_grid = autoencoder.decode(z_next.view(B * L, -1)).argmax(dim=1)
                total_acc += (pred_grid == real_grid).float().mean().item()
                z_flat = z_next.view(B * L, -1).cpu()
                total_norm += z_flat.norm(dim=1).mean().item()
                dim_stds += z_flat.std(dim=0)

        avg_loss = total_loss / len(loader)
        avg_acc = total_acc / len(loader)
        avg_norm = total_norm / len(loader)
        mean_stds = dim_stds / len(loader)
        dead_dims = (mean_stds < 0.01).sum().item()
        wandb.log(
            {
                "world_model/loss": avg_loss,
                "world_model/accuracy": avg_acc,
                "world_model/epoch": epoch + 1,
                "latent/mean_norm": avg_norm,
                "latent/mean_dim_std": mean_stds.mean().item(),
                "latent/dead_dims": dead_dims,
            }
        )
        if (epoch + 1) % 10 == 0:
            print(
                f"  [World Model] Epoch {epoch + 1:3d} | Loss: {avg_loss:.6f} | Acc: {avg_acc:.4f} | "
                f"Norm: {avg_norm:.3f} | Dead dims: {dead_dims}/{world_model.latent_dim}"
            )

    world_model.eval()
    return world_model


def train_alignment(
    world_model,
    autoencoder,
    trajectories,
    context_len=16,
    epochs=20,
    batch_size=32,
    lr=1e-5,
    recon_weight=1.0,
    latent_weight=1.0,
):
    """
    Phase 3: End-to-end imagination alignment.

    Everything is unfrozen. Three losses are combined:
      - Imagination loss: CrossEntropy(decoder(world_model(encoder(obs_t), a)), obs_t+1)
        Trains the full pipeline to correctly predict the next observation.
        Pulls the latent space so that transitions are geometrically coherent.
      - Reconstruction anchor: CrossEntropy(decoder(encoder(obs_t)), obs_t)
        Prevents the encoder from drifting so far that reconstruction breaks.
      - Latent loss: MSE(pred_z_next, encoder(next_obs).detach())
        Direct signal for the world model to stay close to the encoder's actual
        output. z_next is detached so the encoder is not pulled toward the world
        model's predictions — the world model chases the encoder, not vice versa.

    Uses a lower lr than phases 1/2 — we are nudging an already-trained system.
    """
    dataset = TrajectoryDataset(trajectories, context_len=context_len)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(
        list(autoencoder.parameters()) + list(world_model.parameters()), lr=lr
    )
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
            pred_z_next = world_model(z_seq, act_seq)  # (B, L, latent_dim)
            pred_obs_next = autoencoder.decode(
                pred_z_next.view(B * L, -1)
            )  # (B*L, C, H, W)
            target_next = next_obs_seq.view(B * L, C, H, W).argmax(dim=1)  # (B*L, H, W)
            imag_loss = criterion(pred_obs_next, target_next)

            # ── Latent loss (WM only — z_next detached) ───────────────────────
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

        avg_imag_loss = total_imag_loss / len(loader)
        avg_recon_loss = total_recon_loss / len(loader)
        avg_latent_loss = total_latent_loss / len(loader)
        avg_imag_acc = total_imag_acc / len(loader)
        avg_recon_acc = total_recon_acc / len(loader)
        avg_norm = total_norm / len(loader)
        mean_stds = dim_stds / len(loader)
        dead_dims = (mean_stds < 0.01).sum().item()
        wandb.log(
            {
                "alignment/imagination_loss": avg_imag_loss,
                "alignment/recon_loss": avg_recon_loss,
                "alignment/latent_loss": avg_latent_loss,
                "alignment/imagination_acc": avg_imag_acc,
                "alignment/recon_acc": avg_recon_acc,
                "alignment/epoch": epoch + 1,
                "latent/mean_norm": avg_norm,
                "latent/mean_dim_std": mean_stds.mean().item(),
                "latent/dead_dims": dead_dims,
            }
        )
        if (epoch + 1) % 5 == 0:
            print(
                f"  [Alignment]   Epoch {epoch + 1:3d} | "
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
            obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)  # (1,4,5,5)
            z = autoencoder.encode(obs_t)  # (1, latent_dim)
            z_seq = z.unsqueeze(1)  # (1, 1, latent_dim)
            a_seq = torch.tensor([[action]])  # (1, 1)

            pred_z = world_model(z_seq, a_seq)[:, -1, :]  # (1, latent_dim)
            pred_logits = autoencoder.decode(pred_z)  # (1, 4, 5, 5)
            pred_grid = pred_logits.argmax(dim=1).squeeze().numpy()  # (5, 5)

        # Get real next obs
        env_copy = MazeEnv()
        env_copy.agent_pos = env.agent_pos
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
        ae_epochs=10,
        wm_epochs=30,
        align_epochs=20,
        recon_weight=1.0,
        latent_weight=1.0,
        context_len=16,
        num_steps=20000,
        num_episodes=1000,
        max_steps=30,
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
    transitions = collect_transitions(env, num_steps=cfg["num_steps"])
    trajectories = collect_trajectories(
        env, num_episodes=cfg["num_episodes"], max_steps=cfg["max_steps"]
    )
    print(f"  Transitions : {len(transitions)}")
    print(f"  Trajectories: {len(trajectories)}")

    # ── Phase 1: Autoencoder ──────────────────────────────────────────────────
    print("\nPhase 1: Training autoencoder...")
    autoencoder = MazeAutoencoder(
        latent_dim=cfg["latent_dim"],
        num_channels=cfg["num_channels"],
        grid_size=cfg["grid_h"],
    )
    autoencoder = train_autoencoder(autoencoder, transitions, epochs=cfg["ae_epochs"])

    # ── Phase 2: World model ──────────────────────────────────────────────────
    print("\nPhase 2: Training world model...")
    world_model = WorldModel(
        latent_dim=cfg["latent_dim"],
        num_actions=cfg["num_actions"],
        d_model=cfg["d_model"],
        nhead=cfg["nhead"],
        num_layers=cfg["num_layers"],
        max_seq_len=cfg["max_seq_len"],
    )
    world_model = train_world_model(
        world_model,
        autoencoder,
        trajectories,
        context_len=cfg["context_len"],
        epochs=cfg["wm_epochs"],
    )

    # ── Phase 3: Alignment ───────────────────────────────────────────────────
    print("\nPhase 3: Training alignment...")
    autoencoder, world_model = train_alignment(
        world_model,
        autoencoder,
        trajectories,
        context_len=cfg["context_len"],
        epochs=cfg["align_epochs"],
        recon_weight=cfg["recon_weight"],
        latent_weight=cfg["latent_weight"],
    )

    # ── Sanity check ──────────────────────────────────────────────────────────
    print("\nSanity check: one-step imagination vs reality")
    print("=" * 50)
    check_imagination(env, autoencoder, world_model)
