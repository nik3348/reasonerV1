import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import wandb
from torch.utils.data import DataLoader

from checkpointing import CHECKPOINT_DIR, save_checkpoint
from data import TrajectoryDataset


# ── Joint Training ────────────────────────────────────────────────────────────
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
