import torch
import torch.nn as nn


class MazeAutoencoder(nn.Module):
    """
    Compresses a (4, H, W) one-hot grid observation into a latent vector,
    and reconstructs it back.

    Encoder: (B, 4, H, W) → flatten → MLP → (B, latent_dim)
    Decoder: (B, latent_dim) → MLP → reshape → (B, 4, H, W) logits

    Loss: CrossEntropyLoss — each of the H*W cells is a 4-class classification.
    """

    def __init__(self, latent_dim=32, num_channels=4, grid_size=7):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_channels = num_channels
        self.grid_size = grid_size
        input_dim = num_channels * grid_size * grid_size

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, latent_dim),
            nn.LayerNorm(latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, input_dim),
        )

    def encode(self, x):
        """x: (B, 4, H, W) → z: (B, latent_dim)"""
        return self.encoder(x.view(x.size(0), -1))

    def decode(self, z):
        """z: (B, latent_dim) → logits: (B, 4, H, W)"""
        return self.decoder(z).view(
            -1, self.num_channels, self.grid_size, self.grid_size
        )

    def forward(self, x):
        z = self.encode(x)
        logits = self.decode(z)
        return logits, z


class WorldModel(nn.Module):
    """
    Causal transformer that predicts the next latent state given a history
    of (state, action) pairs.

    At each timestep t the input token is:
        token_t = Linear(z_t → d_model) + Embedding(a_t → d_model)

    The fused token encodes "what the world looked like and what the agent did."
    With causal masking, position t can only attend to 0..t, so the output
    at position t predicts z_{t+1}.

    Input:
        z_seq : (B, T, latent_dim)   — sequence of latent states
        a_seq : (B, T)               — sequence of actions (long)
    Output:
        pred_z : (B, T, latent_dim)  — predicted next latent at every step
        pred_r : (B, T, 1)           — predicted scalar reward at every step
    """

    def __init__(
        self,
        latent_dim=32,
        num_actions=4,
        d_model=64,
        nhead=4,
        num_layers=2,
        max_seq_len=32,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.d_model = d_model

        # ── Input projections ────────────────────────────────────────────────
        self.state_proj = nn.Linear(latent_dim, d_model)
        self.action_embed = nn.Embedding(num_actions, d_model)
        self.pos_embed = nn.Embedding(max_seq_len, d_model)

        # ── Causal transformer ───────────────────────────────────────────────
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            batch_first=True,  # (B, T, d_model) convention
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)

        # ── Output heads ─────────────────────────────────────────────────────
        self.output_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, latent_dim),
        )
        self.reward_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 1),
        )

    def forward(self, z_seq, a_seq):
        B, T, _ = z_seq.shape

        # Fuse state and action into one token per timestep
        tokens = self.state_proj(z_seq) + self.action_embed(a_seq)  # (B, T, d)

        # Add positional encoding
        positions = torch.arange(T, device=z_seq.device)
        tokens = tokens + self.pos_embed(positions)  # (B, T, d)

        # Causal mask: future positions get -inf so attention ignores them
        causal_mask = torch.triu(
            torch.full((T, T), float("-inf"), device=z_seq.device),
            diagonal=1,
        )

        out = self.transformer(tokens, mask=causal_mask)  # (B, T, d)
        pred_z = self.output_head(out)  # (B, T, latent_dim)
        pred_r = self.reward_head(out)  # (B, T, 1)

        return pred_z, pred_r


class PolicyModel(nn.Module):
    """
    Causal transformer actor-critic that maps a history of latent states to
    action logits and a state-value estimate.

    Unlike WorldModel, no action is fused into the input token — the model sees
    only the sequence of latent states and must infer what to do next.

    At each timestep t the input token is:
        token_t = Linear(z_t → d_model) + pos_embed(t)

    With causal masking, position t can only attend to 0..t, so the outputs
    at position t represent the policy and value conditioned on history z_{0..t}.

    Input:
        z_seq : (B, T, latent_dim)  — sequence of latent states
    Output:
        act_logits : (B, T, num_actions)  — unnormalised action scores
        value      : (B, T, 1)            — predicted scalar state value
    """

    def __init__(
        self,
        latent_dim=32,
        num_actions=4,
        d_model=64,
        nhead=4,
        num_layers=2,
        max_seq_len=32,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_actions = num_actions
        self.d_model = d_model

        # ── Input projections ────────────────────────────────────────────────
        self.state_proj = nn.Linear(latent_dim, d_model)
        self.pos_embed = nn.Embedding(max_seq_len, d_model)

        # ── Causal transformer ───────────────────────────────────────────────
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            batch_first=True,  # (B, T, d_model) convention
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers)

        # ── Output heads ─────────────────────────────────────────────────────
        self.policy_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, num_actions),
        )
        self.value_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 1),
        )

    def forward(self, z_seq):
        B, T, _ = z_seq.shape

        # Project latent states to model dimension and add positional encoding
        tokens = self.state_proj(z_seq)  # (B, T, d)
        positions = torch.arange(T, device=z_seq.device)
        tokens = tokens + self.pos_embed(positions)  # (B, T, d)

        # Causal mask: future positions get -inf so attention ignores them
        causal_mask = torch.triu(
            torch.full((T, T), float("-inf"), device=z_seq.device),
            diagonal=1,
        )

        out = self.transformer(tokens, mask=causal_mask)  # (B, T, d)
        act_logits = self.policy_head(out)  # (B, T, num_actions)
        value = self.value_head(out)  # (B, T, 1)

        return act_logits, value
