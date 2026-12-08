"""Formula-based Many-to-One RNN (Projection + LayerNorm + GELU + Tanh RNN) on CPU.

Avoids high-level torch.nn layers (nn.RNN, nn.RNNCell, nn.Linear, nn.LayerNorm,
nn.GELU, nn.Dropout) and implements every forward equation, loss, and AdamW
update explicitly from mathematical formulas.
"""

import math
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from model.metrics import eval_binary_metrics


def _xavier_uniform(shape: Tuple[int, ...], rng: torch.Generator) -> torch.Tensor:
    fan_out, fan_in = shape[0], shape[1]
    bound = math.sqrt(6.0 / (fan_in + fan_out))
    return torch.empty(shape, dtype=torch.float32).uniform_(-bound, bound, generator=rng)


def _orthogonal_init(dim: int, gain: float, rng: torch.Generator) -> torch.Tensor:
    a = torch.empty((dim, dim), dtype=torch.float32).normal_(0.0, 1.0, generator=rng)
    q, r = torch.linalg.qr(a)
    d = torch.sign(torch.diag(r))
    q = q * d.unsqueeze(0)
    return gain * q


class FormulaBotRNN(nn.Module):
    """Many-to-One RNN implemented directly from mathematical equations (CPU)."""

    def __init__(
        self,
        input_dim: int = 771,
        hidden_dim: int = 128,
        dropout_p: float = 0.3,
        seed: int = 42,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.dropout_p = dropout_p

        gen = torch.Generator().manual_seed(seed)

        # Projection & LayerNorm parameters: x_t = GELU(LayerNorm(W_proj x~_t + b_proj))
        self.W_proj = nn.Parameter(_xavier_uniform((hidden_dim, input_dim), gen))
        self.b_proj = nn.Parameter(torch.zeros(hidden_dim, dtype=torch.float32))
        self.ln_gamma = nn.Parameter(torch.ones(hidden_dim, dtype=torch.float32))
        self.ln_beta = nn.Parameter(torch.zeros(hidden_dim, dtype=torch.float32))

        # Recurrent parameters: z_t = W_xh x_t + W_hh h_{t-1} + b_h
        self.W_xh = nn.Parameter(_xavier_uniform((hidden_dim, hidden_dim), gen))
        self.W_hh = nn.Parameter(_orthogonal_init(hidden_dim, gain=0.85, rng=gen))
        self.b_h = nn.Parameter(torch.zeros(hidden_dim, dtype=torch.float32))

        # Classifier head: s = w_o^T h_user + b_o
        bound_o = math.sqrt(6.0 / (hidden_dim + 1))
        self.w_o = nn.Parameter(
            torch.empty(hidden_dim, dtype=torch.float32).uniform_(-bound_o, bound_o, generator=gen)
        )
        self.b_o = nn.Parameter(torch.zeros(1, dtype=torch.float32))

    @staticmethod
    def _layer_norm(
        u: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, eps: float = 1e-5
    ) -> torch.Tensor:
        mean = u.mean(dim=-1, keepdim=True)
        var = ((u - mean) ** 2).mean(dim=-1, keepdim=True)
        return gamma * (u - mean) / torch.sqrt(var + eps) + beta

    @staticmethod
    def _gelu(u: torch.Tensor) -> torch.Tensor:
        return 0.5 * u * (1.0 + torch.erf(u / math.sqrt(2.0)))

    @staticmethod
    def _tanh_formula(z: torch.Tensor) -> torch.Tensor:
        z_c = z.clamp(-15.0, 15.0)
        exp_pos = torch.exp(z_c)
        exp_neg = torch.exp(-z_c)
        return (exp_pos - exp_neg) / (exp_pos + exp_neg)

    @staticmethod
    def _sigmoid_formula(s: torch.Tensor) -> torch.Tensor:
        return 1.0 / (1.0 + torch.exp(-s.clamp(-30.0, 30.0)))

    def forward_probs(
        self, x_raw: torch.Tensor, mask: torch.Tensor, training: bool = False
    ) -> torch.Tensor:
        """Compute P_seq = sigmoid(s) in (0, 1) from raw (B, L, 771) sequences."""
        m = mask.unsqueeze(-1)  # (B, L, 1)

        # Projection + LayerNorm + GELU + Pre-padding Mask
        u = torch.matmul(x_raw, self.W_proj.t()) + self.b_proj
        u_norm = self._layer_norm(u, self.ln_gamma, self.ln_beta)
        x = self._gelu(u_norm) * m  # (B, L, 128)

        batch_size, seq_len, _ = x.shape
        h = x.new_zeros((batch_size, self.hidden_dim))  # h_0 = 0

        for t in range(seq_len):
            z_t = (
                torch.matmul(x[:, t, :], self.W_xh.t())
                + torch.matmul(h, self.W_hh.t())
                + self.b_h
            )
            h = m[:, t, :] * self._tanh_formula(z_t)

        h_user = h
        if training and self.dropout_p > 0.0:
            keep_prob = 1.0 - self.dropout_p
            drop_mask = (torch.rand_like(h_user) >= self.dropout_p).to(h_user.dtype)
            h_user = h_user * (drop_mask / keep_prob)

        logit = torch.matmul(h_user, self.w_o) + self.b_o  # (B,)
        return self._sigmoid_formula(logit)


class FormulaAdamW:
    """AdamW optimizer implemented directly from update equations."""

    def __init__(
        self,
        params: List[nn.Parameter],
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-4,
        max_grad_norm: float = 1.0,
    ):
        self.params = list(params)
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.max_grad_norm = max_grad_norm
        self.t = 0
        self.m = [torch.zeros_like(p.data) for p in self.params]
        self.v = [torch.zeros_like(p.data) for p in self.params]

    def zero_grad(self) -> None:
        for p in self.params:
            if p.grad is not None:
                p.grad.zero_()

    @torch.no_grad()
    def step(self) -> None:
        self.t += 1

        # Global gradient norm clipping
        total_sq = sum(
            float(torch.sum(p.grad.data ** 2)) for p in self.params if p.grad is not None
        )
        total_norm = math.sqrt(total_sq)
        clip_coef = min(1.0, self.max_grad_norm / (total_norm + 1e-6))

        bc1 = 1.0 - (self.beta1 ** self.t)
        bc2 = 1.0 - (self.beta2 ** self.t)

        for idx, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad.data * clip_coef
            if p.ndim > 1 and self.weight_decay > 0.0:
                p.data.mul_(1.0 - self.lr * self.weight_decay)

            self.m[idx].mul_(self.beta1).add_(g, alpha=1.0 - self.beta1)
            self.v[idx].mul_(self.beta2).addcmul_(g, g, value=1.0 - self.beta2)

            m_hat = self.m[idx] / bc1
            v_hat = self.v[idx] / bc2
            p.data.addcdiv_(m_hat, torch.sqrt(v_hat) + self.eps, value=-self.lr)


def _weighted_bce_loss(
    probs: torch.Tensor, targets: torch.Tensor, w_pos: float, w_neg: float
) -> torch.Tensor:
    eps = 1e-7
    p = probs.clamp(eps, 1.0 - eps)
    weights = torch.where(targets == 1.0, w_pos, w_neg)
    loss = -weights * (targets * torch.log(p) + (1.0 - targets) * torch.log(1.0 - p))
    return loss.mean()


def train_rnn_model(
    X_train: torch.Tensor,
    mask_train: torch.Tensor,
    y_train_bot: np.ndarray,
    X_val: torch.Tensor,
    mask_val: torch.Tensor,
    y_val_bot: np.ndarray,
    seed: int = 42,
    epochs: int = 25,
    batch_size: int = 64,
    lr: float = 1e-3,
    patience: int = 6,
) -> FormulaBotRNN:
    """Train FormulaBotRNN on CPU with Early Stopping based on validation F1 (Bot)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    model = FormulaBotRNN(input_dim=X_train.shape[-1], hidden_dim=128, dropout_p=0.3, seed=seed)
    optimizer = FormulaAdamW(model.parameters(), lr=lr, weight_decay=1e-4, max_grad_norm=1.0)

    n = len(y_train_bot)
    n_pos = max(int(np.sum(y_train_bot == 1)), 1)
    n_neg = max(int(np.sum(y_train_bot == 0)), 1)
    w_pos = n / (2.0 * n_pos)
    w_neg = n / (2.0 * n_neg)

    y_train_t = torch.tensor(y_train_bot, dtype=torch.float32)

    best_score = -1.0
    best_state: Dict[str, torch.Tensor] = {
        k: v.detach().clone() for k, v in model.state_dict().items()
    }
    wait = 0

    for _epoch in range(epochs):
        perm = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb = X_train[idx].to(torch.float32)
            mb = mask_train[idx]
            yb = y_train_t[idx]

            optimizer.zero_grad()
            probs = model.forward_probs(xb, mb, training=True)
            loss = _weighted_bce_loss(probs, yb, w_pos=w_pos, w_neg=w_neg)
            loss.backward()
            optimizer.step()

        val_probs = predict_rnn_probs(model, X_val, mask_val, batch_size=128)
        val_metrics = eval_binary_metrics(y_val_bot, val_probs)
        score = float(val_metrics["f1_bot"]) + 0.05 * float(val_metrics["roc_auc"])
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def predict_rnn_probs(
    model: FormulaBotRNN, X_seq: torch.Tensor, mask: torch.Tensor, batch_size: int = 128
) -> np.ndarray:
    """Predict P_seq = P(Bot) in (0, 1) on CPU."""
    outputs = []
    for start in range(0, len(X_seq), batch_size):
        xb = X_seq[start : start + batch_size].to(torch.float32)
        mb = mask[start : start + batch_size]
        probs = model.forward_probs(xb, mb, training=False)
        outputs.append(probs.numpy())
    return np.concatenate(outputs, axis=0)
