"""Extract chronological L x 771 sequence tensors using frozen RoBERTa-base on CPU."""

import os
from typing import Any, Dict, List, Tuple

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

EPOCH_UTC = pd.Timestamp("1970-01-01", tz="UTC")
ROLE_VECTORS = {
    "POST": [1.0, 0.0, 0.0],
    "COMMENT_1": [0.0, 1.0, 0.0],
    "COMMENT_2": [0.0, 0.0, 1.0],
}


def collect_user_timeline(
    info: Dict[str, Any], max_len: int = 64
) -> List[Tuple[float, str, str]]:
    """Merge posts, comment_1, comment_2, sort ascending by UTC time, keep last L."""
    raw_events: List[Tuple[Any, str, str]] = []
    for p in info.get("posts") or []:
        ts = p.get("created_utc")
        text = str(p.get("posts") or "").strip()
        if ts and text:
            raw_events.append((ts, text, "POST"))

    for key, role in (("comment_1", "COMMENT_1"), ("comment_2", "COMMENT_2")):
        for c in info.get(key) or []:
            ts = c.get("created_utc")
            text = str(c.get("comment_body") or "").strip()
            if ts and text:
                raw_events.append((ts, text, role))

    if not raw_events:
        return []

    parsed_dates = pd.to_datetime([e[0] for e in raw_events], errors="coerce", utc=True)
    valid_events: List[Tuple[float, str, str]] = []
    for (_, text, role), dt in zip(raw_events, parsed_dates):
        if pd.notna(dt):
            sec = float((dt - EPOCH_UTC).total_seconds())
            valid_events.append((sec, text, role))

    valid_events.sort(key=lambda item: item[0])
    return valid_events[-max_len:]


def extract_or_load_sequences(
    user_ids: List[str],
    activity_data: Dict[str, Any],
    cache_path: str,
    source_hash: str,
    max_len: int = 64,
    max_tokens: int = 128,
    batch_size: int = 64,
    model_name: str = "roberta-base",
) -> Dict[str, Any]:
    """Build (or load cached) pre-padded (N, L, 771) tensors and (N, L) masks on CPU."""
    signature = (source_hash, model_name, max_len, max_tokens)
    uid_to_idx = {uid: i for i, uid in enumerate(user_ids)}
    if os.path.exists(cache_path):
        cached = torch.load(cache_path, map_location="cpu", weights_only=False)
        if cached.get("signature") == signature and cached.get("uid_to_idx") == uid_to_idx:
            print(f"[RNN Cache] Loaded RoBERTa sequences from: {cache_path}")
            return cached

    n_users = len(user_ids)
    x_seq = torch.zeros((n_users, max_len, 771), dtype=torch.float16)
    seq_mask = torch.zeros((n_users, max_len), dtype=torch.float32)

    # Flatten all user events so we can length-sort for fast CPU dynamic padding
    flat_items: List[Tuple[int, int, str, str]] = []
    for u_idx, uid in enumerate(user_ids):
        timeline = collect_user_timeline(activity_data.get(uid, {}), max_len=max_len)
        t_len = len(timeline)
        if t_len == 0:
            continue
        offset = max_len - t_len  # Pre-padding at the start of the sequence
        for pos, (_, text, role) in enumerate(timeline):
            step_idx = offset + pos
            seq_mask[u_idx, step_idx] = 1.0
            flat_items.append((u_idx, step_idx, text, role))

    print(
        f"[RoBERTa CPU] Encoding {len(flat_items)} activities across {n_users} users "
        f"(L={max_len}, max_tokens={max_tokens}, batch_size={batch_size})..."
    )

    device = torch.device("cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    roberta = AutoModel.from_pretrained(model_name).to(device).eval()
    for p in roberta.parameters():
        p.requires_grad_(False)

    # Sort by text length to minimize padding waste per batch on CPU
    flat_items.sort(key=lambda x: len(x[2]))

    with torch.no_grad():
        for start in tqdm(
            range(0, len(flat_items), batch_size), desc="RoBERTa CPU batches"
        ):
            batch_items = flat_items[start : start + batch_size]
            texts = [it[2] for it in batch_items]
            enc = tokenizer(
                texts,
                max_length=max_tokens,
                truncation=True,
                padding=True,
                return_tensors="pt",
            )
            out = roberta(**enc).last_hidden_state  # (B, M, 768)
            attn = enc["attention_mask"].unsqueeze(-1).type_as(out)
            # Mean pooling over real (non-padding) tokens: (1 / M_real) * sum(u_{t,k})
            pooled = (out * attn).sum(dim=1) / attn.sum(dim=1).clamp(min=1e-9)
            pooled_fp16 = pooled.to(torch.float16)

            for b_i, (u_idx, step_idx, _, role) in enumerate(batch_items):
                x_seq[u_idx, step_idx, :768] = pooled_fp16[b_i]
                x_seq[u_idx, step_idx, 768:] = torch.tensor(
                    ROLE_VECTORS[role], dtype=torch.float16
                )

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    payload = {
        "signature": signature,
        "uid_to_idx": uid_to_idx,
        "X_seq": x_seq,
        "mask": seq_mask,
    }
    torch.save(payload, cache_path)
    print(f"[RoBERTa CPU] Saved sequence cache to: {cache_path}")
    return payload
