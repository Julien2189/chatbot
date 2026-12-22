#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
════════════════════════════════════════════════════════════════════
  JLQ-LLM — Mini Large Language Model (architecture style Qwen2.5)
  Un seul fichier. Zéro dépendance sauf PyTorch.
════════════════════════════════════════════════════════════════════

Architecture (identique dans l'esprit à Qwen2.5 / LLaMA, réduite) :
  • Tokenizer BPE (byte-level) entraîné sur ton corpus — pur Python
  • Embeddings liés (weight tying) avec la tête de sortie
  • RMSNorm (pré-normalisation) au lieu de LayerNorm
  • RoPE (Rotary Position Embeddings) au lieu de positions apprises
  • Attention causale multi-têtes avec GQA (Grouped Query Attention)
  • MLP SwiGLU (comme Qwen/LLaMA) au lieu de GELU (GPT-2)
  • Pas de biais dans les couches linéaires
  • AdamW + warmup + cosine decay + gradient clipping
  • Génération : température, top-k, top-p (nucleus), pénalité répétition

Usage :
  python jlq_llm.py tokenizer  --corpus corpus.txt --vocab 2000
  python jlq_llm.py train      --corpus corpus.txt --steps 2000
  python jlq_llm.py generate   --prompt "Il était une fois"
  python jlq_llm.py chat

Les artefacts (tokenizer.json, model.pt) sont écrits dans ./jlq_llm_out/
"""

import argparse
import json
import math
import os
import sys
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F

OUT_DIR = "jlq_llm_out"
TOK_PATH = os.path.join(OUT_DIR, "tokenizer.json")
CKPT_PATH = os.path.join(OUT_DIR, "model.pt")


# ════════════════════════════════════════════════════════════════
# 1. TOKENIZER — BPE byte-level (comme GPT-2 / Qwen, version pure Python)
# ════════════════════════════════════════════════════════════════

class BPETokenizer:
    """
    BPE au niveau octet : le texte est encodé en UTF-8, chaque octet est
    un token de base (256 tokens), puis on fusionne itérativement les
    paires les plus fréquentes jusqu'à atteindre la taille de vocab voulue.
    Avantage : aucun caractère inconnu possible (tout est des octets).
    """

    SPECIALS = ["<|pad|>", "<|bos|>", "<|eos|>", "<|user|>", "<|bot|>"]

    def __init__(self):
        self.merges = {}          # (int, int) -> int  (rang de fusion -> nouvel id)
        self.vocab_size = 256 + len(self.SPECIALS)
        self._special_ids = {s: 256 + i for i, s in enumerate(self.SPECIALS)}

    # ---------- entraînement ----------
    def train(self, text: str, vocab_size: int = 2000, verbose: bool = True):
        assert vocab_size > 256 + len(self.SPECIALS)
        text = unicodedata.normalize("NFC", text)
        ids = list(text.encode("utf-8"))
        num_merges = vocab_size - 256 - len(self.SPECIALS)
        next_id = 256 + len(self.SPECIALS)

        for i in range(num_merges):
            pairs = Counter(zip(ids, ids[1:]))
            if not pairs:
                break
            (a, b), freq = pairs.most_common(1)[0]
            if freq < 2:
                break
            self.merges[(a, b)] = next_id
            ids = self._merge(ids, (a, b), next_id)
            if verbose and (i + 1) % 200 == 0:
                print(f"  fusion {i+1}/{num_merges}  ({a},{b})→{next_id}  freq={freq}")
            next_id += 1

        self.vocab_size = next_id
        if verbose:
            print(f"  vocab final : {self.vocab_size} tokens")

    @staticmethod
    def _merge(ids, pair, new_id):
        out, i = [], 0
        while i < len(ids):
            if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                out.append(new_id)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        return out

    # ---------- encode / decode ----------
    def encode(self, text: str, bos: bool = False, eos: bool = False):
        text = unicodedata.normalize("NFC", text)
        ids = list(text.encode("utf-8"))
        # applique les fusions dans l'ordre d'apprentissage (rang croissant)
        while len(ids) >= 2:
            pairs = set(zip(ids, ids[1:]))
            candidate = min(
                (p for p in pairs if p in self.merges),
                key=lambda p: self.merges[p],
                default=None,
            )
            if candidate is None:
                break
            ids = self._merge(ids, candidate, self.merges[candidate])
        if bos:
            ids = [self._special_ids["<|bos|>"]] + ids
        if eos:
            ids = ids + [self._special_ids["<|eos|>"]]
        return ids

    def special(self, name: str) -> int:
        return self._special_ids[name]

    def decode(self, ids) -> str:
        # reconstruit récursivement chaque token en octets
        inv = {v: k for k, v in self.merges.items()}
        specials = set(self._special_ids.values())

        def expand(tid):
            if tid < 256:
                return bytes([tid])
            if tid in specials:
                return b""
            a, b = inv[tid]
            return expand(a) + expand(b)

        data = b"".join(expand(t) for t in ids)
        return data.decode("utf-8", errors="replace")

    # ---------- persistance ----------
    def save(self, path: str):
        obj = {
            "vocab_size": self.vocab_size,
            "merges": [[a, b, nid] for (a, b), nid in self.merges.items()],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f)

    @classmethod
    def load(cls, path: str):
        with open(path, encoding="utf-8") as f:
            obj = json.load(f)
        t = cls()
        t.merges = {(a, b): nid for a, b, nid in obj["merges"]}
        t.vocab_size = obj["vocab_size"]
        return t


# ════════════════════════════════════════════════════════════════
# 2. ARCHITECTURE — Transformer décodeur style Qwen2.5
# ════════════════════════════════════════════════════════════════

@dataclass
class LLMConfig:
    vocab_size: int = 2000
    dim: int = 256            # dimension du modèle (hidden size)
    n_layers: int = 6         # nombre de blocs transformer
    n_heads: int = 8          # têtes de query
    n_kv_heads: int = 4       # têtes key/value (GQA : n_kv < n_heads)
    max_seq_len: int = 512    # contexte max
    ffn_mult: float = 8 / 3   # SwiGLU : dim cachée ≈ 8/3 · dim (arrondi à 64)
    dropout: float = 0.1
    rope_theta: float = 10000.0


class RMSNorm(nn.Module):
    """Root Mean Square LayerNorm — Qwen/LLaMA. Pas de centrage, pas de biais."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return norm * self.weight


def precompute_rope(dim: int, max_len: int, theta: float):
    """Fréquences RoPE : rotation des paires de dimensions selon la position."""
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
    t = torch.arange(max_len).float()
    angles = torch.outer(t, freqs)                    # (max_len, dim/2)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x, cos, sin):
    """x : (B, n_heads, T, head_dim). Rotation 2D de chaque paire (x1, x2)."""
    T = x.size(2)
    cos, sin = cos[:T].to(x.dtype), sin[:T].to(x.dtype)     # (T, hd/2)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out


class Attention(nn.Module):
    """Attention causale multi-têtes avec GQA (les têtes KV sont partagées)."""

    def __init__(self, cfg: LLMConfig):
        super().__init__()
        assert cfg.dim % cfg.n_heads == 0
        assert cfg.n_heads % cfg.n_kv_heads == 0
        self.n_heads = cfg.n_heads
        self.n_kv = cfg.n_kv_heads
        self.head_dim = cfg.dim // cfg.n_heads
        self.wq = nn.Linear(cfg.dim, cfg.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # GQA : répète les têtes KV pour matcher les têtes Q
        rep = self.n_heads // self.n_kv
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)

        y = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.wo(y)


class SwiGLU(nn.Module):
    """MLP SwiGLU : down( silu(gate(x)) * up(x) ) — comme Qwen2.5."""

    def __init__(self, cfg: LLMConfig):
        super().__init__()
        hidden = int(cfg.dim * cfg.ffn_mult)
        hidden = 64 * ((hidden + 63) // 64)   # arrondi multiple de 64
        self.gate = nn.Linear(cfg.dim, hidden, bias=False)
        self.up = nn.Linear(cfg.dim, hidden, bias=False)
        self.down = nn.Linear(hidden, cfg.dim, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, cfg: LLMConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.dim)
        self.attn = Attention(cfg)
        self.mlp_norm = RMSNorm(cfg.dim)
        self.mlp = SwiGLU(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, cos, sin):
        x = x + self.drop(self.attn(self.attn_norm(x), cos, sin))
        x = x + self.drop(self.mlp(self.mlp_norm(x)))
        return x


class JLQLLM(nn.Module):
    def __init__(self, cfg: LLMConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.dim)
        self.head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight        # weight tying (GPT-2/Qwen)

        cos, sin = precompute_rope(cfg.dim // cfg.n_heads, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init)
        # init réduite sur les projections de sortie résiduelles (GPT-2 trick)
        for name, p in self.named_parameters():
            if name.endswith("wo.weight") or name.endswith("down.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.tok_emb(idx)
        for blk in self.blocks:
            x = blk(x, self.rope_cos, self.rope_sin)
        x = self.norm(x)

        if targets is not None:
            logits = self.head(x)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1,
            )
            return logits, loss
        # inference : seul le dernier pas est utile
        logits = self.head(x[:, [-1], :])
        return logits, None

    # ---------- génération ----------
    @torch.no_grad()
    def generate(self, idx, max_new_tokens=200, temperature=0.8,
                 top_k=40, top_p=0.95, repetition_penalty=1.1,
                 eos_id=None, stream=False, decode_fn=None):
        self.eval()
        for _ in range(max_new_tokens):
            ctx = idx[:, -self.cfg.max_seq_len:]
            logits, _ = self(ctx)
            logits = logits[:, -1, :] / max(temperature, 1e-5)

            # pénalité de répétition sur les tokens déjà émis
            if repetition_penalty != 1.0:
                for tid in set(idx[0].tolist()):
                    logits[0, tid] /= repetition_penalty

            # top-k
            if top_k is not None and top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")

            # top-p (nucleus)
            if top_p is not None and 0 < top_p < 1:
                sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                probs = F.softmax(sorted_logits, dim=-1)
                cum = torch.cumsum(probs, dim=-1)
                mask = cum - probs > top_p
                sorted_logits[mask] = -float("inf")
                logits = torch.full_like(logits, -float("inf")).scatter(
                    1, sorted_idx, sorted_logits)

            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)

            if stream and decode_fn:
                sys.stdout.write(decode_fn([next_id.item()]))
                sys.stdout.flush()
            if eos_id is not None and next_id.item() == eos_id:
                break
        return idx


# ════════════════════════════════════════════════════════════════
# 3. ENTRAÎNEMENT
# ════════════════════════════════════════════════════════════════

def get_batches(data: torch.Tensor, batch_size: int, seq_len: int, device):
    ix = torch.randint(0, len(data) - seq_len - 1, (batch_size,))
    x = torch.stack([data[i:i + seq_len] for i in ix])
    y = torch.stack([data[i + 1:i + seq_len + 1] for i in ix])
    return x.to(device), y.to(device)


def lr_schedule(step, max_steps, max_lr, warmup=100, min_lr_ratio=0.1):
    if step < warmup:
        return max_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, max_steps - warmup)
    cos = 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
    return max_lr * (min_lr_ratio + (1 - min_lr_ratio) * cos)


def cmd_tokenizer(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(args.corpus, encoding="utf-8") as f:
        text = f.read()
    print(f"Corpus : {len(text):,} caractères")
    tok = BPETokenizer()
    tok.train(text, vocab_size=args.vocab)
    tok.save(TOK_PATH)
    ratio = len(text.encode('utf-8')) / max(1, len(tok.encode(text[:5000])))
    print(f"Tokenizer sauvegardé → {TOK_PATH}")


def cmd_train(args):
    os.makedirs(OUT_DIR, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(1337)

    with open(args.corpus, encoding="utf-8") as f:
        text = f.read()

    if not os.path.exists(TOK_PATH):
        print("Tokenizer absent — entraînement automatique…")
        tok = BPETokenizer()
        tok.train(text, vocab_size=args.vocab)
        tok.save(TOK_PATH)
    else:
        tok = BPETokenizer.load(TOK_PATH)

    print("Encodage du corpus…")
    ids = tok.encode(text)
    data = torch.tensor(ids, dtype=torch.long)
    n = int(0.95 * len(data))
    train_data, val_data = data[:n], data[n:]
    print(f"Tokens : {len(data):,}  (train {len(train_data):,} / val {len(val_data):,})")

    cfg = LLMConfig(
        vocab_size=tok.vocab_size,
        dim=args.dim, n_layers=args.layers,
        n_heads=args.heads, n_kv_heads=max(1, args.heads // 2),
        max_seq_len=args.seq_len, dropout=args.dropout,
    )
    model = JLQLLM(cfg).to(device)
    print(f"Modèle : {model.num_params()/1e6:.2f}M paramètres — device {device}")

    if getattr(args, "resume", False) and os.path.exists(CKPT_PATH):
        try:
            ck = torch.load(CKPT_PATH, map_location=device, weights_only=True)
            if ck["config"]["vocab_size"] == cfg.vocab_size:
                model.load_state_dict(ck["model"])
                print(f"↻ Reprise depuis {CKPT_PATH}")
            else:
                print("⚠ Vocabulaire différent : entraînement à neuf.")
        except Exception as e:
            print(f"⚠ Reprise impossible ({e}) : entraînement à neuf.")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                            betas=(0.9, 0.95), weight_decay=0.1)

    seq = min(args.seq_len, len(train_data) - 2)
    best_val = float("inf")
    t0 = time.time()

    for step in range(args.steps):
        lr = lr_schedule(step, args.steps, args.lr)
        for g in opt.param_groups:
            g["lr"] = lr

        x, y = get_batches(train_data, args.batch, seq, device)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % args.eval_every == 0 or step == args.steps - 1:
            model.eval()
            with torch.no_grad():
                vx, vy = get_batches(val_data, args.batch,
                                     min(seq, len(val_data) - 2), device)
                _, vloss = model(vx, vy)
            model.train()
            dt = time.time() - t0
            ppl = math.exp(min(vloss.item(), 20))
            print(f"step {step:5d} | lr {lr:.2e} | train {loss.item():.4f} "
                  f"| val {vloss.item():.4f} | ppl {ppl:.1f} | {dt:.0f}s")
            if vloss.item() < best_val:
                best_val = vloss.item()
                torch.save({"model": model.state_dict(),
                            "config": asdict(cfg)}, CKPT_PATH)

    print(f"Terminé. Meilleure val loss : {best_val:.4f} → {CKPT_PATH}")


# ════════════════════════════════════════════════════════════════
# 4. INFÉRENCE
# ════════════════════════════════════════════════════════════════

def load_model(device):
    ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=True)
    cfg = LLMConfig(**ckpt["config"])
    model = JLQLLM(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def cmd_generate(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = BPETokenizer.load(TOK_PATH)
    model = load_model(device)
    ids = torch.tensor([tok.encode(args.prompt, bos=True)], device=device)
    print(args.prompt, end="", flush=True)
    model.generate(ids, max_new_tokens=args.tokens,
                   temperature=args.temp, top_k=args.top_k, top_p=args.top_p,
                   eos_id=tok.special("<|eos|>"),
                   stream=True, decode_fn=tok.decode)
    print()


def cmd_chat(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = BPETokenizer.load(TOK_PATH)
    model = load_model(device)
    print("JLQ-LLM chat — 'exit' pour quitter.\n")
    history = []
    while True:
        try:
            user = input("Toi > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if user.lower() in ("exit", "quit"):
            break
        history.append(f"<|user|>{user}<|bot|>")
        prompt = "".join(history[-6:])
        ids = tok.encode(prompt.replace("<|user|>", "\nQ: ")
                               .replace("<|bot|>", "\nR: "), bos=True)
        ids = torch.tensor([ids], device=device)
        print("Bot > ", end="", flush=True)
        out = model.generate(ids, max_new_tokens=args.tokens,
                             temperature=args.temp, top_k=40, top_p=0.95,
                             eos_id=tok.special("<|eos|>"),
                             stream=True, decode_fn=tok.decode)
        reply = tok.decode(out[0, ids.size(1):].tolist()).strip()
        history.append(reply)
        print()


# ════════════════════════════════════════════════════════════════
# 5. CLI
# ════════════════════════════════════════════════════════════════

def main():
    p = argparse.ArgumentParser(description="JLQ-LLM — mini LLM style Qwen2.5")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("tokenizer", help="entraîne le tokenizer BPE")
    t.add_argument("--corpus", required=True)
    t.add_argument("--vocab", type=int, default=2000)

    tr = sub.add_parser("train", help="entraîne le modèle")
    tr.add_argument("--corpus", required=True)
    tr.add_argument("--vocab", type=int, default=2000)
    tr.add_argument("--steps", type=int, default=2000)
    tr.add_argument("--batch", type=int, default=16)
    tr.add_argument("--seq-len", type=int, default=256, dest="seq_len")
    tr.add_argument("--dim", type=int, default=256)
    tr.add_argument("--layers", type=int, default=6)
    tr.add_argument("--heads", type=int, default=8)
    tr.add_argument("--dropout", type=float, default=0.1)
    tr.add_argument("--lr", type=float, default=6e-4)
    tr.add_argument("--eval-every", type=int, default=100, dest="eval_every")
    tr.add_argument("--resume", action="store_true",
                    help="reprend l'entraînement depuis le dernier checkpoint")

    g = sub.add_parser("generate", help="génère du texte")
    g.add_argument("--prompt", default="Il était une fois")
    g.add_argument("--tokens", type=int, default=200)
    g.add_argument("--temp", type=float, default=0.8)
    g.add_argument("--top-k", type=int, default=40, dest="top_k")
    g.add_argument("--top-p", type=float, default=0.95, dest="top_p")

    c = sub.add_parser("chat", help="mode chat interactif")
    c.add_argument("--tokens", type=int, default=150)
    c.add_argument("--temp", type=float, default=0.8)

    args = p.parse_args()
    {"tokenizer": cmd_tokenizer, "train": cmd_train,
     "generate": cmd_generate, "chat": cmd_chat}[args.cmd](args)


if __name__ == "__main__":
    main()
