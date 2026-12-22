#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
════════════════════════════════════════════════════════════════════
  JLQ-Transformer — Mémoire des mots/phrases pilotée par un TRANSFORMER
════════════════════════════════════════════════════════════════════

Fusion des deux étapes précédentes :
  • le BACKEND MÉMOIRE (SQLite) retient mots, phrases, définitions, prénom
  • un TRANSFORMER décodeur (style Qwen : RoPE, RMSNorm, GQA, SwiGLU) au
    niveau MOT remplace l'ancien générateur Markov

Le vocabulaire du transformer EST le vocabulaire de la mémoire : chaque
mot appris devient un token. On entraîne le modèle sur les phrases
mémorisées, puis « parle avec ta mémoire » génère de nouvelles phrases
dans le style de ce qu'on lui a appris — avec une cohérence bien
supérieure aux bigrammes.

Persistance : un fichier .db (mémoire) + un fichier .pt (modèle+vocab).

Usage :
  python jlq_transformer.py demo                 # apprend → entraîne → parle
  python jlq_transformer.py apprends "phrase..."  # ajoute une phrase
  python jlq_transformer.py apprends-fichier c.txt
  python jlq_transformer.py entraine --steps 400
  python jlq_transformer.py parle --amorce "il etait une fois"
  python jlq_transformer.py chat
"""

import argparse
import math
import os
import re
import sys
import time
import unicodedata

import torch
import torch.nn as nn
import torch.nn.functional as F

DB = "jlq_memoire.db"
PT = "jlq_transformer.pt"
SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>"]


# ════════════════════════════════════════════════════════════════
# 1. MÉMOIRE (SQLite) — la mémoire des mots et des phrases
# ════════════════════════════════════════════════════════════════
import sqlite3
from datetime import datetime


def toks_phrase(texte):
    """Tokenise au niveau MOT en gardant les accents."""
    t = texte.lower().replace("'", " ").replace("\u2019", " ")
    t = re.sub(r"[^\w\s]", " ", t)      # \w garde é, à, ç…
    return re.sub(r"\s+", " ", t).strip().split()


class Memoire:
    def __init__(self, path=DB):
        self.cx = sqlite3.connect(path)
        self.cx.executescript("""
        CREATE TABLE IF NOT EXISTS phrases(
            id INTEGER PRIMARY KEY AUTOINCREMENT, texte TEXT UNIQUE,
            freq INTEGER DEFAULT 1, maj TEXT);
        CREATE TABLE IF NOT EXISTS mots(
            mot TEXT PRIMARY KEY, freq INTEGER DEFAULT 1);
        CREATE TABLE IF NOT EXISTS definitions(
            mot TEXT PRIMARY KEY, definition TEXT);
        CREATE TABLE IF NOT EXISTS faits(cle TEXT PRIMARY KEY, valeur TEXT);
        """)
        self.cx.commit()

    def apprendre_phrase(self, texte):
        texte = texte.strip()
        if len(toks_phrase(texte)) < 2:
            return 0
        now = datetime.now().isoformat(timespec="seconds")
        self.cx.execute(
            "INSERT INTO phrases(texte,maj) VALUES(?,?) "
            "ON CONFLICT(texte) DO UPDATE SET freq=freq+1", (texte, now))
        nouveaux = 0
        for mot in toks_phrase(texte):
            cur = self.cx.execute("SELECT 1 FROM mots WHERE mot=?", (mot,))
            if cur.fetchone():
                self.cx.execute("UPDATE mots SET freq=freq+1 WHERE mot=?", (mot,))
            else:
                self.cx.execute("INSERT INTO mots(mot) VALUES(?)", (mot,))
                nouveaux += 1
        self.cx.commit()
        return nouveaux

    def apprendre_texte(self, texte):
        tot = 0
        for phrase in re.split(r"(?<=[.!?])\s+|\n+", texte):
            if phrase.strip():
                tot += self.apprendre_phrase(phrase.strip())
        return tot

    def apprendre_definition(self, mot, definition):
        self.cx.execute(
            "INSERT INTO definitions(mot,definition) VALUES(?,?) "
            "ON CONFLICT(mot) DO UPDATE SET definition=excluded.definition",
            (mot, definition))
        self.cx.commit()

    def definition(self, mot):
        r = self.cx.execute("SELECT definition FROM definitions WHERE mot=?",
                           (mot,)).fetchone()
        return r[0] if r else None

    def noter_fait(self, cle, val):
        self.cx.execute("INSERT INTO faits(cle,valeur) VALUES(?,?) "
                        "ON CONFLICT(cle) DO UPDATE SET valeur=excluded.valeur",
                        (cle, val))
        self.cx.commit()

    def lire_fait(self, cle):
        r = self.cx.execute("SELECT valeur FROM faits WHERE cle=?",
                           (cle,)).fetchone()
        return r[0] if r else None

    def corpus(self):
        return [r[0] for r in self.cx.execute(
            "SELECT texte FROM phrases ORDER BY id").fetchall()]

    def vocabulaire(self):
        return [r[0] for r in self.cx.execute(
            "SELECT mot FROM mots ORDER BY freq DESC").fetchall()]

    def stats(self):
        q = lambda s: self.cx.execute(s).fetchone()[0]
        return {"mots": q("SELECT COUNT(*) FROM mots"),
                "phrases": q("SELECT COUNT(*) FROM phrases"),
                "definitions": q("SELECT COUNT(*) FROM definitions")}


# ════════════════════════════════════════════════════════════════
# 2. TOKENIZER AU NIVEAU MOT (vocab = mémoire des mots)
# ════════════════════════════════════════════════════════════════
class TokenizerMot:
    def __init__(self, vocab):
        self.itos = SPECIALS + [m for m in vocab if m not in SPECIALS]
        self.stoi = {m: i for i, m in enumerate(self.itos)}
        self.pad, self.bos, self.eos, self.unk = 0, 1, 2, 3

    @classmethod
    def depuis_memoire(cls, mem):
        return cls(mem.vocabulaire())

    @property
    def taille(self):
        return len(self.itos)

    def encode_phrase(self, texte, bos=True, eos=True):
        ids = [self.stoi.get(m, self.unk) for m in toks_phrase(texte)]
        if bos:
            ids = [self.bos] + ids
        if eos:
            ids = ids + [self.eos]
        return ids

    def decode(self, ids):
        mots = []
        for i in ids:
            if i in (self.pad, self.bos, self.eos):
                continue
            mots.append(self.itos[i] if i != self.unk else "…")
        return " ".join(mots)


# ════════════════════════════════════════════════════════════════
# 3. TRANSFORMER décodeur (style Qwen2.5, compact)
# ════════════════════════════════════════════════════════════════
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def precompute_rope(hd, max_len, theta=10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, hd, 2).float() / hd))
    ang = torch.outer(torch.arange(max_len).float(), freqs)
    return torch.cos(ang), torch.sin(ang)


def apply_rope(x, cos, sin):
    T = x.size(2)
    cos, sin = cos[:T].to(x.dtype), sin[:T].to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out


class Attention(nn.Module):
    def __init__(self, dim, n_heads, n_kv, drop):
        super().__init__()
        self.nh, self.nkv, self.hd = n_heads, n_kv, dim // n_heads
        self.wq = nn.Linear(dim, n_heads * self.hd, bias=False)
        self.wk = nn.Linear(dim, n_kv * self.hd, bias=False)
        self.wv = nn.Linear(dim, n_kv * self.hd, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)
        self.drop = drop

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        q = self.wq(x).view(B, T, self.nh, self.hd).transpose(1, 2)
        k = self.wk(x).view(B, T, self.nkv, self.hd).transpose(1, 2)
        v = self.wv(x).view(B, T, self.nkv, self.hd).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        rep = self.nh // self.nkv
        k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.drop if self.training else 0.0)
        return self.wo(y.transpose(1, 2).contiguous().view(B, T, C))


class SwiGLU(nn.Module):
    def __init__(self, dim):
        super().__init__()
        h = 64 * (((int(dim * 8 / 3)) + 63) // 64)
        self.gate = nn.Linear(dim, h, bias=False)
        self.up = nn.Linear(dim, h, bias=False)
        self.down = nn.Linear(h, dim, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, dim, nh, nkv, drop):
        super().__init__()
        self.an, self.attn = RMSNorm(dim), Attention(dim, nh, nkv, drop)
        self.mn, self.mlp = RMSNorm(dim), SwiGLU(dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x, cos, sin):
        x = x + self.drop(self.attn(self.an(x), cos, sin))
        return x + self.drop(self.mlp(self.mn(x)))


class Transformer(nn.Module):
    def __init__(self, vocab, dim=128, n_layers=3, n_heads=4,
                 max_len=64, drop=0.1):
        super().__init__()
        self.cfg = dict(vocab=vocab, dim=dim, n_layers=n_layers,
                        n_heads=n_heads, max_len=max_len, drop=drop)
        self.max_len = max_len
        self.emb = nn.Embedding(vocab, dim)
        self.blocks = nn.ModuleList(
            Block(dim, n_heads, max(1, n_heads // 2), drop) for _ in range(n_layers))
        self.norm = RMSNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)
        self.head.weight = self.emb.weight
        cos, sin = precompute_rope(dim // n_heads, max_len)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, targets=None):
        x = self.emb(idx)
        for b in self.blocks:
            x = b(x, self.cos, self.sin)
        x = self.norm(x)
        if targets is not None:
            logits = self.head(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)),
                                   targets.view(-1), ignore_index=0)
            return logits, loss
        return self.head(x[:, [-1], :]), None

    def nparams(self):
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def generer(self, idx, max_new=30, temperature=0.9, top_k=20, eos_id=2,
                rep_penalty=1.3):
        self.eval()
        for _ in range(max_new):
            ctx = idx[:, -self.max_len:]
            logits, _ = self(ctx)
            logits = logits[:, -1, :] / temperature
            # pénalise les tokens déjà générés (anti-boucle)
            if rep_penalty != 1.0:
                for t in set(idx[0].tolist()):
                    logits[0, t] /= rep_penalty
            if top_k:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, -1)
            nxt = torch.multinomial(probs, 1)
            idx = torch.cat([idx, nxt], 1)
            if nxt.item() == eos_id:
                break
        return idx


# ════════════════════════════════════════════════════════════════
# 4. ENTRAÎNEMENT sur le corpus de la mémoire
# ════════════════════════════════════════════════════════════════
def construire_flux(mem, tok):
    """Concatène toutes les phrases mémorisées : <bos> … <eos> <bos> …"""
    ids = []
    for phrase in mem.corpus():
        ids += tok.encode_phrase(phrase, bos=True, eos=True)
    return torch.tensor(ids, dtype=torch.long)


def entrainer(mem, steps=400, dim=128, layers=3, heads=4, seq=32,
              batch=32, lr=3e-3, verbose=True):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = TokenizerMot.depuis_memoire(mem)
    data = construire_flux(mem, tok)
    if len(data) < seq + 2:
        raise RuntimeError("Corpus trop petit : apprends d'abord des phrases.")
    seq = min(seq, len(data) - 2)

    model = Transformer(tok.taille, dim=dim, n_layers=layers,
                        n_heads=heads, max_len=max(seq, 16)).to(device)
    if verbose:
        print(f"Vocab {tok.taille} mots | {model.nparams()/1e3:.0f}K params | "
              f"{len(data)} tokens | device {device}")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)

    model.train()
    t0 = time.time()
    for step in range(steps):
        ix = torch.randint(0, len(data) - seq - 1, (batch,))
        x = torch.stack([data[i:i + seq] for i in ix]).to(device)
        y = torch.stack([data[i + 1:i + seq + 1] for i in ix]).to(device)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if verbose and (step % max(1, steps // 8) == 0 or step == steps - 1):
            print(f"  step {step:4d} | loss {loss.item():.3f} "
                  f"| {time.time()-t0:.0f}s")
    sauver(model, tok)
    if verbose:
        print(f"Modèle entraîné et sauvegardé → {PT}")
    return model, tok


def sauver(model, tok):
    torch.save({"model": model.state_dict(), "cfg": model.cfg,
                "vocab": tok.itos}, PT)


def charger(device="cpu"):
    if not os.path.exists(PT):
        return None, None
    ck = torch.load(PT, map_location=device, weights_only=False)
    cfg = ck["cfg"]
    model = Transformer(cfg["vocab"], cfg["dim"], cfg["n_layers"],
                        cfg["n_heads"], cfg["max_len"], cfg["drop"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    tok = TokenizerMot(ck["vocab"][len(SPECIALS):])  # reconstruit dans l'ordre
    tok.itos = ck["vocab"]
    tok.stoi = {m: i for i, m in enumerate(tok.itos)}
    return model, tok


# ════════════════════════════════════════════════════════════════
# 5. GÉNÉRATION / DIALOGUE
# ════════════════════════════════════════════════════════════════
def cle_cmd(s):
    """Clé de commande : minuscule, sans accents ni ponctuation."""
    s = "".join(c for c in unicodedata.normalize("NFD", s.lower())
                if unicodedata.category(c) != "Mn")
    s = s.replace("'", " ").replace("\u2019", " ")
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def parler(model, tok, amorce=None, temperature=0.9, top_k=20):
    device = next(model.parameters()).device
    if amorce:
        ids = tok.encode_phrase(amorce, bos=True, eos=False)
    else:
        ids = [tok.bos]
    idx = torch.tensor([ids], device=device)
    out = model.generer(idx, max_new=model.max_len, temperature=temperature,
                        top_k=top_k, eos_id=tok.eos)
    phrase = tok.decode(out[0].tolist())
    return phrase[:1].upper() + phrase[1:] + "." if phrase else "…"


class Dialogue:
    def __init__(self, db=DB):
        self.mem = Memoire(db)
        self.model, self.tok = charger()
        self.prenom = self.mem.lire_fait("prenom")

    def _besoin_modele(self):
        return ("Je n'ai pas encore de modèle entraîné. Apprends-moi des "
                "phrases puis tape « entraine ».")

    def repondre(self, texte):
        b = texte.strip()
        cmd = cle_cmd(b)

        # présentation
        m = re.search(r"(?:je m'?appelle|mon nom est|je suis)\s+([A-Za-zÀ-ÿ]+)",
                      b, re.I)
        if m:
            self.prenom = m.group(1).capitalize()
            self.mem.noter_fait("prenom", self.prenom)
            return f"Enchanté {self.prenom} ! Je m'en souviendrai."

        # définition
        m = re.search(r"\b([A-Za-zÀ-ÿ]{2,})\s+(?:veut dire|signifie)\s+(.+)",
                      b, re.I)
        if m:
            self.mem.apprendre_definition(m.group(1).lower(),
                                          m.group(2).strip(" .!?"))
            self.mem.apprendre_phrase(b)
            return f"C'est noté : « {m.group(1).lower()} » = {m.group(2).strip()}."

        # apprendre un texte
        m = re.search(r"(?:apprends|retiens)\s+(?:ce texte|cette phrase|ceci)"
                      r"\s*:?\s*(.+)", b, re.I | re.S)
        if m:
            n = self.mem.apprendre_texte(m.group(1))
            return (f"Ingéré : {n} nouveaux mots. Tape « entraine » pour que "
                    "le transformer apprenne ce style.")

        # entraîner
        if re.fullmatch(r"entraine\w*(\s+\d+)?", cmd):
            steps = int(re.search(r"(\d+)", cmd).group(1)) if re.search(r"\d", cmd) else 400
            try:
                self.model, self.tok = entrainer(self.mem, steps=steps, verbose=True)
                return "Entraînement terminé — demande-moi de parler."
            except RuntimeError as e:
                return str(e)

        # parler / générer (avant les stats : « parle avec ta mémoire »)
        mots_gen = ("parle", "genere", "invente", "raconte", "dis quelque chose")
        if any(cmd == k or cmd.startswith(k + " ") for k in mots_gen) \
                or cmd.startswith("parle avec"):
            if not self.model:
                return self._besoin_modele()
            m = re.match(r"(?:raconte|parle de|genere|invente|continue)\s+(.+)",
                         b, re.I)
            amorce = m.group(1).strip() if m else None
            return parler(self.model, self.tok, amorce or None)

        # stats
        if any(k in cmd for k in ("que sais tu", "combien", "ta memoire",
                                  "tes stats")):
            s = self.mem.stats()
            return (f"Mémoire : {s['mots']} mots, {s['phrases']} phrases, "
                    f"{s['definitions']} définitions."
                    + ("" if self.model else " (modèle non entraîné)"))

        # sinon : mémorise la phrase, et si un modèle existe, continue le texte
        self.mem.apprendre_phrase(b)
        if self.model:
            return parler(self.model, self.tok, amorce=b)
        return ("J'ai retenu cette phrase. Apprends-m'en d'autres puis "
                "« entraine ».")


# ════════════════════════════════════════════════════════════════
# 6. DÉMO + CLI
# ════════════════════════════════════════════════════════════════
def corpus_demo():
    import random
    random.seed(1)
    sujets = ["le chevalier", "la princesse", "le roi", "le dragon",
              "la sorcière", "le marchand", "le renard", "la reine"]
    verbes = ["protège", "regarde", "cherche", "trouve", "aime", "suit",
              "défie", "écoute"]
    lieux = ["le royaume", "la forêt", "le château", "le village",
             "la montagne", "le jardin", "la rivière", "la cité"]
    fins = ["avec courage", "en silence", "chaque matin", "sous la lune",
            "près du feu", "pour toujours"]
    phrases = []
    for _ in range(500):
        phrases.append(f"{random.choice(sujets)} {random.choice(verbes)} "
                       f"{random.choice(lieux)} {random.choice(fins)}")
    return phrases


def demo():
    for f in (DB, PT):
        if os.path.exists(f):
            os.remove(f)
    mem = Memoire()
    print("→ Apprentissage du corpus en mémoire…")
    n = 0
    for p in corpus_demo():
        n += mem.apprendre_phrase(p)
    print(f"  {mem.stats()['phrases']} phrases, {mem.stats()['mots']} mots appris.\n")

    print("→ Entraînement du transformer sur la mémoire…")
    model, tok = entrainer(mem, steps=300, dim=128, layers=3, heads=4,
                           seq=24, batch=48, lr=3e-3)

    print("\n→ « Parle avec ta mémoire » (génération transformer) :")
    for _ in range(6):
        print("   •", parler(model, tok, temperature=0.9, top_k=15))
    print("\n→ Avec une amorce « le dragon » :")
    for _ in range(3):
        print("   •", parler(model, tok, amorce="le dragon",
                             temperature=0.8, top_k=10))
    print(f"\n→ Mémoire ({DB}) et modèle ({PT}) sauvegardés. "
          "Relance : python jlq_transformer.py chat")


def chat():
    d = Dialogue()
    s = d.mem.stats()
    etat = "prêt" if d.model else "à entraîner"
    print(f"JLQ-Transformer — {s['mots']} mots, {s['phrases']} phrases "
          f"({etat}). 'exit' pour quitter.\n")
    while True:
        try:
            u = input("Toi > ").strip()
        except (EOFError, KeyboardInterrupt):
            print(); break
        if u.lower() in ("exit", "quit"):
            print("Bot > Au revoir !"); break
        print("Bot >", d.repondre(u), "\n")


def main():
    p = argparse.ArgumentParser(description="JLQ-Transformer à mémoire")
    sub = p.add_subparsers(dest="cmd")
    sub.add_parser("demo")
    sub.add_parser("chat")
    a = sub.add_parser("apprends"); a.add_argument("texte")
    af = sub.add_parser("apprends-fichier"); af.add_argument("fichier")
    tr = sub.add_parser("entraine"); tr.add_argument("--steps", type=int, default=400)
    pa = sub.add_parser("parle"); pa.add_argument("--amorce", default=None)
    args = p.parse_args()

    if args.cmd in (None, "demo"):
        return demo()
    if args.cmd == "chat":
        return chat()
    if args.cmd == "apprends":
        mem = Memoire(); n = mem.apprendre_texte(args.texte)
        print(f"Appris ({n} nouveaux mots). Stats : {mem.stats()}"); return
    if args.cmd == "apprends-fichier":
        mem = Memoire()
        with open(args.fichier, encoding="utf-8") as f:
            n = mem.apprendre_texte(f.read())
        print(f"Appris ({n} nouveaux mots). Stats : {mem.stats()}"); return
    if args.cmd == "entraine":
        entrainer(Memoire(), steps=args.steps); return
    if args.cmd == "parle":
        model, tok = charger()
        if not model:
            print("Aucun modèle. Fais 'entraine' d'abord."); return
        print(parler(model, tok, amorce=args.amorce))


if __name__ == "__main__":
    main()
