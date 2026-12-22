#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
════════════════════════════════════════════════════════════════════
  JLQ-Chatbot — Transformer conversationnel (mode question → réponse)
════════════════════════════════════════════════════════════════════

Différence avec jlq_transformer.py (qui générait des phrases libres) :
ici le transformer est entraîné en mode DIALOGUE sur des paires
(message → réponse), avec des tokens spéciaux <user> et <bot>.

  Entraînement :   <bos><user> ton message <bot> ma réponse <eos>
                   (la perte n'est calculée QUE sur la réponse)
  Inférence    :   <bos><user> ton message <bot> → le modèle génère

Architecture transformer : style Qwen (RoPE, RMSNorm, GQA, SwiGLU),
tokenizer au niveau MOT (ponctuation et apostrophes gérées → réponses
naturelles). Mémoire des dialogues en SQLite : on peut lui apprendre de
nouvelles paires puis réentraîner.

Persistance : jlq_chat.db (dialogues) + jlq_chatbot.pt (modèle + vocab)

Usage :
  python jlq_chatbot.py chatbot            # entraîne si besoin puis discute
  python jlq_chatbot.py entraine --steps 600
  python jlq_chatbot.py apprends "salut => coucou, ça va ?"
  python jlq_chatbot.py repond "bonjour"
"""

import argparse
import math
import os
import re
import sys
import time
import sqlite3
import unicodedata
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F

DB = "jlq_chat.db"
PT = "jlq_chatbot.pt"
# 0:pad 1:bos 2:eos 3:unk 4:<user> 5:<bot>
SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>", "<user>", "<bot>"]
PAD, BOS, EOS, UNK, USER, BOT = range(6)


# ════════════════════════════════════════════════════════════════
# 1. TOKENISATION (mots + ponctuation, accents/apostrophes préservés)
# ════════════════════════════════════════════════════════════════
def toks(texte):
    """Mots (avec ' et - internes) et ponctuation comme tokens séparés."""
    return re.findall(r"[0-9a-zà-ÿ]+(?:['’\-][0-9a-zà-ÿ]+)*|[.,!?;:]",
                      texte.lower())


def detok(tokens):
    """Recompose une phrase lisible (ponctuation à la française)."""
    s = " ".join(tokens)
    s = re.sub(r"\s+([.,])", r"\1", s)          # pas d'espace avant . ,
    s = re.sub(r"\s*([?!;:])", r" \1", s)       # espace fine avant ? ! ; :
    s = re.sub(r"\s+", " ", s).replace("’", "'").strip()
    s = re.sub(r"([.!?])\s+([a-zà-ÿ])",
               lambda m: m.group(1) + " " + m.group(2).upper(), s)
    return s[:1].upper() + s[1:] if s else ""


# ════════════════════════════════════════════════════════════════
# 2. MÉMOIRE DES DIALOGUES (SQLite)
# ════════════════════════════════════════════════════════════════
class Memoire:
    def __init__(self, path=DB):
        self.cx = sqlite3.connect(path)
        self.cx.executescript("""
        CREATE TABLE IF NOT EXISTS dialogues(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            question TEXT, reponse TEXT, maj TEXT,
            UNIQUE(question, reponse));
        CREATE TABLE IF NOT EXISTS faits(cle TEXT PRIMARY KEY, valeur TEXT);
        """)
        self.cx.commit()

    def apprendre_dialogue(self, q, r):
        q, r = q.strip(), r.strip()
        if not q or not r:
            return
        self.cx.execute(
            "INSERT OR IGNORE INTO dialogues(question,reponse,maj) VALUES(?,?,?)",
            (q, r, datetime.now().isoformat(timespec="seconds")))
        self.cx.commit()

    def dialogues(self):
        return self.cx.execute("SELECT question,reponse FROM dialogues").fetchall()

    def vocabulaire(self):
        vocab = {}
        for q, r in self.dialogues():
            for mot in toks(q) + toks(r):
                vocab[mot] = vocab.get(mot, 0) + 1
        return [m for m, _ in sorted(vocab.items(), key=lambda kv: -kv[1])]

    def noter_fait(self, c, v):
        self.cx.execute("INSERT INTO faits(cle,valeur) VALUES(?,?) "
                        "ON CONFLICT(cle) DO UPDATE SET valeur=excluded.valeur",
                        (c, v))
        self.cx.commit()

    def lire_fait(self, c):
        r = self.cx.execute("SELECT valeur FROM faits WHERE cle=?", (c,)).fetchone()
        return r[0] if r else None

    def nb(self):
        return self.cx.execute("SELECT COUNT(*) FROM dialogues").fetchone()[0]


# ════════════════════════════════════════════════════════════════
# 3. TOKENIZER
# ════════════════════════════════════════════════════════════════
class Tokenizer:
    def __init__(self, vocab):
        self.itos = SPECIALS + [m for m in vocab if m not in SPECIALS]
        self.stoi = {m: i for i, m in enumerate(self.itos)}

    @property
    def taille(self):
        return len(self.itos)

    def enc(self, texte):
        return [self.stoi.get(m, UNK) for m in toks(texte)]

    def exemple(self, q, r):
        """<bos><user> q <bot> r <eos> + masque d'apprentissage (réponse seule)."""
        tete = [BOS, USER] + self.enc(q) + [BOT]
        rep = self.enc(r) + [EOS]
        ids = tete + rep
        learn = [False] * len(tete) + [True] * len(rep)
        return ids, learn

    def contexte(self, q):
        return [BOS, USER] + self.enc(q) + [BOT]

    def decode(self, ids):
        return detok([self.itos[i] for i in ids if i >= len(SPECIALS)])


# ════════════════════════════════════════════════════════════════
# 4. TRANSFORMER (style Qwen, compact) — identique à jlq_transformer
# ════════════════════════════════════════════════════════════════
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__(); self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def rope(hd, n, theta=10000.0):
    f = 1.0 / (theta ** (torch.arange(0, hd, 2).float() / hd))
    a = torch.outer(torch.arange(n).float(), f)
    return torch.cos(a), torch.sin(a)


def app_rope(x, cos, sin):
    T = x.size(2); cos, sin = cos[:T].to(x.dtype), sin[:T].to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    o = torch.empty_like(x)
    o[..., 0::2] = x1 * cos - x2 * sin
    o[..., 1::2] = x1 * sin + x2 * cos
    return o


class Attn(nn.Module):
    def __init__(self, dim, nh, nkv, drop):
        super().__init__()
        self.nh, self.nkv, self.hd = nh, nkv, dim // nh
        self.wq = nn.Linear(dim, nh * self.hd, bias=False)
        self.wk = nn.Linear(dim, nkv * self.hd, bias=False)
        self.wv = nn.Linear(dim, nkv * self.hd, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False); self.drop = drop

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        q = self.wq(x).view(B, T, self.nh, self.hd).transpose(1, 2)
        k = self.wk(x).view(B, T, self.nkv, self.hd).transpose(1, 2)
        v = self.wv(x).view(B, T, self.nkv, self.hd).transpose(1, 2)
        q, k = app_rope(q, cos, sin), app_rope(k, cos, sin)
        rep = self.nh // self.nkv
        k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.drop if self.training else 0.0)
        return self.wo(y.transpose(1, 2).contiguous().view(B, T, C))


class SwiGLU(nn.Module):
    def __init__(self, dim):
        super().__init__()
        h = 64 * (((int(dim * 8 / 3)) + 63) // 64)
        self.g = nn.Linear(dim, h, bias=False)
        self.u = nn.Linear(dim, h, bias=False)
        self.d = nn.Linear(h, dim, bias=False)

    def forward(self, x):
        return self.d(F.silu(self.g(x)) * self.u(x))


class Block(nn.Module):
    def __init__(self, dim, nh, nkv, drop):
        super().__init__()
        self.an, self.at = RMSNorm(dim), Attn(dim, nh, nkv, drop)
        self.mn, self.mp = RMSNorm(dim), SwiGLU(dim)
        self.dp = nn.Dropout(drop)

    def forward(self, x, cos, sin):
        x = x + self.dp(self.at(self.an(x), cos, sin))
        return x + self.dp(self.mp(self.mn(x)))


class Transformer(nn.Module):
    def __init__(self, vocab, dim=160, n_layers=4, n_heads=4, max_len=48, drop=0.1):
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
        c, s = rope(dim // n_heads, max_len)
        self.register_buffer("cos", c, persistent=False)
        self.register_buffer("sin", s, persistent=False)
        self.apply(lambda m: nn.init.normal_(m.weight, std=0.02)
                   if isinstance(m, (nn.Linear, nn.Embedding)) else None)

    def forward(self, idx, targets=None):
        x = self.emb(idx)
        for b in self.blocks:
            x = b(x, self.cos, self.sin)
        x = self.norm(x)
        if targets is not None:
            logits = self.head(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)),
                                   targets.view(-1), ignore_index=PAD)
            return logits, loss
        return self.head(x[:, [-1], :]), None

    def nparams(self):
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def repondre(self, ctx_ids, max_new=40, temperature=0.55, top_k=8,
                 rep_penalty=1.4):
        self.eval()
        device = next(self.parameters()).device
        idx = torch.tensor([ctx_ids], device=device)
        sortie = []
        for _ in range(max_new):
            logits, _ = self(idx[:, -self.max_len:])
            logits = logits[:, -1, :] / temperature
            # pénalité de répétition sur les tokens déjà générés (anti-boucle)
            for t in set(sortie):
                logits[0, t] /= rep_penalty
            if top_k:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            for t in (PAD, BOS, USER):
                logits[0, t] = -float("inf")
            nxt = torch.multinomial(F.softmax(logits, -1), 1)
            tid = nxt.item()
            if tid == EOS:
                break
            sortie.append(tid)
            idx = torch.cat([idx, nxt], 1)
        return sortie


# ════════════════════════════════════════════════════════════════
# 5. ENTRAÎNEMENT (perte sur la réponse uniquement)
# ════════════════════════════════════════════════════════════════
def preparer(mem, tok):
    exemples = []
    maxlen = 8
    for q, r in mem.dialogues():
        ids, learn = tok.exemple(q, r)
        exemples.append((ids, learn))
        maxlen = max(maxlen, len(ids))
    return exemples, maxlen


def batch(exemples, maxlen, bs, device):
    import random
    ech = random.sample(exemples, min(bs, len(exemples)))
    X, Y = [], []
    for ids, learn in ech:
        ids = ids[:maxlen]; learn = learn[:maxlen]
        pad = maxlen - len(ids)
        seq = ids + [PAD] * pad
        lrn = learn + [False] * pad
        x = seq[:-1]
        y = [(seq[i + 1] if lrn[i + 1] else PAD) for i in range(len(seq) - 1)]
        X.append(x); Y.append(y)
    return (torch.tensor(X, device=device), torch.tensor(Y, device=device))


def entrainer(mem, steps=600, dim=160, layers=4, heads=4, bs=32,
              lr=3e-3, verbose=True):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = Tokenizer(mem.vocabulaire())
    exemples, maxlen = preparer(mem, tok)
    if not exemples:
        raise RuntimeError("Aucun dialogue en mémoire.")
    model = Transformer(tok.taille, dim=dim, n_layers=layers,
                        n_heads=heads, max_len=maxlen).to(device)
    if verbose:
        print(f"Vocab {tok.taille} | {model.nparams()/1e3:.0f}K params | "
              f"{len(exemples)} dialogues | ctx {maxlen} | {device}")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    model.train(); t0 = time.time()
    for step in range(steps):
        x, y = batch(exemples, maxlen, bs, device)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if verbose and (step % max(1, steps // 8) == 0 or step == steps - 1):
            print(f"  step {step:4d} | loss {loss.item():.3f} | {time.time()-t0:.0f}s")
    torch.save({"model": model.state_dict(), "cfg": model.cfg,
                "vocab": tok.itos}, PT)
    if verbose:
        print(f"Chatbot entraîné → {PT}")
    return model, tok


def charger(device="cpu"):
    if not os.path.exists(PT):
        return None, None
    ck = torch.load(PT, map_location=device, weights_only=False)
    c = ck["cfg"]
    model = Transformer(c["vocab"], c["dim"], c["n_layers"], c["n_heads"],
                        c["max_len"], c["drop"]).to(device)
    model.load_state_dict(ck["model"]); model.eval()
    tok = Tokenizer([]); tok.itos = ck["vocab"]
    tok.stoi = {m: i for i, m in enumerate(tok.itos)}
    return model, tok


# ════════════════════════════════════════════════════════════════
# 6. CORPUS DE DIALOGUES DE BASE (français)
# ════════════════════════════════════════════════════════════════
def corpus_base():
    """Paires (message, réponse) variées pour amorcer le chatbot."""
    paires = []

    def add(qs, rs):
        for q in qs:
            for r in rs:
                paires.append((q, r))

    add(["bonjour", "salut", "coucou", "hello", "bonsoir", "hey"],
        ["Bonjour ! Comment puis-je t'aider ?", "Salut ! Comment ça va ?",
         "Coucou ! Ravi de te parler.", "Bonjour ! Que puis-je faire pour toi ?"])
    add(["ça va", "comment ça va", "comment vas-tu", "tu vas bien", "la forme ?"],
        ["Je vais très bien, merci ! Et toi ?", "Tout va bien de mon côté !",
         "Ça va super, merci de demander."])
    add(["qui es-tu", "tu es qui", "c'est quoi ton nom", "comment tu t'appelles",
         "présente-toi"],
        ["Je suis JLQ, un chatbot transformer.",
         "Je m'appelle JLQ, ton assistant conversationnel.",
         "Moi c'est JLQ, un petit modèle de dialogue."])
    add(["que peux-tu faire", "tu sais faire quoi", "à quoi tu sers",
         "quelles sont tes capacités"],
        ["Je peux discuter, répondre à tes questions et apprendre.",
         "Je réponds à tes messages et je m'améliore avec l'entraînement.",
         "Je bavarde, j'apprends de nouvelles réponses et je m'en souviens."])
    add(["merci", "merci beaucoup", "je te remercie", "c'est gentil"],
        ["Avec plaisir !", "De rien !", "Je t'en prie.", "C'est normal !"])
    add(["au revoir", "à bientôt", "bye", "à plus", "salut à toi", "bonne nuit"],
        ["Au revoir !", "À bientôt !", "Bonne journée !", "À la prochaine !"])
    add(["quel temps fait-il", "il fait beau ?", "la météo"],
        ["Je n'ai pas la météo, mais j'espère qu'il fait beau chez toi !",
         "Je ne vois pas le ciel, mais raconte-moi le tien !"])
    add(["tu es intelligent ?", "tu es un vrai cerveau ?", "tu réfléchis ?"],
        ["Je suis un petit modèle, mais j'apprends vite !",
         "Je fais de mon mieux avec ce que j'ai appris."])
    add(["raconte une blague", "fais-moi rire", "une blague"],
        ["Pourquoi le code est triste ? Parce qu'il a trop de bugs !",
         "Je préfère écouter : raconte-m'en une !"])
    add(["j'aime le code", "j'adore programmer", "je code en python"],
        ["Le code, c'est génial ! Sur quoi travailles-tu ?",
         "Super ! Python est un excellent choix.",
         "J'adore ça aussi, dis-m'en plus !"])
    add(["je suis fatigué", "je suis crevé", "j'ai sommeil"],
        ["Repose-toi bien, tu le mérites.",
         "Une bonne pause fait du bien, prends soin de toi."])
    add(["je suis content", "je suis heureux", "je suis de bonne humeur"],
        ["C'est une excellente nouvelle !", "Ça fait plaisir à entendre !"])
    add(["je ne sais pas", "aucune idée", "je sais pas"],
        ["Pas de souci, on peut en parler ensemble.",
         "Ce n'est pas grave, prends ton temps."])
    add(["oui", "d'accord", "carrément", "exactement"],
        ["Parfait !", "Très bien !", "Génial !"])
    add(["non", "pas vraiment", "pas du tout"],
        ["D'accord, pas de problème.", "Compris, on fait autrement."])
    add(["aide-moi", "j'ai besoin d'aide", "tu peux m'aider ?"],
        ["Bien sûr, explique-moi ce qu'il te faut.",
         "Avec plaisir, dis-moi tout."])
    add(["c'est quoi python", "parle-moi de python", "python c'est quoi"],
        ["Python est un langage de programmation simple et puissant.",
         "Python, c'est un langage lisible, parfait pour débuter."])
    add(["c'est quoi un transformer", "parle-moi des transformers"],
        ["Un transformer est un réseau de neurones basé sur l'attention.",
         "C'est le modèle qui me fait fonctionner, fondé sur l'attention."])
    return paires


# ════════════════════════════════════════════════════════════════
# 7. CHATBOT (routage + génération)
# ════════════════════════════════════════════════════════════════
class Chatbot:
    def __init__(self, db=DB):
        self.mem = Memoire(db)
        if self.mem.nb() == 0:                     # amorçage au premier lancement
            for q, r in corpus_base():
                self.mem.apprendre_dialogue(q, r)
        self.model, self.tok = charger()
        self.prenom = self.mem.lire_fait("prenom")

    def assurer_modele(self, steps=600):
        if self.model is None:
            print("(Premier entraînement du chatbot…)")
            self.model, self.tok = entrainer(self.mem, steps=steps)

    def repondre(self, message, temperature=0.55, top_k=8):
        b = message.strip()

        # mémorise le prénom (règle utile hors modèle)
        m = re.search(r"(?:je m'appelle|mon nom est|je suis)\s+([A-Za-zÀ-ÿ]+)",
                      b, re.I)
        if m and m.group(1).lower() not in ("un", "une", "content", "fatigué",
                                            "heureux", "là"):
            self.prenom = m.group(1).capitalize()
            self.mem.noter_fait("prenom", self.prenom)
            return f"Enchanté {self.prenom} ! Je retiens ton prénom."

        # apprendre une nouvelle paire : « apprends: question => reponse »
        m = re.match(r"apprends\s*:?\s*(.+?)\s*=>\s*(.+)", b, re.I | re.S)
        if m:
            self.mem.apprendre_dialogue(m.group(1).strip(), m.group(2).strip())
            return ("C'est appris ! Tape « entraine » pour que je l'intègre "
                    "vraiment à mes réponses.")

        # filet de sécurité : si le message ressemble fort à une paire connue,
        # renvoyer la réponse exacte (plus fiable que la génération sur petit modèle)
        exact = self._recuperer(b)
        if exact:
            return exact

        self.assurer_modele()
        ctx = self.tok.contexte(b)
        ids = self.model.repondre(ctx, temperature=temperature, top_k=top_k)
        rep = self.tok.decode(ids)
        return rep or "Hmm, je ne sais pas encore répondre à ça."

    def _recuperer(self, message, seuil=0.7):
        """Cherche la réponse d'une question mémorisée très proche (mots communs)."""
        def norm(s):
            s = "".join(c for c in unicodedata.normalize("NFD", s.lower())
                        if unicodedata.category(c) != "Mn")
            return set(re.findall(r"[a-z0-9]+", s))
        cible = norm(message)
        if not cible:
            return None
        best, meilleur = None, 0.0
        for q, r in self.mem.dialogues():
            qs = norm(q)
            if not qs:
                continue
            score = len(cible & qs) / len(qs)
            if score > meilleur:
                best, meilleur = r, score
        return best if meilleur >= seuil else None


# ════════════════════════════════════════════════════════════════
# 8. CLI
# ════════════════════════════════════════════════════════════════
def boucle_chat(temperature=0.8):
    bot = Chatbot()
    bot.assurer_modele()
    salut = f"Rebonjour {bot.prenom} !" if bot.prenom else "Bonjour !"
    print(f"\nJLQ-Chatbot prêt. {salut} (tape 'exit' pour quitter, "
          "« apprends: q => r » pour m'apprendre une réponse)\n")
    while True:
        try:
            u = input("Toi > ").strip()
        except (EOFError, KeyboardInterrupt):
            print(); break
        if not u:
            continue
        if u.lower() in ("exit", "quit"):
            print("Bot > Au revoir !"); break
        if re.fullmatch(r"entraine\w*(\s+\d+)?", u.lower()):
            n = re.search(r"\d+", u)
            bot.model, bot.tok = entrainer(bot.mem, steps=int(n.group()) if n else 600)
            print("Bot > Réentraîné !\n"); continue
        print("Bot >", bot.repondre(u), "\n")


def demo():
    for f in (DB, PT):
        if os.path.exists(f):
            os.remove(f)
    mem = Memoire()
    for q, r in corpus_base():
        mem.apprendre_dialogue(q, r)
    print(f"→ {mem.nb()} dialogues en mémoire. Entraînement…")
    model, tok = entrainer(mem, steps=600)
    bot = Chatbot()
    print("\n→ Conversation de démonstration :\n")
    for msg in ["Bonjour !", "comment ça va ?", "qui es-tu ?",
                "que peux-tu faire ?", "c'est quoi python ?",
                "raconte une blague", "j'adore programmer", "merci beaucoup",
                "au revoir"]:
        print("Toi >", msg)
        print("Bot >", bot.repondre(msg), "\n")


def main():
    p = argparse.ArgumentParser(description="JLQ-Chatbot transformer")
    sub = p.add_subparsers(dest="cmd")
    sub.add_parser("demo"); sub.add_parser("chatbot")
    tr = sub.add_parser("entraine"); tr.add_argument("--steps", type=int, default=600)
    ap = sub.add_parser("apprends"); ap.add_argument("paire")   # "q => r"
    rp = sub.add_parser("repond"); rp.add_argument("message")
    a = p.parse_args()

    if a.cmd in (None, "chatbot"):
        return boucle_chat()
    if a.cmd == "demo":
        return demo()
    if a.cmd == "entraine":
        return entrainer(Memoire(), steps=a.steps)
    if a.cmd == "apprends":
        mem = Memoire()
        if "=>" in a.paire:
            q, r = a.paire.split("=>", 1)
            mem.apprendre_dialogue(q, r); print("Appris. Total :", mem.nb())
        else:
            print("Format attendu : \"question => réponse\"")
        return
    if a.cmd == "repond":
        print(Chatbot().repondre(a.message))


if __name__ == "__main__":
    main()
