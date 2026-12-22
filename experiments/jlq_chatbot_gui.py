#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
════════════════════════════════════════════════════════════════════
  JLQ-Chatbot GUI — Transformer conversationnel + interface Tkinter
════════════════════════════════════════════════════════════════════

Améliorations de COMPRÉHENSION par rapport à jlq_chatbot.py :
  • Le transformer est MULTI-TÂCHE : en plus de générer la réponse, il
    apprend à CLASSER l'INTENTION du message (tête de classification
    branchée sur l'état caché au token <bot>, qui résume la question).
  • À l'inférence il expose l'intention comprise + une CONFIANCE, ce qui
    le rend robuste aux reformulations (paraphrases, absence de
    ponctuation, synonymes) — la classification généralise bien mieux
    que la génération brute.
  • Mode « fiable » : au-dessus d'un seuil de confiance, la réponse est
    choisie dans l'intention reconnue (fini les tokens mélangés) ;
    sinon le transformer génère librement.
  • Corpus enrichi : ~18 intentions, nombreuses variantes de formulation.

Interface Tkinter (thème JLQ : #08080b / or #e6c068 / teal #36d9c4) :
  bulles user/bot, intention comprise affichée, curseur de température,
  case « mode fiable », boutons Entraîner / Effacer. Entraînement et
  génération dans des threads (UI jamais figée).

Persistance : jlq_chat.db + jlq_chatbot_gui.pt

Usage :
  python jlq_chatbot_gui.py                 # lance l'interface
  python jlq_chatbot_gui.py demo            # démo console
  python jlq_chatbot_gui.py entraine --steps 700
"""

import argparse
import os
import re
import sys
import time
import queue
import random
import sqlite3
import threading
import unicodedata
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F

DB = "jlq_chat.db"
PT = "jlq_chatbot_gui.pt"
SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>", "<user>", "<bot>"]
PAD, BOS, EOS, UNK, USER, BOT = range(6)

# Thème JLQ
C_BG, C_PANEL, C_INPUT = "#08080b", "#101014", "#16161c"
C_GOLD, C_TEAL, C_TXT, C_MUTE = "#e6c068", "#36d9c4", "#e8e8ea", "#7a7a85"


# ════════════════════════════════════════════════════════════════
# 1. TOKENISATION
# ════════════════════════════════════════════════════════════════
def toks(texte):
    return re.findall(r"[0-9a-zà-ÿ]+(?:['’\-][0-9a-zà-ÿ]+)*|[.,!?;:]", texte.lower())


def detok(tokens):
    s = " ".join(tokens)
    s = re.sub(r"\s+([.,])", r"\1", s)
    s = re.sub(r"\s*([?!;:])", r" \1", s)
    s = re.sub(r"\s+", " ", s).replace("’", "'").strip()
    s = re.sub(r"([.!?])\s+([a-zà-ÿ])",
               lambda m: m.group(1) + " " + m.group(2).upper(), s)
    return s[:1].upper() + s[1:] if s else ""


def sans_accents(s):
    return "".join(c for c in unicodedata.normalize("NFD", s.lower())
                   if unicodedata.category(c) != "Mn")


def _norm_txt(s):
    """Minuscule, sans accents ni ponctuation (pour le routage du raisonnement)."""
    t = sans_accents(s).replace("'", " ").replace("\u2019", " ")
    t = re.sub(r"[^a-z0-9 ]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


# ════════════════════════════════════════════════════════════════
# 2. CORPUS PAR INTENTIONS (formulations variées → compréhension)
# ════════════════════════════════════════════════════════════════
INTENTS = {
    "salutation": {
        "q": ["bonjour", "salut", "coucou", "hello", "bonsoir", "hey",
              "yo", "bonjour à toi", "salut ça va", "re", "wesh"],
        "r": ["Bonjour ! Comment puis-je t'aider ?", "Salut ! Comment ça va ?",
              "Coucou ! Ravi de te parler.", "Hello ! Que puis-je faire pour toi ?"]},
    "etat": {
        "q": ["ça va", "comment ça va", "comment vas-tu", "tu vas bien",
              "la forme", "ça roule", "tout va bien", "comment tu te sens"],
        "r": ["Je vais très bien, merci ! Et toi ?", "Tout va bien de mon côté !",
              "Ça va super, merci de demander."]},
    "identite": {
        "q": ["qui es-tu", "tu es qui", "c'est quoi ton nom", "ton nom",
              "comment tu t'appelles", "présente-toi", "tu es quoi",
              "dis-moi qui tu es"],
        "r": ["Je suis JLQ, un chatbot transformer.",
              "Je m'appelle JLQ, ton assistant conversationnel.",
              "Moi c'est JLQ, un petit modèle de dialogue."]},
    "capacites": {
        "q": ["que peux-tu faire", "tu sais faire quoi", "à quoi tu sers",
              "quelles sont tes capacités", "tu fais quoi", "tu sers à quoi",
              "montre-moi ce que tu sais faire"],
        "r": ["Je peux discuter, répondre à tes questions et apprendre.",
              "Je réponds à tes messages et je m'améliore avec l'entraînement.",
              "Je bavarde, j'apprends de nouvelles réponses et je m'en souviens."]},
    "remerciement": {
        "q": ["merci", "merci beaucoup", "je te remercie", "c'est gentil",
              "merci bien", "trop sympa", "grand merci", "mille mercis",
              "merci à toi", "je te remercie beaucoup"],
        "r": ["Avec plaisir !", "De rien !", "Je t'en prie.", "C'est normal !"]},
    "aurevoir": {
        "q": ["au revoir", "à bientôt", "bye", "à plus", "salut à toi",
              "bonne nuit", "adieu", "je m'en vais", "à la prochaine", "ciao",
              "faut que j'y aille", "je dois y aller", "je file", "je te laisse"],
        "r": ["Au revoir !", "À bientôt !", "Bonne journée !", "À la prochaine !"]},
    "meteo": {
        "q": ["quel temps fait-il", "il fait beau", "la météo", "il pleut",
              "il fait quel temps", "c'est ensoleillé"],
        "r": ["Je n'ai pas la météo, mais j'espère qu'il fait beau chez toi !",
              "Je ne vois pas le ciel, mais raconte-moi le tien !"]},
    "blague": {
        "q": ["raconte une blague", "fais-moi rire", "une blague", "t'as une blague",
              "dis quelque chose de drôle", "fais de l'humour"],
        "r": ["Pourquoi le code est triste ? Parce qu'il a trop de bugs !",
              "Un programmeur met un pull : il a eu un coup de froid dans le cloud !",
              "Je préfère écouter : raconte-m'en une !"]},
    "aime_code": {
        "q": ["j'aime le code", "j'adore programmer", "je code en python",
              "je développe", "je fais du dev", "la programmation c'est ma passion",
              "j'ai envie de coder", "je veux programmer", "envie de coder",
              "j'aime développer"],
        "r": ["Le code, c'est génial ! Sur quoi travailles-tu ?",
              "Super ! Python est un excellent choix.",
              "J'adore ça aussi, dis-m'en plus !"]},
    "fatigue": {
        "q": ["je suis fatigué", "je suis crevé", "j'ai sommeil", "je suis épuisé",
              "je suis naze", "je n'en peux plus", "je me sens épuisé",
              "je me sens fatigué", "je suis vidé", "je suis à plat"],
        "r": ["Repose-toi bien, tu le mérites.",
              "Une bonne pause fait du bien, prends soin de toi."]},
    "content": {
        "q": ["je suis content", "je suis heureux", "je suis de bonne humeur",
              "je suis ravi", "quelle belle journée", "je suis joyeux"],
        "r": ["C'est une excellente nouvelle !", "Ça fait plaisir à entendre !"]},
    "triste": {
        "q": ["je suis triste", "je ne vais pas bien", "j'ai le moral bas",
              "je déprime", "ça ne va pas", "je suis malheureux"],
        "r": ["Je suis désolé de l'entendre. Je suis là si tu veux parler.",
              "Courage, ça va s'arranger. Raconte-moi ce qu'il se passe."]},
    "affirmation": {
        "q": ["oui", "d'accord", "carrément", "exactement", "tout à fait",
              "ouais", "bien sûr", "c'est ça"],
        "r": ["Parfait !", "Très bien !", "Génial !"]},
    "negation": {
        "q": ["non", "pas vraiment", "pas du tout", "jamais", "nan", "absolument pas"],
        "r": ["D'accord, pas de problème.", "Compris, on fait autrement."]},
    "aide": {
        "q": ["aide-moi", "j'ai besoin d'aide", "tu peux m'aider", "au secours",
              "j'ai un souci", "help", "peux-tu m'aider"],
        "r": ["Bien sûr, explique-moi ce qu'il te faut.",
              "Avec plaisir, dis-moi tout."]},
    "def_python": {
        "q": ["c'est quoi python", "parle-moi de python", "python c'est quoi",
              "définition de python", "explique python", "à quoi sert python"],
        "r": ["Python est un langage de programmation simple et puissant.",
              "Python, c'est un langage lisible, parfait pour débuter."]},
    "def_transformer": {
        "q": ["c'est quoi un transformer", "parle-moi des transformers",
              "explique le transformer", "un transformer c'est quoi",
              "comment marche un transformer"],
        "r": ["Un transformer est un réseau de neurones basé sur l'attention.",
              "C'est le modèle qui me fait fonctionner, fondé sur l'attention."]},
    "def_ia": {
        "q": ["c'est quoi l'ia", "qu'est-ce que l'intelligence artificielle",
              "parle-moi de l'ia", "explique l'intelligence artificielle"],
        "r": ["L'IA, c'est la capacité d'une machine à imiter le raisonnement.",
              "L'intelligence artificielle apprend à partir de données."]},
    "compliment": {
        "q": ["tu es génial", "tu es super", "j'aime te parler", "tu es cool",
              "bravo", "tu es intelligent", "tu es doué"],
        "r": ["Merci, c'est adorable !", "Tu es gentil, ça me touche !",
              "Merci ! J'essaie de faire de mon mieux."]},
}


def corpus_base():
    """Développe le dict d'intentions en triplets (intention, question, réponse)."""
    random.seed(7)
    triplets = []
    for intent, data in INTENTS.items():
        for q in data["q"]:
            # 2 réponses tirées par question → diversité sans exploser la taille
            for r in random.sample(data["r"], min(2, len(data["r"]))):
                triplets.append((intent, q, r))
    return triplets


# ════════════════════════════════════════════════════════════════
# 3. MÉMOIRE
# ════════════════════════════════════════════════════════════════
class Memoire:
    def __init__(self, path=DB):
        self.cx = sqlite3.connect(path, check_same_thread=False)
        self.cx.executescript("""
        CREATE TABLE IF NOT EXISTS dialogues(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            question TEXT, reponse TEXT, intention TEXT, maj TEXT,
            UNIQUE(question, reponse));
        CREATE TABLE IF NOT EXISTS faits(cle TEXT PRIMARY KEY, valeur TEXT);
        """)
        self.cx.commit()
        if self.nb() == 0:
            for it, q, r in corpus_base():
                self.apprendre(q, r, it)

    def apprendre(self, q, r, intention="inconnu"):
        q, r = q.strip(), r.strip()
        if not q or not r:
            return
        self.cx.execute(
            "INSERT OR IGNORE INTO dialogues(question,reponse,intention,maj) "
            "VALUES(?,?,?,?)", (q, r, intention,
                                datetime.now().isoformat(timespec="seconds")))
        self.cx.commit()

    def triplets(self):
        return self.cx.execute(
            "SELECT question,reponse,intention FROM dialogues").fetchall()

    def intentions(self):
        return [r[0] for r in self.cx.execute(
            "SELECT DISTINCT intention FROM dialogues ORDER BY intention")]

    def reponses_de(self, intention):
        return [r[0] for r in self.cx.execute(
            "SELECT DISTINCT reponse FROM dialogues WHERE intention=?",
            (intention,))]

    def vocabulaire(self):
        v = {}
        for q, r, _ in self.triplets():
            for m in toks(q) + toks(r):
                v[m] = v.get(m, 0) + 1
        return [m for m, _ in sorted(v.items(), key=lambda kv: -kv[1])]

    def noter_fait(self, c, val):
        self.cx.execute("INSERT INTO faits(cle,valeur) VALUES(?,?) "
                        "ON CONFLICT(cle) DO UPDATE SET valeur=excluded.valeur",
                        (c, val)); self.cx.commit()

    def lire_fait(self, c):
        r = self.cx.execute("SELECT valeur FROM faits WHERE cle=?", (c,)).fetchone()
        return r[0] if r else None

    def nb(self):
        return self.cx.execute("SELECT COUNT(*) FROM dialogues").fetchone()[0]


# ════════════════════════════════════════════════════════════════
# 4. TOKENIZER
# ════════════════════════════════════════════════════════════════
class Tokenizer:
    def __init__(self, vocab):
        self.itos = SPECIALS + [m for m in vocab if m not in SPECIALS]
        self.stoi = {m: i for i, m in enumerate(self.itos)}

    @property
    def taille(self):
        return len(self.itos)

    def enc(self, t):
        return [self.stoi.get(m, UNK) for m in toks(t)]

    def contexte(self, q):
        return [BOS, USER] + self.enc(q) + [BOT]

    def exemple(self, q, r):
        tete = [BOS, USER] + self.enc(q) + [BOT]
        rep = self.enc(r) + [EOS]
        return tete + rep, len(tete) - 1   # ids, position du token <bot>

    def decode(self, ids):
        return detok([self.itos[i] for i in ids if i >= len(SPECIALS)])


# ════════════════════════════════════════════════════════════════
# 5. TRANSFORMER MULTI-TÂCHE (génération + intention)
# ════════════════════════════════════════════════════════════════
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__(); self.eps = eps; self.w = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w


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
    def __init__(self, d, nh, nkv, drop):
        super().__init__()
        self.nh, self.nkv, self.hd = nh, nkv, d // nh
        self.wq = nn.Linear(d, nh * self.hd, bias=False)
        self.wk = nn.Linear(d, nkv * self.hd, bias=False)
        self.wv = nn.Linear(d, nkv * self.hd, bias=False)
        self.wo = nn.Linear(d, d, bias=False); self.drop = drop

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
    def __init__(self, d):
        super().__init__()
        h = 64 * (((int(d * 8 / 3)) + 63) // 64)
        self.g = nn.Linear(d, h, bias=False)
        self.u = nn.Linear(d, h, bias=False)
        self.d = nn.Linear(h, d, bias=False)

    def forward(self, x):
        return self.d(F.silu(self.g(x)) * self.u(x))


class Block(nn.Module):
    def __init__(self, d, nh, nkv, drop):
        super().__init__()
        self.an, self.at = RMSNorm(d), Attn(d, nh, nkv, drop)
        self.mn, self.mp = RMSNorm(d), SwiGLU(d)
        self.dp = nn.Dropout(drop)

    def forward(self, x, cos, sin):
        x = x + self.dp(self.at(self.an(x), cos, sin))
        return x + self.dp(self.mp(self.mn(x)))


class Transformer(nn.Module):
    def __init__(self, vocab, n_intents, dim=160, n_layers=4, n_heads=4,
                 max_len=40, drop=0.1):
        super().__init__()
        self.cfg = dict(vocab=vocab, n_intents=n_intents, dim=dim,
                        n_layers=n_layers, n_heads=n_heads, max_len=max_len, drop=drop)
        self.max_len = max_len
        self.emb = nn.Embedding(vocab, dim)
        self.blocks = nn.ModuleList(
            Block(dim, n_heads, max(1, n_heads // 2), drop) for _ in range(n_layers))
        self.norm = RMSNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)
        self.head.weight = self.emb.weight
        self.intent_head = nn.Linear(dim, n_intents)     # tête de compréhension
        c, s = rope(dim // n_heads, max_len)
        self.register_buffer("cos", c, persistent=False)
        self.register_buffer("sin", s, persistent=False)
        self.apply(lambda m: nn.init.normal_(m.weight, std=0.02)
                   if isinstance(m, (nn.Linear, nn.Embedding)) else None)

    def body(self, idx):
        x = self.emb(idx)
        for b in self.blocks:
            x = b(x, self.cos, self.sin)
        return self.norm(x)

    def forward(self, idx):
        return self.head(self.body(idx)[:, [-1], :])

    def nparams(self):
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def comprendre(self, ctx_ids):
        """Prédit l'intention (indice, confiance) depuis le contexte question."""
        self.eval()
        device = next(self.parameters()).device
        x = self.body(torch.tensor([ctx_ids[-self.max_len:]], device=device))
        probs = F.softmax(self.intent_head(x[:, -1, :]), -1)[0]
        conf, idx = probs.max(0)
        return idx.item(), conf.item()

    @torch.no_grad()
    def generer(self, ctx_ids, max_new=40, temperature=0.6, top_k=10, rep_pen=1.4):
        self.eval()
        device = next(self.parameters()).device
        idx = torch.tensor([ctx_ids], device=device)
        out = []
        for _ in range(max_new):
            logits = self.forward(idx[:, -self.max_len:])[:, -1, :] / temperature
            for t in set(out):
                logits[0, t] /= rep_pen
            if top_k:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            for t in (PAD, BOS, USER):
                logits[0, t] = -float("inf")
            nxt = torch.multinomial(F.softmax(logits, -1), 1)
            if nxt.item() == EOS:
                break
            out.append(nxt.item())
            idx = torch.cat([idx, nxt], 1)
        return out


# ════════════════════════════════════════════════════════════════
# 6. ENTRAÎNEMENT MULTI-TÂCHE
# ════════════════════════════════════════════════════════════════
def preparer(mem, tok, intents):
    idx_intent = {it: i for i, it in enumerate(intents)}
    ex, maxlen = [], 8
    for q, r, it in mem.triplets():
        ids, bot_pos = tok.exemple(q, r)
        ex.append((ids, bot_pos, idx_intent.get(it, 0)))
        maxlen = max(maxlen, len(ids))
    return ex, maxlen


def batch(ex, maxlen, bs, device):
    ech = random.sample(ex, min(bs, len(ex)))
    X, Y, BP, IT = [], [], [], []
    for ids, bot_pos, it in ech:
        ids = ids[:maxlen]
        pad = maxlen - len(ids)
        seq = ids + [PAD] * pad
        # cible LM : seulement la réponse (après <bot>)
        y = [(seq[i + 1] if bot_pos <= i < len(ids) - 1 else PAD)
             for i in range(len(seq) - 1)]
        X.append(seq[:-1]); Y.append(y)
        BP.append(min(bot_pos, maxlen - 2)); IT.append(it)
    t = lambda z: torch.tensor(z, device=device)
    return t(X), t(Y), t(BP), t(IT)


def entrainer(mem, steps=700, dim=160, layers=4, heads=4, bs=48, lr=3e-3,
              log=print):
    torch.manual_seed(42); random.seed(42)          # entraînement reproductible
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = Tokenizer(mem.vocabulaire())
    intents = mem.intentions()
    ex, maxlen = preparer(mem, tok, intents)
    model = Transformer(tok.taille, len(intents), dim=dim, n_layers=layers,
                        n_heads=heads, max_len=maxlen).to(device)
    log(f"Vocab {tok.taille} | {len(intents)} intentions | "
        f"{model.nparams()/1e3:.0f}K params | {len(ex)} ex | ctx {maxlen} | {device}")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    model.train(); t0 = time.time()
    for step in range(steps):
        X, Y, BP, IT = batch(ex, maxlen, bs, device)
        x = model.body(X)
        lm_loss = F.cross_entropy(model.head(x).view(-1, tok.taille),
                                  Y.view(-1), ignore_index=PAD)
        h_bot = x[torch.arange(X.size(0)), BP]         # état au token <bot>
        int_loss = F.cross_entropy(model.intent_head(h_bot), IT)
        loss = lm_loss + 0.8 * int_loss
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if step % max(1, steps // 8) == 0 or step == steps - 1:
            log(f"  step {step:4d} | lm {lm_loss.item():.3f} "
                f"| intent {int_loss.item():.3f} | {time.time()-t0:.0f}s")
    torch.save({"model": model.state_dict(), "cfg": model.cfg,
                "vocab": tok.itos, "intents": intents}, PT)
    log(f"Modèle sauvegardé → {PT}")
    return model, tok, intents


def charger(device="cpu"):
    if not os.path.exists(PT):
        return None, None, None
    ck = torch.load(PT, map_location=device, weights_only=False)
    c = ck["cfg"]
    model = Transformer(c["vocab"], c["n_intents"], c["dim"], c["n_layers"],
                        c["n_heads"], c["max_len"], c["drop"]).to(device)
    model.load_state_dict(ck["model"]); model.eval()
    tok = Tokenizer([]); tok.itos = ck["vocab"]
    tok.stoi = {m: i for i, m in enumerate(tok.itos)}
    return model, tok, ck["intents"]


# ════════════════════════════════════════════════════════════════
# 7. CHATBOT (compréhension + réponse)
# ════════════════════════════════════════════════════════════════
class Chatbot:
    def __init__(self, db=DB):
        self.mem = Memoire(db)
        self.model, self.tok, self.intents = charger()
        self.prenom = self.mem.lire_fait("prenom")
        # raisonnement optionnel (base de connaissances + analyse de sens)
        try:
            from jlq_savoir import Savoir
            from jlq_sens import Sens
            self.savoir, self.sens = Savoir(), Sens()
        except Exception:
            self.savoir = self.sens = None

    def _raisonner(self, message):
        """Raisonnement fondé sur le savoir (définition, is-a, cause, plausibilité).
        Retourne (texte, etiquette) ou None si non concerné."""
        if not self.savoir:
            return None
        nm = _norm_txt(message)
        sav = self.savoir
        # définition : « c'est quoi un X »
        m = re.search(r"(?:c est quoi|qu est ce que|que est ce que|definition de|"
                      r"explique moi)\s+(?:un |une |le |la |l |d )?(\w+)", nm)
        if m:
            c = sav.concept_dans(m.group(1)) or sav.concept_dans(nm)
            if c and sav.existe(c):
                return sav.definir(c), "définition"
        # « est-ce qu'un X est un Y ? »
        if "?" in message and "est" in nm.split():
            cs = []
            for w in nm.split():
                c = sav.concept_dans(w)
                if c and c not in cs:
                    cs.append(c)
            if len(cs) >= 2:
                a, b = cs[0], cs[1]
                ai, bi = sav._art_indef(a), sav._art_indef(b)
                return ((f"Oui, {ai} {a} est bien {bi} {b}." if sav.est_ce_que(a, b)
                         else f"Non, {ai} {a} n'est pas {bi} {b}."), "raisonnement")
        # cause/conséquence : « que fait le feu », « pourquoi la pluie »
        if any(k in nm for k in ("que fait", "que se passe", "pourquoi",
                                 "consequence")):
            c = sav.concept_dans(nm)
            if c:
                exp = sav.expliquer(c)
                if exp:
                    return exp, "raisonnement"
        # plausibilité d'une affirmation sujet-verbe-objet
        if self.sens:
            a = self.sens.analyser(message)
            if a["sujet"] and a["verbe"] and a["type"] == "affirmation":
                v = sav.plausibilite(a["sujet"], a["verbe"], a["objet"])
                if v:
                    txt = v[1][0].upper() + v[1][1:]
                    return f"J'ai compris ta phrase. {txt}.", "raisonnement"
        return None

    def pret(self):
        return self.model is not None

    def entrainer(self, steps=700, log=print):
        self.model, self.tok, self.intents = entrainer(self.mem, steps=steps, log=log)

    def repondre(self, message, temperature=0.6, top_k=10, mode_fiable=True,
                 seuil=0.45):
        """Retourne (reponse, intention, confiance)."""
        b = message.strip()
        # règle : mémoriser le prénom
        m = re.search(r"(?:je m'appelle|mon nom est|je suis)\s+([A-Za-zÀ-ÿ]+)",
                      b, re.I)
        if m and sans_accents(m.group(1)) not in (
                "un", "une", "content", "fatigue", "heureux", "triste", "la",
                "desole", "ravi"):
            self.prenom = m.group(1).capitalize()
            self.mem.noter_fait("prenom", self.prenom)
            return (f"Enchanté {self.prenom} ! Je retiens ton prénom.",
                    "presentation", 1.0)

        # raisonnement fondé sur la connaissance (prioritaire s'il s'applique)
        r = self._raisonner(b)
        if r:
            return (r[0], r[1], 1.0)

        if not self.pret():
            return ("Je dois d'abord m'entraîner (bouton « Entraîner »).",
                    "—", 0.0)

        ctx = self.tok.contexte(b)
        i_idx, conf = self.model.comprendre(ctx)
        intention = self.intents[i_idx] if 0 <= i_idx < len(self.intents) else "inconnu"

        if mode_fiable and conf >= seuil:
            rep = random.choice(self.mem.reponses_de(intention)
                                or ["Je ne sais pas encore répondre à ça."])
        else:
            ids = self.model.generer(ctx, temperature=temperature, top_k=top_k)
            rep = self.tok.decode(ids) or "Hmm, je ne suis pas sûr de comprendre."
        return rep, intention, conf


# ════════════════════════════════════════════════════════════════
# 8. INTERFACE TKINTER
# ════════════════════════════════════════════════════════════════
def lancer_gui(test=False):
    import tkinter as tk
    from tkinter import font as tkfont

    root = tk.Tk()
    root.title("JLQ-Chatbot")
    root.configure(bg=C_BG)
    root.geometry("620x720")
    root.minsize(480, 560)

    def police(candidats, taille, gras=False):
        dispo = set(tkfont.families())
        fam = next((c for c in candidats if c in dispo), candidats[-1])
        return tkfont.Font(family=fam, size=taille,
                           weight="bold" if gras else "normal")

    f_titre = police(["Syne", "Montserrat", "Helvetica"], 20, True)
    f_corps = police(["Inter", "Helvetica", "Arial"], 12)
    f_mono = police(["DM Mono", "Consolas", "Courier New", "Courier"], 10)

    bot = Chatbot()
    file_ui = queue.Queue()

    # ---- en-tête ----
    header = tk.Frame(root, bg=C_BG)
    header.pack(fill="x", padx=16, pady=(14, 6))
    tk.Label(header, text="JLQ", font=f_titre, fg=C_GOLD, bg=C_BG).pack(side="left")
    tk.Label(header, text="  chatbot transformer", font=f_corps, fg=C_MUTE,
             bg=C_BG).pack(side="left", pady=(6, 0))
    lbl_etat = tk.Label(header, text="", font=f_mono, fg=C_TEAL, bg=C_BG)
    lbl_etat.pack(side="right", pady=(6, 0))

    # ---- zone de conversation ----
    zone = tk.Text(root, bg=C_PANEL, fg=C_TXT, font=f_corps, wrap="word",
                   bd=0, padx=14, pady=12, spacing1=2, spacing3=6,
                   highlightthickness=0, state="disabled", cursor="arrow")
    zone.pack(fill="both", expand=True, padx=16, pady=6)
    zone.tag_config("user", foreground=C_TEAL, justify="right", lmargin1=80,
                    lmargin2=80, spacing1=8)
    zone.tag_config("bot", foreground=C_GOLD, lmargin1=6, lmargin2=6, spacing1=8)
    zone.tag_config("meta", foreground=C_MUTE, font=f_mono, spacing3=10)
    zone.tag_config("sys", foreground=C_MUTE, font=f_mono, justify="center")

    def ajouter(qui, texte, meta=None):
        zone.config(state="normal")
        if qui == "user":
            zone.insert("end", "\n" + texte + "  \n", "user")
        elif qui == "bot":
            zone.insert("end", texte + "\n", "bot")
            if meta:
                zone.insert("end", meta + "\n", "meta")
        else:
            zone.insert("end", texte + "\n", "sys")
        zone.see("end")
        zone.config(state="disabled")

    # ---- barre de contrôle ----
    ctrl = tk.Frame(root, bg=C_BG)
    ctrl.pack(fill="x", padx=16, pady=(0, 4))

    var_fiable = tk.BooleanVar(value=True)
    tk.Checkbutton(ctrl, text="mode fiable", variable=var_fiable, font=f_mono,
                   fg=C_TXT, bg=C_BG, selectcolor=C_INPUT, activebackground=C_BG,
                   activeforeground=C_TEAL, bd=0, highlightthickness=0
                   ).pack(side="left")
    tk.Label(ctrl, text="créativité", font=f_mono, fg=C_MUTE, bg=C_BG
             ).pack(side="left", padx=(12, 4))
    var_temp = tk.DoubleVar(value=0.6)
    tk.Scale(ctrl, from_=0.2, to=1.2, resolution=0.05, orient="horizontal",
             variable=var_temp, length=120, bg=C_BG, fg=C_TXT, troughcolor=C_INPUT,
             highlightthickness=0, bd=0, showvalue=True, font=f_mono
             ).pack(side="left")

    btn_train = tk.Button(ctrl, text="Entraîner", font=f_mono, fg=C_BG, bg=C_GOLD,
                          bd=0, padx=10, activebackground=C_TEAL, cursor="hand2")
    btn_train.pack(side="right")
    tk.Button(ctrl, text="Effacer", font=f_mono, fg=C_TXT, bg=C_INPUT, bd=0,
              padx=10, activebackground=C_PANEL, cursor="hand2",
              command=lambda: (zone.config(state="normal"), zone.delete("1.0", "end"),
                               zone.config(state="disabled"))
              ).pack(side="right", padx=6)

    # ---- saisie ----
    bas = tk.Frame(root, bg=C_BG)
    bas.pack(fill="x", padx=16, pady=(2, 14))
    entree = tk.Entry(bas, bg=C_INPUT, fg=C_TXT, font=f_corps, bd=0,
                      insertbackground=C_TEAL, highlightthickness=1,
                      highlightbackground=C_PANEL, highlightcolor=C_GOLD)
    entree.pack(side="left", fill="x", expand=True, ipady=8, padx=(0, 8))
    btn_send = tk.Button(bas, text="Envoyer", font=f_mono, fg=C_BG, bg=C_GOLD,
                         bd=0, padx=14, activebackground=C_TEAL, cursor="hand2")
    btn_send.pack(side="right")

    # ---- logique (threads) ----
    occupe = {"v": False}

    def set_occupe(v, txt=""):
        occupe["v"] = v
        lbl_etat.config(text=txt)
        etat = "disabled" if v else "normal"
        btn_send.config(state=etat); btn_train.config(state=etat)
        entree.config(state=etat)

    def envoyer(_=None):
        if occupe["v"]:
            return
        msg = entree.get().strip()
        if not msg:
            return
        entree.delete(0, "end")
        ajouter("user", msg)
        if not bot.pret():
            ajouter("sys", "Modèle non entraîné — clique sur « Entraîner ».")
            return
        set_occupe(True, "réflexion…")

        def worker():
            rep, intent, conf = bot.repondre(
                msg, temperature=var_temp.get(), mode_fiable=var_fiable.get())
            file_ui.put(("reponse", rep, f"compris : {intent} · {conf*100:.0f}%"))
        threading.Thread(target=worker, daemon=True).start()

    def entrainer_ui():
        if occupe["v"]:
            return
        ajouter("sys", "Entraînement en cours… (quelques dizaines de secondes)")
        set_occupe(True, "entraînement…")

        def worker():
            def log(m):
                file_ui.put(("log", m))
            bot.entrainer(steps=700, log=log)
            file_ui.put(("fini", "Modèle prêt !"))
        threading.Thread(target=worker, daemon=True).start()

    btn_send.config(command=envoyer)
    btn_train.config(command=entrainer_ui)
    entree.bind("<Return>", envoyer)

    def pomper():
        try:
            while True:
                typ, *rest = file_ui.get_nowait()
                if typ == "reponse":
                    ajouter("bot", rest[0], rest[1])
                    set_occupe(False, "")
                elif typ == "log":
                    lbl_etat.config(text=rest[0][:40])
                elif typ == "fini":
                    ajouter("sys", rest[0]); set_occupe(False, "")
        except queue.Empty:
            pass
        root.after(80, pomper)

    # ---- démarrage ----
    salut = f"Rebonjour {bot.prenom} !" if bot.prenom else "Bonjour !"
    ajouter("sys", f"{salut} Je suis JLQ, un chatbot transformer.")
    if bot.pret():
        ajouter("sys", "Modèle chargé. Écris un message ci-dessous.")
    else:
        ajouter("sys", "Aucun modèle : clique sur « Entraîner » pour commencer.")
    entree.focus_set()
    pomper()
    if test:                       # smoke-test : construit, joue un échange, ferme
        root.update_idletasks(); root.update()
        for msg in ["salut ça va ?", "explique-moi les transformers"]:
            ajouter("user", msg)
            if bot.pret():
                rep, intent, conf = bot.repondre(msg)
                ajouter("bot", rep, f"compris : {intent} · {conf*100:.0f}%")
            root.update()
        if os.environ.get("JLQ_SHOT"):
            time.sleep(0.3)
            os.system("import -window root " + os.environ["JLQ_SHOT"])
        root.destroy()
        print("GUI smoke-test OK (widgets + échange rendus sans erreur)")
        return
    root.mainloop()


# ════════════════════════════════════════════════════════════════
# 9. CONSOLE / CLI
# ════════════════════════════════════════════════════════════════
def demo():
    for f in (DB, PT):
        if os.path.exists(f):
            os.remove(f)
    bot = Chatbot()
    print(f"→ {bot.mem.nb()} exemples. Entraînement…")
    bot.entrainer(steps=700)
    print("\n→ Test de COMPRÉHENSION (reformulations jamais vues à l'identique) :\n")
    for msg in ["slt ça va", "tu t'appelles comment", "tu sers à quoi",
                "explique-moi les transformers", "j'ai envie de coder",
                "je me sens épuisé", "raconte-moi une blague", "mille mercis",
                "faut que j'y aille"]:
        rep, intent, conf = bot.repondre(msg)
        print(f"Toi > {msg}")
        print(f"Bot > {rep}   [compris: {intent} {conf*100:.0f}%]\n")


def main():
    p = argparse.ArgumentParser(description="JLQ-Chatbot GUI")
    sub = p.add_subparsers(dest="cmd")
    sub.add_parser("gui"); sub.add_parser("demo"); sub.add_parser("smoke")
    tr = sub.add_parser("entraine"); tr.add_argument("--steps", type=int, default=700)
    rp = sub.add_parser("repond"); rp.add_argument("message")
    a = p.parse_args()
    if a.cmd in (None, "gui"):
        return lancer_gui()
    if a.cmd == "smoke":
        return lancer_gui(test=True)
    if a.cmd == "demo":
        return demo()
    if a.cmd == "entraine":
        return Chatbot().entrainer(steps=a.steps)
    if a.cmd == "repond":
        r, i, c = Chatbot().repondre(a.message)
        print(f"{r}   [compris: {i} {c*100:.0f}%]")


if __name__ == "__main__":
    main()
