#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Reconnaissance floue d'intentions pour JLQ Chatbot Studio.

But : comprendre des phrases proches ou mal orthographiées sans ajouter
un énorme paquet de ``if`` dans le code.

Le moteur lit ``data/intents.json`` : tu peux ajouter des phrases d'exemple
sans toucher Python. Il calcule un score simple avec :
  • ressemblance globale de phrase (difflib)
  • recouvrement des mots importants
  • correction légère de mots courants

Ce n'est pas un vrai LLM, mais c'est très utile pour un chatbot local à règles.
"""
from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
INTENTS_FILE = DATA_DIR / "intents.json"

STOPWORDS = {
    "a", "au", "aux", "ce", "c", "ca", "de", "des", "du", "elle", "en",
    "est", "et", "il", "je", "j", "la", "le", "les", "l", "ma", "me",
    "mes", "m", "moi", "mon", "ne", "n", "on", "ou", "pas", "que", "qu",
    "qui", "quoi", "sa", "se", "ses", "son", "ta", "te", "tes", "t", "toi",
    "ton", "tu", "un", "une", "y",
}

COMMON_FIXES = {
    # SMS / oral
    "bjr": "bonjour", "slt": "salut", "cc": "coucou", "cava": "ca va",
    "dsl": "desole", "stp": "s il te plait", "pk": "pourquoi", "pq": "pourquoi",
    "cmt": "comment", "qd": "quand", "jsp": "je sais pas",
    "jsuis": "je suis", "jss": "je suis", "chui": "je suis", "chuis": "je suis",
    "tkt": "ne t inquiete pas",

    # fautes fréquentes dans tes tests
    "koment": "comment", "coment": "comment", "commen": "comment",
    "apel": "appelle", "apell": "appelle", "apelle": "appelle",
    "appeles": "appelles", "mapelle": "m appelle", "mapele": "m appelle",
    "mappelle": "m appelle", "mappel": "m appelle",
    "ses": "c est", "cest": "c est", "tappelle": "t appelle",
    "tapel": "t appelle", "tapelle": "t appelle",
    "tes": "tu es", "t es": "tu es",
    "conai": "connais", "connai": "connais", "connait": "connais",
    "compren": "comprends", "comprend": "comprends", "comprenhension": "comprehension",
    "comprenhesion": "comprehension", "comprehention": "comprehension",
    "ppur": "pour", "fair": "faire", "fesait": "faisait",
    "repond": "reponds", "repondre": "repondre",
}


def strip_accents(text: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", text.lower())
        if unicodedata.category(c) != "Mn"
    )


def normalize(text: str) -> str:
    t = strip_accents(text or "")
    t = t.replace("'", " ").replace("’", " ").replace("-", " ")
    t = re.sub(r"[^a-z0-9\s?!.]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    words: list[str] = []
    for w in t.split():
        words.extend(COMMON_FIXES.get(w, w).split())
    t = " ".join(words)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def content_words(text: str) -> set[str]:
    return {w for w in normalize(text).split() if len(w) > 1 and w not in STOPWORDS}


def phrase_score(message: str, pattern: str) -> float:
    """Score 0..1 entre une phrase utilisateur et un exemple."""
    m = normalize(message)
    p = normalize(pattern)
    if not m or not p:
        return 0.0

    if m == p:
        return 1.0
    if p in m or m in p:
        # très utile pour : "stp tu t apel koment"
        return 0.92

    ratio = SequenceMatcher(None, m, p).ratio()
    mw, pw = content_words(m), content_words(p)
    if mw and pw:
        overlap = len(mw & pw) / len(pw)
        jaccard = len(mw & pw) / len(mw | pw)
    else:
        overlap = 0.0
        jaccard = 0.0

    # Le ratio aide sur les fautes, l'overlap aide sur les mots importants.
    return max(ratio * 0.72 + overlap * 0.28, jaccard)


@dataclass
class IntentMatch:
    name: str
    score: float
    pattern: str
    data: dict[str, Any]


class FuzzyIntentEngine:
    def __init__(self, intents_file: str | Path = INTENTS_FILE) -> None:
        self.intents_file = Path(intents_file)
        self.intents = self._load_intents()

    def _load_intents(self) -> dict[str, Any]:
        try:
            if self.intents_file.exists():
                data = json.loads(self.intents_file.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
        except Exception:
            pass
        return {}

    def match(self, message: str, min_score: float = 0.76) -> IntentMatch | None:
        best: IntentMatch | None = None
        for name, data in self.intents.items():
            patterns = data.get("patterns", []) if isinstance(data, dict) else []
            threshold = float(data.get("threshold", min_score)) if isinstance(data, dict) else min_score
            for pattern in patterns:
                score = phrase_score(message, str(pattern))
                if score >= threshold and (best is None or score > best.score):
                    best = IntentMatch(name=name, score=score, pattern=str(pattern), data=data)
        return best

    def explain(self, message: str) -> str:
        match = self.match(message, min_score=0.0)
        if not match:
            return "Aucune intention proche trouvée."
        return f"Intention proche : {match.name} ({match.score:.2f}) via « {match.pattern} »."
