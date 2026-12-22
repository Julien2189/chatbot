#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Culture générale simple pour JLQ Chatbot Studio.

Ce module ajoute une compréhension thématique sans dépendance externe :
pays, monde, Terre, univers et religions. Il ne remplace pas une vraie base de
connaissances ni une recherche web, mais il donne au bot des réponses propres,
prudentes et faciles à enrichir depuis ``data/general_culture.json``.
"""
from __future__ import annotations

from difflib import SequenceMatcher
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
DEFAULT_KNOWLEDGE_FILE = DATA_DIR / "general_culture.json"


def strip_accents(text: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", (text or "").lower())
        if unicodedata.category(c) != "Mn"
    )


def normalize(text: str) -> str:
    t = strip_accents(text)
    t = t.replace("'", " ").replace("’", " ").replace("-", " ")
    t = re.sub(r"[^a-z0-9\s?!.]", " ", t)
    fixes = {
        "cest": "c est", "ses": "c est", "keske": "qu est ce que",
        "ske": "ce que", "cquoi": "c est quoi", "c koi": "c est quoi",
        "pk": "pourquoi", "pq": "pourquoi", "connai": "connais",
        "conai": "connais", "conait": "connais", "terre?": "terre",
        "religeon": "religion", "religon": "religion", "relegion": "religion",
        "pay": "pays", "pai": "pays", "monnde": "monde", "univer": "univers",
        "lunivers": "l univers", "laterre": "la terre",
        "etatsunis": "etats unis", "usa": "etats unis", "amerique": "etats unis",
    }
    words: list[str] = []
    for w in re.sub(r"\s+", " ", t).strip().split():
        words.extend(fixes.get(w, w).split())
    return re.sub(r"\s+", " ", " ".join(words)).strip()


class GeneralCultureEngine:
    """Répond à des questions simples de culture générale.

    Le moteur combine :
      1. règles directes pour les questions fréquentes ;
      2. base JSON par sujet ;
      3. score flou simple pour les formulations proches.
    """

    def __init__(self, knowledge_file: str | Path = DEFAULT_KNOWLEDGE_FILE) -> None:
        self.knowledge_file = Path(knowledge_file)
        self.data = self._load_data()

    def _load_data(self) -> dict[str, Any]:
        if self.knowledge_file.exists():
            try:
                data = json.loads(self.knowledge_file.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
        return {}

    def answer(self, message: str) -> str | None:
        norm = normalize(message)
        if not norm:
            return None

        # Questions très fréquentes qui demandent une réponse nette.
        direct = self._answer_direct(norm)
        if direct:
            return direct

        # Base JSON : pays, Terre, monde, univers, religions.
        match = self._match_topic(norm)
        if match:
            topic, score = match
            item = self.data.get(topic, {})
            answer = item.get("answer")
            if answer:
                return str(answer)

        return None

    def _answer_direct(self, norm: str) -> str | None:
        # Pays / monde
        if re.search(r"\bcombien (de )?pays\b", norm) or re.search(r"\bnombre de pays\b", norm):
            return (
                "On parle souvent d'environ 195 pays dans le monde : 193 États membres de l'ONU, "
                "plus quelques États observateurs ou reconnus selon les définitions. Le nombre exact peut varier selon la source."
            )

        if re.search(r"\bplus grand pays\b", norm):
            return "Le plus grand pays du monde par superficie est la Russie."

        if re.search(r"\bplus petit pays\b", norm):
            return "Le plus petit État du monde par superficie est le Vatican."

        capitals = {
            "france": "Paris", "espagne": "Madrid", "italie": "Rome",
            "allemagne": "Berlin", "portugal": "Lisbonne", "maroc": "Rabat",
            "algerie": "Alger", "tunisie": "Tunis", "belgique": "Bruxelles",
            "suisse": "Berne", "royaume uni": "Londres", "angleterre": "Londres",
            "etats unis": "Washington", "canada": "Ottawa", "chine": "Pékin",
            "japon": "Tokyo", "bresil": "Brasilia", "russie": "Moscou",
        }
        for country, capital in capitals.items():
            if re.search(rf"\bcapitale (?:de la |du |des |de l |de )?{re.escape(country)}\b", norm) or \
               re.search(rf"\bquelle est la capitale (?:de la |du |des |de l |de )?{re.escape(country)}\b", norm):
                return f"La capitale de {country.title()} est {capital}."

        # Mars : ne pas confondre la planète avec le mot générique « monde ».
        if re.search(r"\bmars\b", norm):
            if re.search(r"\bmois\b", norm):
                return "Mars est le troisième mois de l'année, après février et avant avril."
            if re.search(r"\b(planete|univers|espace|systeme solaire|rouge|astre|soleil)\b", norm) or \
               re.search(r"\bmars (?:est|es|une|un)+ .*planete\b|\bmars .* planete\b", norm):
                return (
                    "Mars est la quatrième planète du Système solaire en partant du Soleil. "
                    "On l'appelle la planète rouge à cause des oxydes de fer présents à sa surface."
                )

        # Terre / univers
        if re.search(r"\bage de la terre\b|\bquel age a la terre\b", norm):
            return "La Terre a environ 4,5 milliards d'années."

        if re.search(r"\bla terre est plate\b|\bterre plate\b", norm):
            return "Non : la Terre est approximativement sphérique, légèrement aplatie aux pôles."

        if re.search(r"\bage de l univers\b|\bquel age a l univers\b", norm):
            return "L'Univers observable a environ 13,8 milliards d'années."

        if re.search(r"\bsoleil est une etoile\b|\ble soleil c est quoi\b", norm):
            return "Le Soleil est une étoile : une énorme boule de gaz chaud qui produit de la lumière et de la chaleur."

        # Religion : neutralité obligatoire.
        if re.search(r"\bquelle est la vraie religion\b|\bmeilleure religion\b", norm):
            return (
                "Je peux expliquer les religions de façon neutre, mais je ne peux pas déclarer qu'une religion est "
                "la seule vraie. C'est une question de foi, de culture et de convictions personnelles."
            )

        if re.search(r"\bdieu existe\b|\best ce que dieu existe\b", norm):
            return (
                "C'est une grande question philosophique et religieuse. Les croyants répondent souvent oui, "
                "les athées non, et les agnostiques disent qu'on ne peut pas savoir avec certitude."
            )

        return None

    def _match_topic(self, norm: str) -> tuple[str, float] | None:
        best: tuple[str, float] | None = None
        for key, item in self.data.items():
            if not isinstance(item, dict):
                continue
            patterns = item.get("patterns", [])
            aliases = [normalize(str(a)) for a in item.get("aliases", [])]
            alias_present = any(re.search(rf"\b{re.escape(a)}\b", norm) for a in aliases if a)
            for pattern in list(patterns) + list(aliases):
                p = normalize(str(pattern))
                if not p:
                    continue
                score = self._score(norm, p)
                threshold = float(item.get("threshold", 0.70))
                # Évite les faux positifs du type « c'est quoi un dragon » qui
                # ressemble à « c'est quoi un pays » mais ne parle pas de pays.
                if not alias_present and score < 0.95:
                    continue
                if score >= threshold and (best is None or score > best[1]):
                    best = (key, score)
        return best

    def _score(self, message: str, pattern: str) -> float:
        if message == pattern:
            return 1.0
        if pattern in message or message in pattern:
            return 0.92
        ratio = SequenceMatcher(None, message, pattern).ratio()
        mw = {w for w in message.split() if len(w) > 2}
        pw = {w for w in pattern.split() if len(w) > 2}
        overlap = len(mw & pw) / len(pw) if pw else 0.0
        return max(ratio * 0.68 + overlap * 0.32, overlap)

    def explain(self, message: str) -> str:
        norm = normalize(message)
        match = self._match_topic(norm)
        if not match:
            return "Aucun sujet de culture générale reconnu."
        topic, score = match
        return f"Sujet reconnu : {topic} ({score:.2f})."
