#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Compréhension contextuelle simple pour JLQ Chatbot Studio.

Ce module ajoute une mémoire sémantique légère : le bot ne fait pas que
reformuler une phrase, il peut retenir des faits simples pendant la session
(et, si un fichier JSON est fourni, entre deux lancements) puis répondre à des
questions sur ces faits.

Exemples :
- "Alice aime Bob" puis "qui aime Bob ?"
- "le chat est dans le jardin" puis "où est le chat ?"
- "le robot transporte le colis avec une pince" puis "comment transporte le robot ?"
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any

try:
    from .sense import Sens, tokeniser
except ImportError:  # lancement direct pendant le dev
    from sense import Sens, tokeniser

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)
DEFAULT_MEMORY = DATA_DIR / "comprehension_memory.json"

DETERMINERS = {
    "le", "la", "les", "un", "une", "des", "du", "de", "d", "l", "ce",
    "cet", "cette", "ces", "mon", "ma", "mes", "ton", "ta", "tes", "son",
    "sa", "ses", "notre", "nos", "votre", "vos", "leur", "leurs",
}

QUESTION_WORDS = {"qui", "que", "quoi", "ou", "où", "quand", "comment", "pourquoi"}


def strip_accents(text: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", text.lower())
        if unicodedata.category(c) != "Mn"
    )


def clean_text(text: str) -> str:
    t = strip_accents(text)
    t = re.sub(r"[^a-z0-9\s']", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def normalize_entity(entity: str | None) -> str | None:
    if not entity:
        return None
    toks = [t for t in clean_text(entity).split() if t not in DETERMINERS]
    if not toks:
        return clean_text(entity)
    # On enlève un pluriel simple pour aider : "les chats" -> "chat".
    out = []
    for t in toks:
        if len(t) > 4 and t.endswith("s"):
            t = t[:-1]
        out.append(t)
    return " ".join(out)


def contains_entity(big: str | None, small: str | None) -> bool:
    if not big or not small:
        return False
    b = normalize_entity(big) or ""
    s = normalize_entity(small) or ""
    return b == s or s in b or b in s


class ComprehensionEngine:
    def __init__(self, memory_file: str | Path | None = DEFAULT_MEMORY) -> None:
        self.sens = Sens()
        self.memory_file = Path(memory_file) if memory_file else None
        self.facts: list[dict[str, Any]] = []
        self.last_analysis: dict[str, Any] | None = None
        self._load()

    # ---------- persistance ----------
    def _load(self) -> None:
        if not self.memory_file or not self.memory_file.exists():
            return
        try:
            data = json.loads(self.memory_file.read_text(encoding="utf-8"))
            if isinstance(data, list):
                self.facts = data[-500:]
        except Exception:
            self.facts = []

    def _save(self) -> None:
        if not self.memory_file:
            return
        self.memory_file.parent.mkdir(exist_ok=True)
        self.memory_file.write_text(
            json.dumps(self.facts[-500:], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    # ---------- apprentissage ----------
    def learn_from_analysis(self, analysis: dict[str, Any]) -> bool:
        self.last_analysis = analysis
        if analysis.get("type") != "affirmation":
            return False
        if not analysis.get("sujet") or not analysis.get("verbe"):
            return False
        if not (analysis.get("objet") or analysis.get("attribut") or analysis.get("complements")):
            return False

        fact = self._fact_from_analysis(analysis)
        signature = (
            fact["subject_norm"], fact["verb"], fact.get("object_norm"),
            fact.get("attribute_norm"), fact.get("negation"),
            tuple((c.get("role"), normalize_entity(c.get("texte"))) for c in fact.get("complements", [])),
        )
        for old in self.facts:
            old_sig = (
                old.get("subject_norm"), old.get("verb"), old.get("object_norm"),
                old.get("attribute_norm"), old.get("negation"),
                tuple((c.get("role"), normalize_entity(c.get("texte"))) for c in old.get("complements", [])),
            )
            if signature == old_sig:
                return False
        self.facts.append(fact)
        self.facts = self.facts[-500:]
        self._save()
        return True

    def _fact_from_analysis(self, a: dict[str, Any]) -> dict[str, Any]:
        return {
            "raw": a.get("phrase", ""),
            "subject": a.get("sujet"),
            "subject_norm": normalize_entity(a.get("sujet")),
            "verb": a.get("verbe"),
            "object": a.get("objet"),
            "object_norm": normalize_entity(a.get("objet")),
            "attribute": a.get("attribut"),
            "attribute_norm": normalize_entity(a.get("attribut")),
            "negation": bool(a.get("negation")),
            "time": a.get("temps"),
            "complements": a.get("complements", []),
        }

    # ---------- questions ----------
    def answer(self, message: str) -> str | None:
        norm = clean_text(message)
        if self._is_meta_question(norm):
            return self.describe_last()

        # Questions explicites sur la mémoire.
        direct = self._answer_direct_patterns(norm)
        if direct:
            return direct

        analysis = self.sens.analyser(message)
        self.last_analysis = analysis
        if analysis.get("type") != "question":
            return None

        toks = set(tokeniser(message))
        if "qui" in toks:
            return self._answer_who(analysis)
        if "que" in toks or "quoi" in toks:
            return self._answer_what(analysis)
        if "ou" in toks or "où" in toks:
            return self._answer_where(analysis)
        if "quand" in toks:
            return self._answer_complement(analysis, "temps", "Je n'ai pas de moment connu pour ça.")
        if "comment" in toks:
            return self._answer_complement(analysis, "moyen", "Je n'ai pas de manière connue pour ça.") \
                or self._answer_complement(analysis, "manière", "Je n'ai pas de manière connue pour ça.")

        yesno = self._answer_yes_no(analysis)
        if yesno:
            return yesno
        return None

    def _is_meta_question(self, norm: str) -> bool:
        return any(needle in norm for needle in (
            "qu as tu compris", "tu as compris quoi", "resume ce que tu as compris",
            "analyse ce que tu as compris", "explique ce que tu comprends",
        ))

    def describe_last(self) -> str:
        if not self.last_analysis:
            return "Je n'ai pas encore assez de contexte à résumer. Donne-moi une phrase d'abord."
        a = self.last_analysis
        parts = []
        if a.get("sujet"):
            parts.append(f"sujet = {a['sujet']}")
        if a.get("verbe"):
            parts.append(f"action/verbe = {a['verbe']}")
        if a.get("objet"):
            parts.append(f"objet = {a['objet']}")
        if a.get("attribut"):
            parts.append(f"attribut = {a['attribut']}")
        for c in a.get("complements", []):
            parts.append(f"{c['role']} = {c['texte']}")
        if not parts:
            return "J'ai compris le type de phrase, mais pas encore assez d'éléments sujet/verbe/objet."
        return "J'ai compris : " + "; ".join(parts) + "."

    def _answer_direct_patterns(self, norm: str) -> str | None:
        yes_no = self._answer_direct_yes_no(norm)
        if yes_no:
            return yes_no

        # "où est le chat ?", "où se trouve le chat ?"
        m = re.search(r"\bou\s+(?:est|se trouve|sont)\s+(.+)$", norm)
        if m:
            subject = self._clean_question_tail(m.group(1))
            fact = self._find_fact(subject=subject, verb="etre") or self._find_fact(subject=subject)
            if fact:
                loc = self._first_complement(fact, "lieu")
                if loc:
                    return f"D'après ce que tu m'as dit, {fact['subject']} est {loc}."
                if fact.get("attribute"):
                    return f"D'après ce que tu m'as dit, {fact['subject']} est {fact['attribute']}."
            return f"Je ne sais pas encore où est {subject}."

        # "qui aime Bob ?", "qui mange la souris ?"
        m = re.search(r"\bqui\s+([a-z]+)\s+(.+)$", norm)
        if m:
            verb = self._verb_hint(m.group(1))
            obj = self._clean_question_tail(m.group(2))
            matches = self._find_all(verb=verb, obj=obj)
            if matches:
                subjects = ", ".join(sorted({f["subject"] for f in matches if f.get("subject")}))
                return f"D'après ma mémoire de compréhension : {subjects}."
            return None

        # "que mange le chat ?", "quoi mange le chat ?"
        m = re.search(r"\b(?:que|quoi)\s+([a-z]+)\s+(.+)$", norm)
        if m:
            verb = self._verb_hint(m.group(1))
            subject = self._clean_question_tail(m.group(2))
            fact = self._find_fact(subject=subject, verb=verb)
            if fact and fact.get("object"):
                return f"D'après ce que tu m'as dit, {fact['subject']} {self._verb_display(fact)} {fact['object']}."
            return None

        return None


    def _answer_direct_yes_no(self, norm: str) -> str | None:
        """Questions oui/non simples sur des faits mémorisés.
        Exemples : "Bob est mon ami ?", "est-ce que Bob est mon ami ?".
        """
        patterns = [
            r"\best ce que\s+(.+?)\s+est\s+(.+)$",
            r"\b(.+?)\s+est\s+il\s+(.+)$",
            r"\b(.+?)\s+est\s+elle\s+(.+)$",
            r"\b(.+?)\s+est\s+(.+)$",
        ]
        for pat in patterns:
            m = re.search(pat, norm)
            if not m:
                continue
            subject = self._clean_question_tail(m.group(1))
            attr = self._clean_question_tail(m.group(2))
            if not subject or not attr:
                continue
            # On évite de répondre aux questions vagues sur le bot ici : le module dialogue s'en charge.
            if subject in {"tu", "toi", "je", "moi", "ce", "c"}:
                return None
            fact = self._find_fact(subject=subject, verb="etre", attr=attr)
            if fact:
                return "Non, d'après ce que tu m'as dit." if fact.get("negation") else "Oui, d'après ce que tu m'as dit."
        return None

    def _answer_who(self, analysis: dict[str, Any]) -> str | None:
        matches = self._find_all(verb=analysis.get("verbe"), obj=analysis.get("objet"))
        if matches:
            subjects = ", ".join(sorted({f["subject"] for f in matches if f.get("subject")}))
            return f"D'après ce que j'ai retenu : {subjects}."
        return None

    def _answer_what(self, analysis: dict[str, Any]) -> str | None:
        subject = self._question_subject(analysis)
        fact = self._find_fact(subject=subject, verb=analysis.get("verbe"))
        if fact:
            target = fact.get("object") or fact.get("attribute")
            if target:
                return f"D'après ce que tu m'as dit : {fact['subject']} {self._verb_display(fact)} {target}."
        return None

    def _answer_where(self, analysis: dict[str, Any]) -> str | None:
        subject = self._question_subject(analysis)
        fact = self._find_fact(subject=subject, verb=analysis.get("verbe")) or self._find_fact(subject=subject)
        if fact:
            loc = self._first_complement(fact, "lieu")
            if loc:
                return f"D'après ce que tu m'as dit : {fact['subject']} est {loc}."
        return None

    def _answer_complement(self, analysis: dict[str, Any], role: str, fallback: str) -> str | None:
        subject = self._question_subject(analysis)
        fact = self._find_fact(subject=subject, verb=analysis.get("verbe")) or self._find_fact(subject=subject)
        if not fact:
            return None
        comp = self._first_complement(fact, role)
        if comp:
            return f"D'après ce que tu m'as dit : {comp}."
        return fallback

    def _answer_yes_no(self, analysis: dict[str, Any]) -> str | None:
        fact = self._find_fact(
            subject=analysis.get("sujet"),
            verb=analysis.get("verbe"),
            obj=analysis.get("objet"),
            attr=analysis.get("attribut"),
        )
        if not fact:
            return None
        if fact.get("negation"):
            return "Non, d'après ce que tu m'as dit."
        return "Oui, d'après ce que tu m'as dit."

    # ---------- recherche mémoire ----------
    def _find_fact(
        self,
        subject: str | None = None,
        verb: str | None = None,
        obj: str | None = None,
        attr: str | None = None,
    ) -> dict[str, Any] | None:
        matches = self._find_all(subject=subject, verb=verb, obj=obj, attr=attr)
        return matches[-1] if matches else None

    def _find_all(
        self,
        subject: str | None = None,
        verb: str | None = None,
        obj: str | None = None,
        attr: str | None = None,
    ) -> list[dict[str, Any]]:
        results = []
        for fact in self.facts:
            if subject and not contains_entity(fact.get("subject_norm"), subject):
                continue
            if verb and fact.get("verb") != verb and self._verb_hint(verb) != fact.get("verb"):
                continue
            if obj and not contains_entity(fact.get("object_norm"), obj):
                continue
            if attr and not contains_entity(fact.get("attribute_norm"), attr):
                continue
            results.append(fact)
        return results

    def _first_complement(self, fact: dict[str, Any], role: str) -> str | None:
        for comp in fact.get("complements", []):
            if comp.get("role") == role:
                return comp.get("texte")
        return None

    # ---------- helpers ----------

    def _question_subject(self, analysis: dict[str, Any]) -> str | None:
        """Trouve le sujet réel dans une question.
        Dans « comment transporte le robot ? », l'analyse brute peut mettre
        « comment » en sujet et « le robot » en objet. On corrige ce cas.
        """
        sujet = analysis.get("sujet")
        if sujet and normalize_entity(sujet) not in QUESTION_WORDS:
            return sujet
        if analysis.get("objet"):
            return analysis.get("objet")
        return self._extract_subject_after_verb(clean_text(analysis.get("phrase", "")))

    def _clean_question_tail(self, text: str) -> str:
        toks = [t for t in clean_text(text).split() if t not in QUESTION_WORDS]
        # enlève les petits mots fréquents en fin de question
        toks = [t for t in toks if t not in {"est", "sont", "fait", "font", "donc"}]
        return " ".join(toks).strip()

    def _extract_subject_after_verb(self, norm: str) -> str | None:
        toks = norm.split()
        if len(toks) >= 3:
            return " ".join(t for t in toks[2:] if t not in QUESTION_WORDS)
        return None

    def _verb_hint(self, verb_or_form: str | None) -> str | None:
        if not verb_or_form:
            return None
        # Analyse rapide via Sens pour convertir "mange" -> "manger".
        parsed = self.sens.analyser(f"il {verb_or_form} quelquechose")
        return parsed.get("verbe") or verb_or_form

    def _verb_display(self, fact: dict[str, Any]) -> str:
        # Affichage simple et lisible : conjugaison au présent 3e personne.
        verb = fact.get("verb") or "faire"
        irregular = {"etre": "est", "avoir": "a", "faire": "fait", "aller": "va"}
        if verb in irregular:
            shown = irregular[verb]
        elif verb.endswith("ger"):
            shown = verb[:-1]   # manger -> mange
        elif verb.endswith("er"):
            shown = verb[:-2] + "e"
        elif verb.endswith("ir"):
            shown = verb[:-2] + "it"
        else:
            shown = verb
        if fact.get("negation"):
            return f"ne {shown} pas"
        return shown


if __name__ == "__main__":
    c = ComprehensionEngine(memory_file=None)
    for phrase in [
        "Alice aime Bob",
        "qui aime Bob ?",
        "le chat est dans le jardin",
        "où est le chat ?",
    ]:
        rep = c.answer(phrase)
        if rep:
            print(rep)
        else:
            a = c.sens.analyser(phrase)
            c.learn_from_analysis(a)
            print(c.describe_last())
