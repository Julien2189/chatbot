#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Conjugaison française simple pour JLQ Chatbot Studio.

Objectif : répondre à des demandes naturelles comme :
- "conjugue le verbe aimer"
- "conjugaison de être au présent"
- "conjugue finir au futur"

Le module reste volontairement léger : il gère les verbes courants, les verbes
réguliers en -er/-ir/-re et quelques temps utiles pour dialoguer.
"""
from __future__ import annotations

import re
import unicodedata

PERSONNES = ["je", "tu", "il/elle/on", "nous", "vous", "ils/elles"]

DISPLAY_VERBS = {
    "etre": "être", "avoir": "avoir", "aller": "aller", "faire": "faire",
    "pouvoir": "pouvoir", "vouloir": "vouloir", "savoir": "savoir",
    "venir": "venir", "prendre": "prendre", "comprendre": "comprendre",
    "dire": "dire", "voir": "voir", "mettre": "mettre", "devoir": "devoir",
    "aimer": "aimer", "manger": "manger", "parler": "parler", "jouer": "jouer",
    "finir": "finir", "choisir": "choisir", "grandir": "grandir",
    "vendre": "vendre", "attendre": "attendre", "repondre": "répondre",
}

KNOWN_IRREGULAR_PRESENT = {
    "etre": ["suis", "es", "est", "sommes", "êtes", "sont"],
    "avoir": ["ai", "as", "a", "avons", "avez", "ont"],
    "aller": ["vais", "vas", "va", "allons", "allez", "vont"],
    "faire": ["fais", "fais", "fait", "faisons", "faites", "font"],
    "pouvoir": ["peux", "peux", "peut", "pouvons", "pouvez", "peuvent"],
    "vouloir": ["veux", "veux", "veut", "voulons", "voulez", "veulent"],
    "savoir": ["sais", "sais", "sait", "savons", "savez", "savent"],
    "venir": ["viens", "viens", "vient", "venons", "venez", "viennent"],
    "prendre": ["prends", "prends", "prend", "prenons", "prenez", "prennent"],
    "comprendre": ["comprends", "comprends", "comprend", "comprenons", "comprenez", "comprennent"],
    "dire": ["dis", "dis", "dit", "disons", "dites", "disent"],
    "voir": ["vois", "vois", "voit", "voyons", "voyez", "voient"],
    "mettre": ["mets", "mets", "met", "mettons", "mettez", "mettent"],
    "devoir": ["dois", "dois", "doit", "devons", "devez", "doivent"],
    "boire": ["bois", "bois", "boit", "buvons", "buvez", "boivent"],
    "lire": ["lis", "lis", "lit", "lisons", "lisez", "lisent"],
    "ecrire": ["écris", "écris", "écrit", "écrivons", "écrivez", "écrivent"],
}

PAST_PARTICIPLES = {
    "etre": "été", "avoir": "eu", "faire": "fait", "aller": "allé",
    "venir": "venu", "prendre": "pris", "comprendre": "compris", "dire": "dit",
    "voir": "vu", "mettre": "mis", "pouvoir": "pu", "vouloir": "voulu",
    "savoir": "su", "devoir": "dû", "boire": "bu", "lire": "lu", "ecrire": "écrit",
}

INFINITIVE_HINTS = set(DISPLAY_VERBS) | {
    "adorer", "detester", "preferer", "discuter", "dialoguer", "coder",
    "developper", "corriger", "tester", "installer", "calculer", "apprendre",
    "aider", "chercher", "trouver", "demander", "donner", "ecouter",
    "regarder", "travailler", "marcher", "courir", "dormir", "partir",
}


def strip_accents(text: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", text.lower())
        if unicodedata.category(c) != "Mn"
    )


def normalize(text: str) -> str:
    t = strip_accents(text)
    t = t.replace("'", " ").replace("’", " ")
    t = re.sub(r"[^a-z0-9\s-]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


class ConjugationEngine:
    def answer(self, message: str) -> str | None:
        norm = normalize(message)
        if not self._looks_like_conjugation_request(norm):
            return None
        verb = self._extract_verb(norm)
        if not verb:
            return "Donne-moi un verbe à l'infinitif, par exemple : conjugue le verbe aimer."
        tense = self._extract_tense(norm)
        forms = self.conjugate(verb, tense)
        if not forms:
            return f"Je ne sais pas encore conjuguer « {verb} ». Essaie un verbe en -er, -ir, -re ou un verbe courant."
        return self.format_table(verb, tense, forms)

    def _looks_like_conjugation_request(self, norm: str) -> bool:
        # On déclenche seulement sur une vraie demande de conjuguer.
        # Exemple à NE PAS attraper : "tu connais la conjugaison".
        patterns = [
            r"\bconjugue\b",
            r"\bconjuguer\b",
            r"\bcomment conjuguer\b",
            r"\bconjugaison (?:de|du|d un|d une|pour)\b",
            r"\bconjugaison du verbe\b",
            r"\bverbe [a-z0-9_-]+ au (?:present|futur|passe|imparfait)\b",
        ]
        if norm.startswith("je ") or re.search(r"\b(tu connais|connais tu|est ce que tu connais)\b", norm):
            return False
        return any(re.search(p, norm) for p in patterns)

    def _extract_tense(self, norm: str) -> str:
        if "passe compose" in norm or "passé composé" in norm or "au passe" in norm:
            return "passé composé"
        if "imparfait" in norm:
            return "imparfait"
        if "futur" in norm:
            return "futur simple"
        return "présent"

    def _extract_verb(self, norm: str) -> str | None:
        replacements = {"être": "etre", "répondre": "repondre", "écrire": "ecrire", "développer": "developper"}
        for src, dst in replacements.items():
            norm = norm.replace(src, dst)
        toks = [t for t in norm.split() if t not in {
            "le", "la", "les", "un", "une", "des", "du", "de", "d", "verbe",
            "conjugue", "conjuguer", "conjugaison", "comment", "au", "a", "l",
            "present", "futur", "simple", "imparfait", "passe", "compose", "stp",
            "s", "il", "te", "plait", "moi", "peux", "tu"
        }]
        # On cherche d'abord un infinitif clair ou un verbe connu.
        for tok in toks:
            if tok in INFINITIVE_HINTS or tok in DISPLAY_VERBS:
                return tok
            if len(tok) > 3 and tok.endswith(("er", "ir", "re", "oir")):
                return tok
        return toks[-1] if toks else None

    def conjugate(self, verb: str, tense: str = "présent") -> list[str] | None:
        verb = normalize(verb)
        if tense == "présent":
            return self._present(verb)
        if tense == "futur simple":
            return self._future(verb)
        if tense == "imparfait":
            return self._imperfect(verb)
        if tense == "passé composé":
            return self._passe_compose(verb)
        return self._present(verb)

    def _present(self, verb: str) -> list[str] | None:
        if verb in KNOWN_IRREGULAR_PRESENT:
            return KNOWN_IRREGULAR_PRESENT[verb]
        if verb.endswith("ger"):
            radical = verb[:-2]
            return [radical + "e", radical + "es", radical + "e", radical + "eons", radical + "ez", radical + "ent"]
        if verb.endswith("cer"):
            radical = verb[:-2]
            return [radical + "e", radical + "es", radical + "e", radical[:-1] + "çons", radical + "ez", radical + "ent"]
        if verb.endswith("er"):
            radical = verb[:-2]
            return [radical + "e", radical + "es", radical + "e", radical + "ons", radical + "ez", radical + "ent"]
        if verb.endswith("ir"):
            radical = verb[:-2]
            return [radical + "is", radical + "is", radical + "it", radical + "issons", radical + "issez", radical + "issent"]
        if verb.endswith("re"):
            radical = verb[:-2]
            return [radical + "s", radical + "s", radical, radical + "ons", radical + "ez", radical + "ent"]
        return None

    def _future(self, verb: str) -> list[str] | None:
        irregular = {"etre": "ser", "avoir": "aur", "aller": "ir", "faire": "fer", "venir": "viendr",
                     "pouvoir": "pourr", "vouloir": "voudr", "savoir": "saur", "voir": "verr",
                     "devoir": "devr", "prendre": "prendr", "comprendre": "comprendr"}
        if verb in irregular:
            radical = irregular[verb]
        elif verb.endswith("re"):
            radical = verb[:-1]
        elif verb.endswith(("er", "ir")):
            radical = verb
        else:
            return None
        return [radical + end for end in ["ai", "as", "a", "ons", "ez", "ont"]]

    def _imperfect(self, verb: str) -> list[str] | None:
        if verb == "etre":
            radical = "ét"
        else:
            nous = (self._present(verb) or [None, None, None, None])[3]
            if not nous or not nous.endswith("ons"):
                return None
            radical = nous[:-3]
        return [radical + end for end in ["ais", "ais", "ait", "ions", "iez", "aient"]]

    def _passe_compose(self, verb: str) -> list[str] | None:
        aux = ["ai", "as", "a", "avons", "avez", "ont"]
        if verb == "aller":
            aux = ["suis", "es", "est", "sommes", "êtes", "sont"]
        pp = self._past_participle(verb)
        if not pp:
            return None
        return [f"{a} {pp}" for a in aux]

    def _past_participle(self, verb: str) -> str | None:
        if verb in PAST_PARTICIPLES:
            return PAST_PARTICIPLES[verb]
        if verb.endswith("er"):
            return verb[:-2] + "é"
        if verb.endswith("ir"):
            return verb[:-2] + "i"
        if verb.endswith("re"):
            return verb[:-2] + "u"
        return None

    def format_table(self, verb: str, tense: str, forms: list[str]) -> str:
        name = DISPLAY_VERBS.get(verb, verb)
        lines = [f"Conjugaison du verbe « {name} » au {tense} :"]
        for person, form in zip(PERSONNES, forms):
            # Petite correction esthétique : je aime -> j'aime.
            if person == "je" and form[0].lower() in "aeéiouh":
                lines.append(f"- j'{form}")
            else:
                lines.append(f"- {person} {form}")
        return "\n".join(lines)


if __name__ == "__main__":
    import sys
    engine = ConjugationEngine()
    print(engine.answer(" ".join(sys.argv[1:]) or "conjugue aimer"))
