#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
════════════════════════════════════════════════════════════════════
  JLQ-Hybride — Compréhension d'INTENTION + de SENS
════════════════════════════════════════════════════════════════════

Réunit les deux briques :
  • jlq_chatbot_fr.Chatbot  → comprend l'INTENTION (salutation, question,
    humeur…) avec tolérance aux fautes, élisions, synonymes.
  • jlq_sens.Sens           → extrait le SENS (qui fait quoi à qui :
    sujet, verbe, objet, compléments, négation, temps).

Stratégie :
  1. On tente d'abord l'intention. Si elle est reconnue avec confiance
     ET n'est pas une simple phrase déclarative → on répond par intention.
  2. Sinon, on analyse le SENS de la phrase et on répond à son CONTENU
     (on reformule ce qu'on a compris, on réagit au sujet/verbe/objet,
     on gère la négation et le temps).

Résultat : le bot ne se contente plus de classer, il montre qu'il a
compris de quoi parle la phrase — même inédite.

Nécessite jlq_chatbot_fr.py et jlq_sens.py dans le même dossier.
Python pur, aucune dépendance externe.

Usage :  python jlq_hybride.py            # conversation
         python jlq_hybride.py demo
"""

import random
import re
import sys
from pathlib import Path

try:
    from .chatbot_fr import Chatbot as ChatbotIntention, normaliser
    from .sense import Sens, PERSONNES
    from .knowledge import Savoir
    from .math_logic import MathLogic
    from .comprehension import ComprehensionEngine
    from .conjugation import ConjugationEngine
    from .dialogue import DialogueEngine
    from .learning_log import MisunderstandingLog
    from .memory_db import MemoryDB, DEFAULT_MEMORY_DB, normalize_text
    from .ollama_bridge import OllamaBridge, QwenResponse
except ImportError:  # permet aussi un lancement direct du fichier pendant le dev
    from chatbot_fr import Chatbot as ChatbotIntention, normaliser
    from sense import Sens, PERSONNES
    from knowledge import Savoir
    from math_logic import MathLogic
    from comprehension import ComprehensionEngine
    from conjugation import ConjugationEngine
    from dialogue import DialogueEngine
    from learning_log import MisunderstandingLog
    from memory_db import MemoryDB, DEFAULT_MEMORY_DB, normalize_text
    from ollama_bridge import OllamaBridge, QwenResponse

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)
DEFAULT_DB = str(DATA_DIR / "jlq_hybride.db")

BAD_QWEN_MARKERS = (
    "je suis maurice",
    "je suis jlq",
    "mon chatbot local",
    "quel est ton sujet",
    "quel est votre sujet",
    "n hesitez pas a me dire",
    "d accord je retiens",
    "je retiens cette reponse",
    "je vais retenir",
    "retiens",
    "sujet de recherche en politique",
    "ligue de france insoumise",
    "le macron est un terme",
    "date de programmation",
    "mois de l annee 2026",
)

POLITICAL_ALIASES = {
    "rn": "Rassemblement national (RN)",
    "rassemblement national": "Rassemblement national (RN)",
    "rassemblement nationnal": "Rassemblement national (RN)",
    "front national": "Rassemblement national (RN)",
    "lfi": "La France insoumise (LFI)",
    "la france insoumise": "La France insoumise (LFI)",
}


# petits utilitaires de rendu
def article_defini(gn):
    return gn.strip()


class Hybride:
    def __init__(self, db=DEFAULT_DB, memory_db=None, qwen_bridge=None):
        self.intent = ChatbotIntention(db=db)
        self.sens = Sens()
        self.savoir = Savoir()
        self.math = MathLogic()
        self.conjugation = ConjugationEngine()
        # En mode test (:memory:), on évite d'écrire des fichiers JSON.
        self.dialogue = (DialogueEngine(memory_file=None)
                         if db == ":memory:" else DialogueEngine())
        self.comprehension = (ComprehensionEngine(memory_file=None)
                              if db == ":memory:" else ComprehensionEngine())
        self.misunderstood = (MisunderstandingLog(path=None)
                              if db == ":memory:" else MisunderstandingLog())
        # Mémoire longue v1.8 : réponses apprises depuis Qwen/Ollama ou validées par Julien.
        if memory_db is not None:
            self.memory = memory_db
        else:
            self.memory = MemoryDB(":memory:" if db == ":memory:" else DEFAULT_MEMORY_DB)
        # Passerelle optionnelle v1.8 vers Ollama/Qwen.
        # Le bot reste utilisable même si Ollama n'est pas lancé.
        self.qwen = qwen_bridge if qwen_bridge is not None else OllamaBridge()
        # Métadonnées de la dernière réponse : permettent à l'utilisateur de
        # dire « mauvaise réponse » puis de corriger proprement la mémoire.
        self._last_answer_meta = {"source": None, "question": None, "answer_id": None}
        self._next_answer_meta = None
        self._awaiting_correction_for = None
        # Nettoyage préventif des réponses méta/corrompues enregistrées par
        # d'anciennes versions (ex. « Je suis Maurice » ou « Retiens »).
        self._purged_bad_answers = self._purge_known_bad_memory()

    # ---------- réactions fondées sur le SENS ----------
    def _reagir_au_sens(self, r):
        """Construit une réponse qui montre qu'on a compris le contenu."""
        suj, verbe, obj = r["sujet"], r["verbe"], r["objet"]
        attr, temps, neg = r["attribut"], r["temps"], r["negation"]
        comps = r["complements"]

        # question : on répond à ce qui est demandé
        if r["type"] == "question":
            if suj in ("qui", None) and verbe:
                return (f"Bonne question — tu demandes qui {self._infinitif(verbe)}"
                        + (f" {obj}" if obj else "") + ". Je ne sais pas, "
                        "mais je comprends ta question !")
            if verbe:
                return (f"Tu me demandes quelque chose à propos de "
                        f"« {self._infinitif(verbe)} ». Je n'ai pas la réponse, "
                        "mais j'ai bien saisi le sens.")
            return "Je comprends que c'est une question, mais je n'ai pas la réponse."

        # ordre / impératif
        if r["type"] == "ordre" and verbe:
            cible = f" {obj}" if obj else ""
            lieu = next((c["texte"] for c in comps if c["role"] == "lieu"), "")
            return (f"Tu me demandes de {self._infinitif(verbe)}{cible}"
                    + (f" {lieu}" if lieu else "") + ". Je note l'instruction !")

        # phrase avec attribut (X est Y)
        if verbe == "etre" and attr:
            sujet_affiche, attribut_affiche = self._miroir_pronoms(suj, attr)
            verbe_etre = self._etre_pour_sujet(sujet_affiche, neg)
            if neg:
                return f"Donc {sujet_affiche} {verbe_etre} {attribut_affiche}, si je comprends bien."
            return f"Je comprends : {sujet_affiche} {verbe_etre} {attribut_affiche}."

        # phrase action sujet-verbe-objet
        if suj and verbe:
            pers = r["personne"]
            base = self._conjuguer3(verbe, pers)
            action = base if not neg else "ne " + base + " pas"
            phrase = f"{suj} {action}"
            if obj:
                phrase += f" {obj}"
            for c in comps:
                phrase += f" {c['texte']}"
            quand = {"passé": " (dans le passé)", "futur": " (dans le futur)"}
            phrase += quand.get(temps, "")
            # commentaire selon les rôles compris
            details = []
            if obj:
                details.append(f"l'objet est « {obj} »")
            lieu = next((c["texte"] for c in comps if c["role"] == "lieu"), None)
            if lieu:
                details.append(f"le lieu est « {lieu} »")
            suffixe = (" (" + ", ".join(details) + ")") if details else ""
            base = f"Si je comprends bien : {phrase}.{suffixe}"
            # raisonnement : plausibilité selon la base de connaissances
            verdict = self.savoir.plausibilite(suj, verbe, obj)
            if verdict:
                base += f" D'après ce que je sais, {verdict[1]}."
            return base

        # juste un sujet
        if suj:
            return f"Tu me parles de « {suj} ». Dis-m'en plus !"
        return None

    def _miroir_pronoms(self, sujet, attribut):
        """Adapte je/tu et mon/ton dans les reformulations.

        Si l'utilisateur dit "je suis ton ami", le bot doit répondre
        "tu es mon ami". Si l'utilisateur dit "tu es mon ami", le bot
        doit répondre "je suis ton ami".
        """
        sujet = (sujet or "").strip()
        attribut = (attribut or "").strip()
        if sujet in {"je", "j", "moi"}:
            return "tu", self._remplacer_possessifs(attribut, {
                "ton": "mon", "ta": "ma", "tes": "mes",
            })
        if sujet in {"tu", "toi"}:
            return "je", self._remplacer_possessifs(attribut, {
                "mon": "ton", "ma": "ta", "mes": "tes",
            })
        return sujet, attribut

    def _remplacer_possessifs(self, texte, mapping):
        mots = texte.split()
        mots = [mapping.get(m, m) for m in mots]
        # Correction douce d'une faute fréquente : "ton amis" -> "ton ami".
        if len(mots) >= 2 and mots[-1] in {"amis", "amies"} and mots[-2] in {
            "mon", "ma", "mes", "ton", "ta", "tes", "un", "une"
        }:
            mots[-1] = "ami" if mots[-2] not in {"ma", "ta", "une"} else "amie"
        return " ".join(mots)

    def _etre_pour_sujet(self, sujet, neg=False):
        sujet = (sujet or "").strip()
        if neg:
            if sujet == "je":
                return "ne suis pas"
            if sujet == "tu":
                return "n'es pas"
            if sujet == "nous":
                return "ne sommes pas"
            if sujet == "vous":
                return "n'êtes pas"
            if sujet in {"ils", "elles"}:
                return "ne sont pas"
            return "n'est pas"
        if sujet == "je":
            return "suis"
        if sujet == "tu":
            return "es"
        if sujet == "nous":
            return "sommes"
        if sujet == "vous":
            return "êtes"
        if sujet in {"ils", "elles"}:
            return "sont"
        return "est"

    def _infinitif(self, lemme):
        return lemme

    def _conjuguer3(self, lemme, personne=2):
        """Conjugue au présent selon la personne (0=je … 5=ils)."""
        irr = {
            "etre": ["suis", "es", "est", "sommes", "etes", "sont"],
            "avoir": ["ai", "as", "a", "avons", "avez", "ont"],
            "aller": ["vais", "vas", "va", "allons", "allez", "vont"],
            "faire": ["fais", "fais", "fait", "faisons", "faites", "font"],
            "pouvoir": ["peux", "peux", "peut", "pouvons", "pouvez", "peuvent"],
            "vouloir": ["veux", "veux", "veut", "voulons", "voulez", "veulent"],
            "prendre": ["prends", "prends", "prend", "prenons", "prenez", "prennent"],
            "voir": ["vois", "vois", "voit", "voyons", "voyez", "voient"],
            "courir": ["cours", "cours", "court", "courons", "courez", "courent"],
            "dire": ["dis", "dis", "dit", "disons", "dites", "disent"],
            "venir": ["viens", "viens", "vient", "venons", "venez", "viennent"],
            "boire": ["bois", "bois", "boit", "buvons", "buvez", "boivent"],
        }
        p = personne if personne is not None else 2
        if lemme in irr:
            return irr[lemme][p]
        if lemme.endswith("er"):
            return lemme[:-2] + ["e", "es", "e", "ons", "ez", "ent"][p]
        if lemme.endswith("ir"):
            return lemme[:-2] + ["is", "is", "it", "issons", "issez", "issent"][p]
        return lemme

    def _question_est_ce_que(self, norm):
        """Répond à « est-ce qu'un X est un Y ? » via la hiérarchie is-a."""
        if "est" not in norm.split():
            return None
        uniq = []
        for w in norm.split():
            c = self.savoir.concept_dans(w)
            if c and c not in uniq:
                uniq.append(c)
        if len(uniq) >= 2:
            a, b = uniq[0], uniq[1]
            ai, bi = self.savoir._art_indef(a), self.savoir._art_indef(b)
            if self.savoir.est_ce_que(a, b):
                return f"Oui, {ai} {a} est bien {bi} {b}."
            return (f"Non, {ai} {a} n'est pas {bi} {b}. "
                    f"C'est {self.savoir._art_indef(self.savoir.hyperonymes(a)[0])} "
                    f"{self.savoir.hyperonymes(a)[0]}." if self.savoir.hyperonymes(a)
                    else f"Non, {ai} {a} n'est pas {bi} {b}.")
        return None

    # ---------- mémoire longue SQLite + Qwen/Ollama ----------
    def _is_yes_learn(self, message):
        """Valide seulement une demande explicite de mémorisation.

        Un simple « oui » ne suffit plus : cela évite d'enregistrer par erreur
        une réponse mauvaise lorsque l'utilisateur répond naturellement.
        """
        nm = normaliser(message)
        return bool(re.search(
            r"\b(oui|ok|d accord|vas y|yes)\b.*\b(retiens|retient|enregistre|memorise|garde|apprends?)\b",
            nm,
        ) or re.fullmatch(r"(?:retiens|enregistre|memorise|garde)(?: ca| cette reponse)?", nm or ""))

    def _is_no_learn(self, message):
        nm = normaliser(message)
        return bool(re.search(r"\b(non|nop|no)\b", nm) or "ne retiens pas" in nm or "oublie ca" in nm)

    def _answer_memory_control(self, message):
        """Gère les commandes autour de la mémoire Qwen en attente."""
        pending = self.memory.get_pending()
        nm = normaliser(message)
        raw = str(message or "").strip()

        # Permet : « oui, juste cette réponse : ... ». Le texte de Julien
        # remplace alors la réponse Qwen avant l'enregistrement SQLite.
        edited = re.search(
            r"^(?:oui[ ,]+)?(?:retiens?\s+)?(?:juste|seulement|uniquement)\s+"
            r"(?:(?:cette|cet|la)\s+)?r[ée]ponse\s*[:\-]\s*(.+)$",
            raw,
            flags=re.IGNORECASE,
        )
        if edited:
            if not pending:
                return "Il n'y a aucune réponse Qwen en attente à modifier."
            answer = edited.group(1).strip()
            if len(answer) < 3:
                return "La réponse corrigée est trop courte. Écris le texte complet après les deux-points."
            question = pending.get("question", "")
            self.memory.clear_pending()
            answer_id = self.memory.add_answer(
                question,
                answer,
                source="user-edited",
                validated=True,
            )
            self._tag_next_answer("feedback", question, answer_id)
            return (
                "D'accord 🙂 J'ai enregistré uniquement ta version dans SQLite "
                f"pour : « {question} »."
            )

        explicit = bool(re.search(r"\b(retiens|retient|enregistre|memorise|garde|apprends?)\b", nm))
        last_bot = normaliser(self.dialogue._last_bot_answer() or "")
        just_asked = "veux que je retienne" in last_bot or "oui retiens" in last_bot

        if pending and self._is_yes_learn(message) and (explicit or just_asked):
            if self._qwen_answer_is_bad(pending.get("answer", ""), pending.get("question", "")):
                self.memory.clear_pending()
                return "Je préfère ne pas l'enregistrer : la réponse de Qwen était trop vague ou hors sujet."
            learned = self.memory.validate_pending()
            if learned:
                return f"D'accord 🙂 J'ai enregistré cette réponse dans ma mémoire SQLite : « {learned.question} »."

        if pending and self._is_no_learn(message):
            self.memory.clear_pending()
            self._awaiting_correction_for = pending.get("question")
            return (
                "D'accord, je ne retiens pas cette réponse. "
                "Si elle était fausse, écris : « la bonne réponse est ... »."
            )

        if pending and re.fullmatch(r"(?:oui|ouais|ok|d accord|yes)", nm or ""):
            return "Pour l'enregistrer volontairement, dis exactement : « oui retiens ». Sinon dis « non »."

        if re.search(r"\b(qu est ce que tu as appris|liste ce que tu as appris|montre ta memoire|memoire sqlite)\b", nm):
            answers = self.memory.list_answers(limit=8)
            stats = self.memory.stats()
            if not answers:
                return ("Je n'ai pas encore de réponse apprise en mémoire SQLite. "
                        f"Incompréhensions enregistrées : {stats['unknown']}.")
            lignes = [f"J'ai {stats['learned']} réponse(s) validée(s) en mémoire SQLite. Voici les dernières :"]
            for item in answers:
                lignes.append(f"- {item.question} → {item.answer[:120]}")
            return "\n".join(lignes)

        if re.search(r"\bstat(?:s|istiques)? memoire\b|\bdb stats\b", nm):
            st = self.memory.stats()
            return ("Mémoire SQLite : "
                    f"{st['learned']} réponse(s) validée(s), "
                    f"{st['pending']} en attente, "
                    f"{st['unknown']} incompréhension(s) enregistrée(s), "
                    f"{st.get('facts', 0)} fait(s) simple(s).")

        if re.search(r"\b(as tu enregistre|as tu enregistrer|est ce que tu as enregistre|est ce que tu as enregistrer|tu as enregistre|tu as enregistrer|as tu retenu|c est enregistre)\b", nm):
            if pending:
                return (
                    f"Pas encore. Une réponse attend ta validation pour « {pending['question']} ». "
                    "Dis « oui retiens » pour la garder ou « non » pour la supprimer."
                )
            last = self.memory.last_answer()
            if last:
                return f"Oui. Ma dernière réponse enregistrée concerne : « {last.question} »."
            return "Non, je n'ai encore enregistré aucune réponse apprise dans SQLite."

        m_forget = re.search(r"\b(?:oublie|supprime|efface) (?:la )?(?:reponse|apprentissage) (?:sur|de|pour) (.+)$", nm)
        if m_forget:
            subject = m_forget.group(1).strip()
            count = self.memory.delete_answers_matching(subject)
            if count:
                return f"D'accord, j'ai supprimé {count} apprentissage(s) lié(s) à « {subject} »."
            return f"Je n'ai trouvé aucun apprentissage lié à « {subject} »."

        if re.search(r"\b(nettoie|supprime) (?:les )?(?:mauvaises|reponses qwen|mauvaises reponses)\b", nm):
            count = self.memory.purge_bad_answers(BAD_QWEN_MARKERS)
            return f"Nettoyage terminé : {count} mauvaise(s) réponse(s) supprimée(s)."

        return None

    def _tag_next_answer(self, source, question=None, answer_id=None):
        self._next_answer_meta = {
            "source": source,
            "question": question,
            "answer_id": answer_id,
        }

    def _answer_feedback_control(self, message):
        """Gère « mauvaise réponse », « non » et les corrections utilisateur."""
        nm = normaliser(message).strip()
        pending = self.memory.get_pending()

        # Une correction explicite peut suivre « mauvaise réponse » ou « non ».
        m_corr = re.search(
            r"^(?:la bonne reponse est|bonne reponse|correction|corrige avec|en fait)\s*[:\-]?\s*(.+)$",
            nm,
        )
        if m_corr and self._awaiting_correction_for:
            correction = m_corr.group(1).strip(" ,;:.?!")
            if correction:
                answer_id = self.memory.add_answer(
                    self._awaiting_correction_for,
                    correction[:1].upper() + correction[1:],
                    source="user-correction",
                    validated=True,
                )
                question = self._awaiting_correction_for
                self._awaiting_correction_for = None
                self._tag_next_answer("feedback", question, answer_id)
                return f"Merci 🙂 J'ai corrigé la réponse enregistrée pour : « {question} »."

        bad_feedback = bool(re.fullmatch(
            r"(?:mauvaise reponse|c est faux|ce n est pas ca|faux|tu te trompes|erreur|mauvais)",
            nm,
        ))

        if bad_feedback and self._awaiting_correction_for and not pending:
            return (
                "Oui, j'ai bien noté que cette réponse était mauvaise. "
                "Donne-moi la correction avec : « la bonne réponse est ... »."
            )

        # Un simple « non » avec une réponse en attente est géré par le contrôleur
        # SQLite juste après, afin de conserver un message clair « je ne retiens pas ».
        if pending and nm in {"non", "nan", "nop", "pas du tout"}:
            return None

        # Si une réponse Qwen attend une validation, un retour négatif la supprime.
        if bad_feedback and pending:
            question = pending.get("question")
            self.memory.clear_pending()
            self._awaiting_correction_for = question
            return (
                "Tu as raison de me le signaler : je supprime cette réponse en attente. "
                "Écris ensuite : « la bonne réponse est ... » si tu veux me corriger."
            )

        meta = self._last_answer_meta or {}
        factual_sources = {"qwen", "qwen_unstored", "learned_db", "culture", "local_fact"}
        simple_no = nm in {"non", "nan", "nop", "pas du tout"}
        if (bad_feedback or simple_no) and meta.get("source") in factual_sources:
            question = meta.get("question")
            answer_id = meta.get("answer_id")
            removed = 0
            if answer_id:
                removed = self.memory.delete_answer_by_id(int(answer_id))
            if question:
                self._awaiting_correction_for = question
            if removed:
                return (
                    "D'accord, cette réponse était mauvaise : je l'ai supprimée de SQLite. "
                    "Tu peux écrire : « la bonne réponse est ... »."
                )
            return (
                "D'accord, je considère ma dernière réponse comme incorrecte et je ne l'enregistre pas. "
                "Tu peux écrire : « la bonne réponse est ... »."
            )

        if bad_feedback:
            return (
                "D'accord, cette réponse ne te convient pas. "
                "Précise la question concernée ou écris : « la bonne réponse est ... »."
            )

        return None

    def _answer_learned_db(self, message):
        learned = self.memory.find_answer(message)
        if not learned:
            return None
        self._tag_next_answer("learned_db", learned.question, learned.id)
        return learned.answer

    def _clean_qwen_question(self, question):
        """Nettoie les formulations orales sans dégrader le français envoyé à Qwen."""
        q = str(question or "").replace("’", "'").strip(" ,;:.?!")
        q = re.sub(r"^(?:de|pour)\s+", "", q, flags=re.IGNORECASE)
        q = re.sub(r"^de\s+parle(?:r)?\s+de\s+", "Parle-moi de ", q, flags=re.IGNORECASE)
        q = re.sub(r"^de\s+parle(?:r)?\s+du\s+", "Parle-moi du ", q, flags=re.IGNORECASE)
        q = re.sub(r"^de\s+parle(?:r)?\s+des\s+", "Parle-moi des ", q, flags=re.IGNORECASE)
        q = re.sub(r"^parle\s+de\s+", "Parle-moi de ", q, flags=re.IGNORECASE)
        q = re.sub(r"^parler\s+de\s+", "Parle-moi de ", q, flags=re.IGNORECASE)
        q = re.sub(r"^explique\s+(?!moi\b)", "Explique-moi ", q, flags=re.IGNORECASE)
        q = re.sub(r"\s+", " ", q).strip()
        if not q:
            return ""
        return q[:1].upper() + q[1:]

    def _extract_force_qwen_question(self, message):
        raw = str(message or "").replace("’", "'").strip()
        patterns = [
            r"^qwen\s*[:\-]?\s*(.+)$",
            r"^demande\s+[aà]\s+qwen\s+(.+)$",
            r"^demande\s+[aà]\s+ollama\s+(.+)$",
            r"^pose\s+[aà]\s+qwen\s+(.+)$",
            r"^utilise\s+qwen\s+(.+)$",
        ]
        for pat in patterns:
            m = re.search(pat, raw, flags=re.IGNORECASE)
            if m:
                return self._clean_qwen_question(m.group(1))
        return None

    def _auto_qwen_enabled(self):
        """Indique si le secours automatique vers Qwen/Ollama est actif."""
        cfg = getattr(self.qwen, "config", {}) or {}
        return bool(cfg.get("auto_fallback", True))

    def _show_auto_qwen_errors(self):
        cfg = getattr(self.qwen, "config", {}) or {}
        return bool(cfg.get("show_auto_fallback_errors", True))

    def _is_weak_local_answer(self, response):
        """Repère les réponses qui prouvent surtout que le bot ne sait pas.

        Avant la v1.9, ces réponses bloquaient le fallback Qwen :
        le bot disait « je comprends ta question » et s'arrêtait là.
        Maintenant, on les considère comme des réponses faibles.
        """
        if not response:
            return True
        txt = normaliser(str(response))
        markers = (
            "je ne sais pas",
            "je n ai pas la reponse",
            "je comprends que c est une question",
            "bonne question tu demandes",
            "je comprends ta question",
            "mais je comprends ta question",
            "tu me demandes quelque chose a propos",
            "je n ai pas tout saisi",
            "reformule",
            "je ne sais pas encore ou est",
            "je n ai pas encore de reponse apprise",
            "je note l instruction",
            "j en connais peut etre un peu",
            "pose moi une question simple",
            "tu me parles de",
            "dis m en plus",
        )
        return any(m in txt for m in markers)

    def _answer_if_unknown_policy_question(self, message):
        """Répond aux questions du type : « et si tu ne sais pas ? »."""
        nm = normaliser(message)
        if re.search(r"\b(et si tu sais pas|si tu sais pas|si tu ne sais pas|quand tu sais pas|quand tu ne sais pas|si tu comprends pas)\b", nm):
            return (
                "Si je ne sais pas, je fais dans cet ordre : je cherche dans ma mémoire SQLite, "
                "j'essaie mes règles de compréhension, puis je demande à Qwen/Ollama si Ollama est lancé. "
                "Si la réponse de Qwen est utile, je te propose de la retenir avec « oui retiens »."
            )
        return None

    def _maybe_ask_qwen_for_weak_answer(self, message, local_response):
        """Utilise Qwen quand la réponse locale est trop faible."""
        if not self._auto_qwen_enabled() or not self._is_weak_local_answer(local_response):
            return local_response
        rep_qwen = self._ask_qwen(message, forced=False, show_error=self._show_auto_qwen_errors())
        if rep_qwen:
            return rep_qwen
        return local_response

    def _qwen_context(self, *, include_topic=True):
        """Contexte volontairement minimal pour les très petits modèles.

        La date, le nom du bot et le sujet précédent ont été retirés : Qwen
        0.6B les recopiait parfois dans des réponses sans rapport. Les suivis
        de conversation sont déjà résolus localement avant l'appel à Ollama.
        """
        return (
            "Réponds en français. Traite uniquement la demande utilisateur. "
            "N'ajoute aucun thème, parti, personne, planète ou exemple qui n'est pas demandé."
        )

    def _purge_known_bad_memory(self):
        try:
            count = self.memory.purge_bad_answers(BAD_QWEN_MARKERS)
            # Contrôle sémantique des anciennes réponses : utile après une mise
            # à jour, car une réponse peut être mauvaise sans contenir un marqueur exact.
            for item in self.memory.list_answers(limit=500, validated_only=False):
                if str(item.source or "").lower() == "qwen" and self._qwen_answer_is_bad(item.answer, item.question):
                    count += self.memory.delete_answer_by_id(item.id)
            pending = self.memory.get_pending()
            if pending and self._qwen_answer_is_bad(pending.get("answer", ""), pending.get("question", "")):
                self.memory.clear_pending()
            return count
        except Exception:
            return 0

    def _sanitize_qwen_text(self, text):
        """Retire traces de raisonnement et phrases méta parasites."""
        raw = str(text or "").strip()
        raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.IGNORECASE | re.DOTALL)
        raw = re.sub(r"^(?:réponse directe|reponse directe|assistant)\s*:\s*", "", raw, flags=re.IGNORECASE)
        # Suppression de phrases typiques provoquées par l'ancien contexte.
        patterns = [
            r"(?:bonjour[!,. ]*)?je suis (?:maurice|jlq)[^.?!]*(?:[.?!]|$)",
            r"d[’']?accord[, ]+je (?:retiens|vais retenir|enregistre|vais enregistrer)[^.?!]*(?:[.?!]|$)",
            r"je retiens cette réponse[^.?!]*(?:[.?!]|$)",
            r"quel est (?:ton|votre) sujet[^.?!]*(?:[.?!]|$)",
            r"si vous avez besoin[^.?!]*(?:[.?!]|$)",
            r"n[’']?hésitez pas[^.?!]*(?:[.?!]|$)",
        ]
        for pat in patterns:
            raw = re.sub(pat, " ", raw, flags=re.IGNORECASE)
        raw = re.sub(r"\s+", " ", raw).strip(" -\n\t")
        return raw

    def _expected_qwen_terms(self, question):
        q = normaliser(question)
        groups = []
        if re.search(r"\b(rn|rassemblement nationnal?|front national)\b", q):
            groups.append({"rn", "rassemblement", "national", "parti"})
        if re.search(r"\b(lfi|france insoumise)\b", q):
            groups.append({"lfi", "france", "insoumise", "mouvement", "parti"})
        if "macron" in q:
            groups.append({"macron", "emmanuel", "politique", "president", "francais"})
        if re.search(r"\bfrance\b", q) and "france insoumise" not in q:
            groups.append({"france", "pays", "europe", "europeen", "republique", "paris"})
        if re.search(r"\bmars\b", q):
            groups.append({"mars", "planete", "solaire", "rouge", "soleil"})
        if "politique" in q:
            groups.append({"politique", "pouvoir", "etat", "gouvernement", "loi", "citoyen"})
        if "trou noir" in q or "trous noirs" in q:
            groups.append({"trou", "noir", "gravite", "espace", "astre"})
        if re.search(r"\bqwen\b", q):
            groups.append({"qwen", "modele", "intelligence", "ia", "alibaba"})
        return groups

    def _qwen_has_unrequested_subjects(self, text, question):
        """Repère les thèmes parasites recopiés depuis une consigne interne.

        Qwen 0.6B mélangeait par exemple France, LFI, RN et Mars dans une
        même réponse. Une entité protégée n'est acceptée que si elle figure
        déjà dans la question.
        """
        answer = normaliser(text)
        q = normaliser(question)
        protected = {
            "lfi": ("lfi", "france insoumise", "ligue de france insoumise"),
            "rn": (" rn ", "rassemblement national", "front national"),
            "mars": ("mars", "planete rouge"),
            "macron": ("macron", "emmanuel macron"),
        }
        padded_answer = f" {answer} "
        padded_q = f" {q} "
        for aliases in protected.values():
            in_answer = any(alias in padded_answer for alias in aliases)
            in_question = any(alias in padded_q for alias in aliases)
            if in_answer and not in_question:
                return True
        return False

    def _qwen_answer_is_bad(self, text, question):
        clean = self._sanitize_qwen_text(text)
        norm = normaliser(clean)
        q = normaliser(question)
        words = norm.split()
        if len(clean) < 12 or len(words) < 3:
            return True
        if any(marker in norm for marker in BAD_QWEN_MARKERS):
            return True
        if self._qwen_has_unrequested_subjects(clean, question):
            return True
        if clean.endswith("?") and len(words) < 18:
            return True

        # Rejette les répétitions grossières fréquentes des très petits modèles.
        sentences = [normaliser(s) for s in re.split(r"[.!?]+", clean) if normaliser(s)]
        if len(sentences) >= 3:
            unique = set(sentences)
            if len(unique) <= max(1, len(sentences) // 2):
                return True
        if len(words) >= 16:
            chunks = [" ".join(words[i:i + 6]) for i in range(max(0, len(words) - 5))]
            if len(chunks) != len(set(chunks)):
                return True

        # Contrôles sémantiques ciblés sur les erreurs réellement observées.
        if "macron" in q:
            if "emmanuel macron" not in norm and "homme politique" not in norm:
                return True
            if "terme utilise" in norm or "gouvernement local" in norm:
                return True
        if re.search(r"\bfrance\b", q) and "france insoumise" not in q:
            if "france" not in norm or not any(x in norm for x in ("pays", "europe", "republique", "paris")):
                return True
        if re.search(r"\b(lfi|france insoumise)\b", q):
            if "france insoumise" not in norm:
                return True
            if "ligue de france" in norm:
                return True
        if re.search(r"\b(rn|rassemblement national)\b", q):
            if "rassemblement national" not in norm:
                return True
        if "mars" in q and any(x in q for x in ("planete", "univers", "systeme solaire", "astre")):
            if "planete" not in norm or "mois" in norm:
                return True
        if "gauche ou droite" in q or "de quel cote" in q:
            if not any(x in norm for x in ("gauche", "droite", "centre")):
                return True

        for group in self._expected_qwen_terms(question):
            if not any(term in norm for term in group):
                return True
        return False

    def _strict_retry_question(self, question):
        subject = self._subject_from_question(question)
        if subject:
            return (
                f"Définis précisément « {subject} » en français simple. "
                f"Commence exactement par « {subject} est ». Donne 2 ou 3 faits généraux stables. "
                "Ne parle pas de toi, ne pose pas de question et ne dis pas que tu vas retenir la réponse."
            )
        return (
            f"Réponds directement et factuellement à cette demande : {question}. "
            "Ne parle pas de toi, ne pose pas de question et ne mentionne aucune mémoire."
        )

    def _subject_from_question(self, question):
        q = str(question or "").strip(" .?!")
        patterns = [
            r"(?i)^parle-moi (?:simplement )?de (.+?)(?:\.|$)",
            r"(?i)^définis (?:précisément )?[«\"]?(.+?)[»\"]?(?: en français.*)?$",
            r"(?i)^qui est (.+)$",
            r"(?i)^à quel parti politique correspond (.+)$",
            r"(?i)^explique (?:simplement )?(?:ce qu est |ce qu'est )?(.+)$",
        ]
        for pat in patterns:
            m = re.search(pat, q)
            if m:
                return m.group(1).strip(" .?!«»\"")
        return None

    def _local_qwen_fallback(self, question):
        q = normaliser(question)
        if re.search(r"\b(rn|rassemblement nationnal?|front national)\b", q):
            return (
                "Le Rassemblement national (RN) est un parti politique français, anciennement appelé Front national. "
                "Pour ses dirigeants, son programme ou ses résultats actuels, il faut vérifier une source récente."
            )
        if re.search(r"\b(lfi|france insoumise)\b", q):
            return (
                "La France insoumise (LFI) est un mouvement politique français créé en 2016. "
                "Pour ses responsables, son programme ou son actualité, il faut vérifier une source récente."
            )
        if re.search(r"\bfrance\b", q) and "france insoumise" not in q:
            return (
                "La France est un pays d'Europe occidentale. Sa capitale est Paris, "
                "sa langue officielle est le français et elle fait partie de l'Union européenne."
            )
        if "politique" in q:
            return (
                "La politique concerne l'organisation de la vie collective, les institutions, les lois et l'exercice du pouvoir. "
                "Pour l'actualité politique, il faut consulter une source récente."
            )
        if "trou noir" in q or "trous noirs" in q:
            return (
                "Un trou noir est une région de l'espace où la gravité est si forte que même la lumière ne peut pas s'en échapper. "
                "Il peut se former notamment après l'effondrement d'une étoile massive."
            )
        if re.search(r"\bqwen\b", q):
            return (
                "Qwen est une famille de modèles d'intelligence artificielle capables de comprendre et générer du texte. "
                "Dans ce projet, Ollama permet d'exécuter un modèle Qwen localement."
            )
        if "macron" in q:
            return (
                "Emmanuel Macron est un homme politique français. Il a fondé le mouvement En Marche et a été élu président de la République en 2017, puis réélu en 2022. "
                "Pour connaître sa fonction exacte aujourd'hui, il faut vérifier une source récente."
            )
        if re.search(r"\bmars\b", q):
            return (
                "Mars est la quatrième planète du Système solaire en partant du Soleil. "
                "On l'appelle la planète rouge à cause des oxydes de fer présents à sa surface."
            )
        return None

    def _is_volatile_question(self, question):
        q = normaliser(question)
        return bool(re.search(
            r"\b(politique|president|premier ministre|gouvernement|election|parti|rn|lfi|macron|depute|senateur|gauche|droite|france insoumise|rassemblement national)\b",
            q,
        ))

    def _ask_qwen(self, question, *, forced=False, show_error=False, allow_learning=True, note=None, memory_key=None):
        """Demande à Qwen, contrôle la qualité et évite les mauvais apprentissages."""
        clean_question = self._clean_qwen_question(question)
        rep = self.qwen.ask(clean_question, context=self._qwen_context())
        ok = getattr(rep, "ok", False)
        text = self._sanitize_qwen_text(getattr(rep, "text", ""))
        model = getattr(rep, "model", "qwen")
        error = getattr(rep, "error", None)

        if ok and self._qwen_answer_is_bad(text, clean_question):
            retry_enabled = bool((getattr(self.qwen, "config", {}) or {}).get("retry_bad_answers", True))
            if retry_enabled:
                retry_question = self._strict_retry_question(clean_question)
                rep2 = self.qwen.ask(retry_question, context=self._qwen_context(include_topic=False))
                if getattr(rep2, "ok", False):
                    retry_text = self._sanitize_qwen_text(getattr(rep2, "text", ""))
                    if not self._qwen_answer_is_bad(retry_text, clean_question):
                        text = retry_text
                        model = getattr(rep2, "model", model)
                        ok = True
                    else:
                        ok = False
                else:
                    ok = False
                    error = getattr(rep2, "error", error)
            else:
                ok = False

        if ok and text:
            intro = "D'après Qwen" if not forced else "Réponse de Qwen"
            answer = f"{intro} ({model}) :\n{text}"
            if note:
                answer += f"\n\n{note}"

            cfg = getattr(self.qwen, "config", {}) or {}
            if self._is_volatile_question(clean_question) and not bool(cfg.get("learn_volatile_facts", False)):
                allow_learning = False
                answer += "\n\nJe ne mémorise pas automatiquement ce sujet, car les informations politiques peuvent changer."

            if allow_learning:
                learned_question = self._clean_qwen_question(memory_key or clean_question)
                self.memory.save_pending(learned_question, text, source="qwen", model=model)
                self._tag_next_answer("qwen", learned_question)
                answer += (
                    "\n\nTu veux que je retienne cette réponse dans ma mémoire SQLite ? "
                    "Réponds « oui retiens » ou « non »."
                )
            if not allow_learning:
                self._tag_next_answer("qwen_unstored", memory_key or clean_question)
            return answer

        fallback = self._local_qwen_fallback(clean_question)
        if fallback:
            self._tag_next_answer("local_fact", memory_key or clean_question)
            return (
                "Qwen a répondu de manière trop vague ou hors sujet, donc je n'enregistre pas sa réponse.\n"
                f"Réponse locale : {fallback}"
            )

        if forced or show_error:
            prefix = (
                "Je voulais demander à Qwen/Ollama, mais la réponse était inutilisable."
                if ok or text
                else "Je n'ai pas réussi à demander à Qwen/Ollama."
            )
            detail = error or "réponse trop vague ou hors sujet"
            return (
                f"{prefix} Détail : {detail}.\n"
                "Je ne l'ai pas enregistrée. Essaie une question plus précise ou un modèle plus grand."
            )
        return None

    def _remember_topic(self, topic):
        topic = normaliser(topic).strip(" ,;:.?!")
        topic = re.sub(r"^(?:le|la|les|l|un|une|des|du|de la)\s+", "", topic)
        if topic:
            self.dialogue.state["last_topic"] = topic
            try:
                self.dialogue._save()
            except Exception:
                pass
        return topic

    def _extract_topic_request(self, message):
        nm = normaliser(message).strip(" ,;:.?!")
        patterns = [
            r"^parle moi (?:de|du|des|de la)\s+(.+)$",
            r"^parle (?:de|du|des|de la)\s+(.+)$",
            r"^explique moi\s+(.+)$",
            r"^explique\s+(.+)$",
            r"^que sais tu (?:sur|de)\s+(.+)$",
            r"^(?:tu connais|connais tu|est ce que tu connais)\s+(.+)$",
            r"^et (?:le|la|les|l)\s+(.+)$",
            r"^quel parti(?: politique)?(?: est| c est)?\s+(.+)$",
            r"^(.+?) c est quel parti$",
        ]
        for pat in patterns:
            m = re.search(pat, nm)
            if m:
                topic = m.group(1).strip(" ,;:.?!")
                topic = re.sub(r"^(?:le|la|les|l|un|une|des|du|de la)\s+", "", topic)
                return topic
        return None

    def _answer_capability_summary(self, message):
        nm = normaliser(message)
        if not re.search(r"\b(parle moi de ce que tu sais|qu est ce que tu sais faire|dis moi ce que tu sais)\b", nm):
            return None
        st = self.memory.stats()
        return (
            "Je sais discuter simplement, retenir ton prénom et mon nom, faire des calculs, "
            "conjuguer des verbes, expliquer plusieurs sujets et demander à Qwen quand mes règles ne suffisent pas. "
            f"Ma mémoire SQLite contient actuellement {st['learned']} réponse(s) validée(s) "
            f"et {st.get('facts', 0)} fait(s) simple(s)."
        )

    def _relation_display(self, relation):
        return {
            "president": "président",
            "premier ministre": "Premier ministre",
            "roi": "roi",
            "reine": "reine",
            "capitale": "capitale",
        }.get(relation, relation)

    def _answer_current_office_question(self, message):
        nm = normaliser(message).strip(" ,;:.?!")
        m = re.search(
            r"^qui (?:est|es) (?:le |la )?(president|presidente|premier ministre|roi|reine)(?: de (.+))?$",
            nm,
        )
        if not m:
            return None
        relation = m.group(1).replace("presidente", "president")
        relation_display = self._relation_display(relation)
        place = (m.group(2) or "").strip()
        place = re.sub(r"^(?:la|le|les|l)\s+", "", place)
        if not place:
            return "De quel pays parles-tu ? Par exemple : « qui est le président de la France ? »"
        fact = self.memory.find_fact(relation=relation, object_value=place)
        if fact:
            return (
                f"Tu m'as indiqué que {fact['subject']} est le {relation_display} de {fact['object']}. "
                "Cette fonction peut changer : pour une réponse actuelle, vérifie une source récente."
            )
        question = f"Qui est actuellement le {relation_display} de {place} ?"
        return self._ask_qwen(
            question,
            forced=False,
            show_error=self._show_auto_qwen_errors(),
            allow_learning=False,
            note="Attention : Qwen fonctionne ici sans accès garanti à Internet ; cette information peut être datée.",
        )

    def _learn_simple_relation_fact(self, message):
        nm = normaliser(message).strip(" ,;:.?!")
        m = re.search(
            r"^([a-z0-9_-]+(?: [a-z0-9_-]+){0,3}) (?:est|es) "
            r"(?:le |la |un |une )?"
            r"(president|presidente|premier ministre|roi|reine|capitale) "
            r"(?:de|du|des) (.+)$",
            nm,
        )
        if not m:
            return None
        subject = m.group(1).strip().title()
        relation = m.group(2).replace("presidente", "president")
        relation_display = self._relation_display(relation)
        object_value = re.sub(r"^(?:la|le|les|l)\s+", "", m.group(3).strip()).title()
        self.memory.add_fact(subject, relation, object_value, source="user", verified=False)
        article = "la" if relation in {"reine", "capitale"} else "le"
        return (
            f"Je comprends : tu affirmes que {subject} est {article} {relation_display} de {object_value}. "
            "Je le retiens comme une information donnée par toi, sans la considérer comme vérifiée en direct."
        )

    def _canonical_topic(self, topic):
        raw = str(topic or "").strip(" ,;:.?!")
        raw = re.sub(r"^(?:en|sur)\s+", "", raw, flags=re.IGNORECASE)
        topic_norm = normaliser(raw).strip(" ,;:.?!")
        if topic_norm in POLITICAL_ALIASES:
            return POLITICAL_ALIASES[topic_norm]
        if topic_norm in {"trou noir", "trous noir", "trou noirs", "trous noirs"}:
            return "trous noirs"
        if topic_norm in {"mars", "planete mars", "la planete mars"}:
            return "Mars"
        return raw

    def _is_political_topic(self, topic):
        norm = normaliser(topic)
        return bool(re.search(r"\b(politique|parti|rn|lfi|rassemblement national|france insoumise|macron)\b", norm))

    def _answer_political_position_question(self, message):
        nm = normaliser(message).strip(" ,;:.?!*")
        if not re.search(r"\b(de quel cote|gauche ou droite|plutot a gauche|plutot a droite)\b", nm):
            return None
        if re.search(r"\b(lfi|france insoumise)\b", nm):
            self._tag_next_answer("local_fact", message)
            return (
                "La France insoumise (LFI) est généralement classée à gauche, souvent dans la gauche radicale. "
                "Les étiquettes politiques peuvent varier selon les sources et les périodes."
            )
        if re.search(r"\b(rn|rassemblement national)\b", nm):
            self._tag_next_answer("local_fact", message)
            return (
                "Le Rassemblement national (RN) est généralement classé à l'extrême droite ou à la droite radicale. "
                "Les formulations exactes peuvent varier selon les sources."
            )
        return None

    def _answer_known_entity_local(self, topic):
        norm = normaliser(topic)
        if norm == "macron" or norm == "emmanuel macron":
            return (
                "Emmanuel Macron est un homme politique français. Il a fondé le mouvement En Marche et a été élu président de la République en 2017, puis réélu en 2022. "
                "Pour sa fonction exacte aujourd'hui, vérifie une source récente."
            )
        if norm == normaliser(POLITICAL_ALIASES["lfi"]):
            return (
                "La France insoumise (LFI) est un mouvement politique français créé en 2016. "
                "Elle est généralement classée à gauche, souvent dans la gauche radicale."
            )
        if norm == normaliser(POLITICAL_ALIASES["rn"]):
            return (
                "Le Rassemblement national (RN) est un parti politique français, anciennement appelé Front national. "
                "Il est généralement classé à l'extrême droite ou à la droite radicale."
            )
        return None

    def _answer_mars(self, message):
        nm = normaliser(message).strip(" ,;:.?!")
        if not re.search(r"\bmars\b", nm):
            return None

        # Une mention du mois doit rester distincte de la planète.
        if re.search(r"\b(mois|calendrier|date|printemps)\b", nm):
            self._tag_next_answer("local_fact", message)
            return "Mars est le troisième mois de l'année, après février et avant avril."

        planet_clues = re.search(
            r"\b(planete|astre|univers|espace|systeme solaire|rouge|soleil|orbite)\b",
            nm,
        )
        last_topic = normaliser(self.dialogue.state.get("last_topic") or "")
        if planet_clues or last_topic in {"univers", "espace", "cosmos", "systeme solaire", "mars"}:
            self._remember_topic("Mars")
            self._tag_next_answer("local_fact", message)
            return (
                "Mars est la quatrième planète du Système solaire en partant du Soleil. "
                "On l'appelle la planète rouge à cause des oxydes de fer présents à sa surface."
            )

        if re.fullmatch(r"(?:parle moi de )?(?:la planete )?mars", nm) or nm == "mars":
            return "Tu parles de la planète Mars ou du mois de mars ?"

        if re.search(r"\bmars (?:est|es|une|un)+ .*planete\b|\bmars .* planete\b", nm):
            self._remember_topic("Mars")
            self._tag_next_answer("local_fact", message)
            return "Oui, Mars est bien une planète : c'est la quatrième planète du Système solaire."
        return None

    def _answer_named_entity_question(self, message):
        nm = normaliser(message).strip(" ,;:.?!")
        m = re.search(r"^qui (?:est|es) (.+)$", nm)
        if not m:
            return None
        entity = m.group(1).strip()
        if entity in {"tu", "toi", "le president", "la presidente", "president", "presidente"}:
            return None
        if entity.startswith(("le president de ", "la presidente de ", "premier ministre de ")):
            return None
        entity_display = self._canonical_topic(entity)
        self._remember_topic(entity_display)
        local = self._answer_known_entity_local(entity_display)
        if local:
            self._tag_next_answer("local_fact", message)
            return local
        return self._ask_qwen(
            f"Qui est {entity_display} ? Donne seulement une courte identification générale et signale ce qui peut être daté.",
            forced=False,
            show_error=self._show_auto_qwen_errors(),
            allow_learning=not self._is_volatile_question(entity_display),
        )

    def _answer_topic_request(self, message):
        topic = self._extract_topic_request(message)
        if not topic:
            return None
        topic = self._canonical_topic(topic)
        topic_norm = normaliser(topic)

        # Ces questions ont déjà des modules locaux précis.
        if any(x in topic_norm for x in ("conjugaison", "mathematique", "calcul")):
            return None
        previous = self.dialogue.state.get("last_topic")
        self._remember_topic(topic)

        local_entity = self._answer_known_entity_local(topic)
        if local_entity:
            self._tag_next_answer("local_fact", message)
            return local_entity

        if topic_norm == "mars":
            self._tag_next_answer("local_fact", message)
            return (
                "Mars est la quatrième planète du Système solaire en partant du Soleil. "
                "On l'appelle la planète rouge à cause des oxydes de fer présents à sa surface."
            )

        # Culture générale locale fiable en premier.
        local = self.dialogue.culture.answer(f"parle moi de {topic}")
        if local:
            self._tag_next_answer("culture", message)
            return local

        if topic_norm == "politique":
            question = (
                "Explique simplement ce qu'est la politique en général, son rôle dans la société "
                "et la différence entre gouvernement, parlement et citoyens."
            )
        elif topic_norm == normaliser(POLITICAL_ALIASES["rn"]):
            question = (
                "Explique ce qu'est le Rassemblement national (RN), un parti politique français. "
                "Donne trois faits généraux stables, sans parler de toi et sans inventer d'actualité."
            )
        elif topic_norm == normaliser(POLITICAL_ALIASES["lfi"]):
            question = (
                "Explique ce qu'est La France insoumise (LFI), un mouvement politique français. "
                "Donne trois faits généraux stables, sans parler de toi et sans inventer d'actualité."
            )
        elif normaliser(message).startswith("quel parti"):
            question = f"À quel parti politique correspond {topic} ? Donne son nom complet et une définition générale courte."
        elif normaliser(message).startswith("et "):
            question = f"Parle-moi simplement de {topic}."
            if previous and normaliser(previous) != topic_norm:
                question += f" Le sujet précédent était {previous}. Fais le lien seulement si c'est utile."
        else:
            question = (
                f"Parle-moi simplement de {topic}. Définis le sujet dès la première phrase "
                "et donne deux ou trois informations utiles."
            )

        return self._ask_qwen(
            question,
            forced=False,
            show_error=self._show_auto_qwen_errors(),
            allow_learning=not self._is_political_topic(topic),
            memory_key=f"parle moi de {topic}",
        )

    # ---------- apprentissage naturel ----------
    def _natural_teaching(self, message):
        """Comprend : « si je te dis X, tu me réponds Y ».

        C'est plus naturel que la commande avancée « apprends: X => Y » et ça
        permet à Julien de corriger le bot pendant la discussion.
        """
        nm = normaliser(message)
        patterns = [
            r"\bsi je te dis\s+(.+?)\s+tu me reponds?\s+(.+)$",
            r"\bquand je dis\s+(.+?)\s+tu me reponds?\s+(.+)$",
            r"\bsi je dis\s+(.+?)\s+tu me reponds?\s+(.+)$",
            r"\bquand je dit\s+(.+?)\s+tu me reponds?\s+(.+)$",
            r"\bquand je dis\s+(.+?)\s+tu dois repondre\s+(.+)$",
            r"\bsi je te dis\s+(.+?)\s+tu dois repondre\s+(.+)$",
            r"\bsi je te dis\s+(.+?)\s+tu dis\s+(.+)$",
            r"\bquand je dis\s+(.+?)\s+tu dis\s+(.+)$",
        ]
        for pat in patterns:
            m = re.search(pat, nm)
            if not m:
                continue
            motif = m.group(1).strip(" ,;:.?!")
            reponse = m.group(2).strip(" ,;:.?!")
            if motif and reponse and len(motif.split()) <= 12:
                self.intent.mem.apprendre_paire(motif, reponse)
                return f"C'est appris 🙂 Quand tu me diras « {motif} », je répondrai « {reponse} »."
        return None

    def _answer_learned_pair(self, message):
        nm = normaliser(message)
        try:
            return self.intent._paire_apprise(nm)
        except Exception:
            return None

    # ---------- point d'entrée ----------
    def _final(self, message, response):
        """Centralise la réponse et mémorise sa provenance pour les corrections."""
        if self._next_answer_meta is not None:
            self._last_answer_meta = self._next_answer_meta
            self._next_answer_meta = None
        else:
            self._last_answer_meta = {"source": "dialogue", "question": message, "answer_id": None}
        try:
            self.dialogue.remember_turn(message, response)
        except Exception:
            pass
        return response

    def repondre(self, message):
        # 0) retour utilisateur sur une mauvaise réponse / correction.
        rep_feedback = self._answer_feedback_control(message)
        if rep_feedback:
            return self._final(message, rep_feedback)

        # 0) mémoire longue SQLite / confirmation d'une réponse Qwen en attente.
        rep_mem_control = self._answer_memory_control(message)
        if rep_mem_control:
            return self._final(message, rep_mem_control)

        rep_unknown_policy = self._answer_if_unknown_policy_question(message)
        if rep_unknown_policy:
            return self._final(message, rep_unknown_policy)

        # 0 bis) appel forcé à Qwen/Ollama : "demande a qwen ..." ou "qwen: ...".
        forced_qwen_question = self._extract_force_qwen_question(message)
        if forced_qwen_question:
            return self._final(message, self._ask_qwen(forced_qwen_question, forced=True))

        # 0 ter) apprentissage naturel / réponses apprises.
        rep_teach = self._natural_teaching(message)
        if rep_teach:
            return self._final(message, rep_teach)

        rep_learned = self._answer_learned_pair(message)
        if rep_learned:
            return self._final(message, rep_learned)

        rep_position = self._answer_political_position_question(message)
        if rep_position:
            return self._final(message, rep_position)

        rep_mars = self._answer_mars(message)
        if rep_mars:
            return self._final(message, rep_mars)

        # Questions potentiellement actuelles : elles ne doivent pas être
        # écrasées par une ancienne réponse apprise en SQLite.
        rep_office = self._answer_current_office_question(message)
        if rep_office:
            return self._final(message, rep_office)

        rep_named = self._answer_named_entity_question(message)
        if rep_named:
            return self._final(message, rep_named)

        rep_learned_db = self._answer_learned_db(message)
        if rep_learned_db:
            return self._final(message, rep_learned_db)

        rep_summary = self._answer_capability_summary(message)
        if rep_summary:
            return self._final(message, rep_summary)

        rep_fact = self._learn_simple_relation_fact(message)
        if rep_fact:
            return self._final(message, rep_fact)

        rep_topic = self._answer_topic_request(message)
        if rep_topic:
            return self._final(message, rep_topic)

        # 1) dialogue simple ciblé : nom du bot, ami, culture générale, soutien.
        # On le place avant les maths pour éviter que « combien de pays » soit
        # pris pour une expression mathématique vide.
        rep_dialogue = self.dialogue.answer(message)
        if rep_dialogue:
            return self._final(message, rep_dialogue)

        # 2) logique mathématique : calculs réels, après le dialogue.
        rep_math = self.math.answer(message)
        if rep_math:
            return self._final(message, rep_math)

        # 3) conjugaison : demandes du type "conjugue le verbe aimer".
        rep_conjug = self.conjugation.answer(message)
        if rep_conjug:
            return self._final(message, rep_conjug)

        # 4) compréhension contextuelle : questions sur les faits déjà vus.
        rep_context = self.comprehension.answer(message)
        if rep_context:
            rep_context = self._maybe_ask_qwen_for_weak_answer(message, rep_context)
            return self._final(message, rep_context)

        # 1) intention d'abord
        info = self.intent.nlu.comprendre(message)
        intent = info["intent"]

        # définition : si le sujet est un concept connu → on le DÉFINIT vraiment
        if intent == "definition" and info["sujet"] and \
                self.savoir.existe(info["sujet"]):
            return self._final(message, self.savoir.definir(info["sujet"]))

        # Variante tolérante sans apostrophe : « c est quoi un dragon ».
        nm_definition = normaliser(message)
        m_def = re.search(r"\bc est quoi (?:un |une |le |la |l |du |de la |des )?([a-z0-9_-]+)\b", nm_definition)
        if m_def and self.savoir.existe(m_def.group(1)):
            return self._final(message, self.savoir.definir(m_def.group(1)))

        # questions « est-ce qu'un X est un Y ? »
        eq = self._question_est_ce_que(normaliser(message))
        if eq and "?" in message:
            return self._final(message, eq)

        # cause/conséquence : « que fait le feu », « pourquoi la pluie »
        nm = normaliser(message)
        if any(k in nm for k in ("que fait", "que se passe", "pourquoi",
                                 "consequence", "il se passe quoi")):
            c = self.savoir.concept_dans(nm)
            if c:
                exp = self.savoir.expliquer(c)
                if exp:
                    return self._final(message, exp)

        # intentions « sociales » claires → réponse par intention
        sociales = {"salutation", "ca_va", "et_toi", "aurevoir", "remerciement",
                    "identite", "createur", "capacites", "age", "langue",
                    "meteo", "heure", "date", "blague", "aide", "compliment",
                    "insulte", "amour", "excuse", "repeter", "passetemps",
                    "presentation", "definition"}
        if (intent in sociales and info["confiance"] >= 2) \
                or intent == "presentation" or intent == "definition" \
                or info["prenom"]:
            return self._final(message, self.intent.repondre(message))

        # 2) sinon : comprendre le SENS de la phrase
        analyse = self.sens.analyser(message)
        reponse = self._reagir_au_sens(analyse)
        if reponse:
            self.comprehension.learn_from_analysis(analyse)
            reponse = self._maybe_ask_qwen_for_weak_answer(message, reponse)
            return self._final(message, reponse)

        # 3) filet
        if intent and intent != "inconnu":
            return self._final(message, self.intent.repondre(message))

        try:
            self.misunderstood.add(message, meta={"intent": intent, "confiance": info.get("confiance")})
            self.memory.record_unknown(message, meta=str({"intent": intent, "confiance": info.get("confiance")}))
        except Exception:
            pass

        # Dernier secours v1.8 : si Ollama est lancé, Qwen aide à répondre.
        rep_qwen = self._ask_qwen(message, forced=False, show_error=self._show_auto_qwen_errors())
        if rep_qwen:
            return self._final(message, rep_qwen)

        return self._final(message, ("Je n'ai pas tout saisi. Tu peux reformuler, me demander explicitement "
                "« demande a qwen ... », ou m'apprendre la réponse avec : "
                "« si je te dis cette phrase, tu me reponds cette réponse »."))

    def analyser_sens(self, message):
        return self.sens.resumer(self.sens.analyser(message))

    def analyser_comprehension(self, message):
        analyse = self.sens.analyser(message)
        self.comprehension.last_analysis = analyse
        return self.comprehension.describe_last()

    def calculer(self, message):
        rep = self.math.answer(message)
        return rep or "Je n'ai pas reconnu de calcul clair dans cette phrase."

    def conjuguer(self, message):
        rep = self.conjugation.answer(message)
        return rep or "Je n'ai pas reconnu de demande de conjugaison claire. Exemple : conjugue le verbe aimer."


# ════════════════════════════════════════════════════════════════
# DÉMO / CHAT
# ════════════════════════════════════════════════════════════════
def demo():
    h = Hybride(db=":memory:")
    msgs = [
        "Bonjour !",                                   # intention
        "je m'appelle Julien",                         # intention (prénom)
        "le chat noir mange la souris dans le jardin", # sens + savoir
        "que mange le chat noir ?",                    # compréhension contextuelle
        "Alice aime Bob",                              # mémorisation sémantique
        "qui aime Bob ?",                              # question sur un fait retenu
        "combien font 2 + 3 * 4 ?",                    # logique mathématique
        "10% de 250",                                  # pourcentage
        "la souris mange le chat",                     # savoir : étonnant
        "c'est quoi un dragon ?",                      # savoir : définition
        "est-ce qu'un chat est un animal ?",           # savoir : is-a
        "le chevalier protège le royaume",             # savoir : cohérent
        "qui a pris mon livre ?",                      # sens (question)
        "donne le ballon à ton ami",                   # sens (ordre)
        "merci beaucoup !",                            # intention
    ]
    for m in msgs:
        print("Toi >", m)
        print("Bot >", h.repondre(m), "\n")


def chat():
    h = Hybride()
    print("JLQ-Hybride — je comprends l'intention ET le sens. "
          "('sens: <phrase>' pour voir l'analyse, 'exit' pour quitter)\n")
    while True:
        try:
            u = input("Toi > ").strip()
        except (EOFError, KeyboardInterrupt):
            print(); break
        if u.lower() in ("exit", "quit"):
            print("Bot > Au revoir !"); break
        if u.lower().startswith("sens:"):
            print(h.analyser_sens(u[5:].strip()), "\n"); continue
        if u:
            print("Bot >", h.repondre(u), "\n")


if __name__ == "__main__":
    (demo if len(sys.argv) > 1 and sys.argv[1] == "demo" else chat)()
