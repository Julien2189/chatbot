#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Dialogue naturel simple pour JLQ Chatbot Studio.

Ce module gère les petits échanges humains que l'analyse grammaticale seule ne
rend pas bien : nom du bot, amitié, soutien, validation/refus, discussion simple.
Il ne remplace pas un LLM, mais il évite les réponses robotiques du type
"je est" ou "tu n'est" sur les phrases courantes.
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any

try:
    from .fuzzy_intents import FuzzyIntentEngine
    from .general_culture import GeneralCultureEngine
except ImportError:
    from fuzzy_intents import FuzzyIntentEngine
    from general_culture import GeneralCultureEngine

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)
DEFAULT_MEMORY = DATA_DIR / "dialogue_memory.json"


def strip_accents(text: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", text.lower())
        if unicodedata.category(c) != "Mn"
    )


def clean(text: str) -> str:
    """Normalise une phrase pour les regex de dialogue."""
    t = strip_accents(text)
    t = t.replace("'", " ").replace("’", " ")
    t = re.sub(r"[^a-z0-9\s?!.]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def pretty_name(name: str) -> str:
    name = clean(name).split()[0] if name else "JLQ"
    if not name:
        return "JLQ"
    return name[:1].upper() + name[1:]


class DialogueEngine:
    def __init__(self, memory_file: str | Path | None = DEFAULT_MEMORY) -> None:
        self.memory_file = Path(memory_file) if memory_file else None
        self.state: dict[str, Any] = {
            "friendship": False,
            "bot_name": "JLQ",
            "history": [],
            "last_bot_question": None,
            "user_mood": None,
            "user_name": None,
            "bot_kind": "chatbot",
            "last_topic": None,
        }
        self.fuzzy = FuzzyIntentEngine()
        self.culture = GeneralCultureEngine()
        self._load()

    # ---------- mémoire ----------
    def _load(self) -> None:
        if not self.memory_file or not self.memory_file.exists():
            return
        try:
            data = json.loads(self.memory_file.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self.state.update(data)
        except Exception:
            pass

    def _save(self) -> None:
        if not self.memory_file:
            return
        self.memory_file.parent.mkdir(exist_ok=True)
        self.memory_file.write_text(
            json.dumps(self.state, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def remember_turn(self, user_message: str, bot_answer: str) -> None:
        """Mémorise les derniers échanges pour garder le fil de la discussion.

        Cette mémoire reste volontairement courte : elle sert au dialogue naturel
        et aux questions du type « qu'est-ce que je viens de dire ? », pas à
        créer une grosse base de données.
        """
        if not user_message or not bot_answer:
            return
        history = self.state.setdefault("history", [])
        if not isinstance(history, list):
            history = []
            self.state["history"] = history
        history.append({"user": user_message, "bot": bot_answer})
        self.state["history"] = history[-60:]

        user_norm = clean(user_message)
        m_name = self._extract_user_name(user_norm)
        if m_name:
            self.state["user_name"] = m_name
        elif self.state.get("last_bot_question") == "ask_user_name":
            # Si le bot vient de demander le prénom et que l'utilisateur répond
            # juste "Julien", on le mémorise quand même.
            if re.fullmatch(r"[a-z][a-z0-9_-]{1,24}", user_norm) and user_norm not in self._name_stopwords():
                self.state["user_name"] = pretty_name(user_norm)

        bot_norm = clean(bot_answer)
        if "comment t appelles tu" in bot_norm or "comment tu t appelles" in bot_norm or "ton prenom" in bot_norm:
            self.state["last_bot_question"] = "ask_user_name"
        elif "comment ca va" in bot_norm or "et toi" in bot_norm:
            self.state["last_bot_question"] = "wellbeing"
        elif "?" in bot_answer:
            self.state["last_bot_question"] = "other"
        else:
            self.state["last_bot_question"] = None
        self._save()

    def _last_user_message(self) -> str | None:
        history = self.state.get("history") or []
        if not history:
            return None
        return history[-1].get("user")

    def _last_bot_answer(self) -> str | None:
        history = self.state.get("history") or []
        if not history:
            return None
        return history[-1].get("bot")

    # ---------- entrée principale ----------
    def answer(self, message: str) -> str | None:
        norm = clean(message)
        compact = f" {norm} "
        is_question = "?" in message or norm.startswith((
            "est ce que", "es tu", "suis je", "sommes nous", "est on",
            "comment", "qui", "que", "quoi", "pourquoi", "ou", "quand",
        ))

        # 0) Mémoire courte de discussion et réponses de suivi.
        memory_answer = self._answer_memory_question(norm)
        if memory_answer:
            return memory_answer

        wellbeing_answer = self._answer_wellbeing(norm, is_question)
        if wellbeing_answer:
            return wellbeing_answer

        # 1) Dialogue identitaire et apprentissage du prénom utilisateur.
        learned_user_name = self._extract_user_name(norm)
        if learned_user_name:
            self.state["user_name"] = learned_user_name
            self._save()
            return f"Enchanté {learned_user_name} ! Je retiens ton prénom."

        # Si je viens de demander le prénom, une réponse courte comme "Julien" suffit.
        if self.state.get("last_bot_question") == "ask_user_name":
            if re.fullmatch(r"[a-z][a-z0-9_-]{1,24}", norm) and norm not in self._name_stopwords():
                learned_user_name = pretty_name(norm)
                self.state["user_name"] = learned_user_name
                self._save()
                return f"Enchanté {learned_user_name} ! Je retiens ton prénom."

        identity_answer = self._answer_identity(norm, is_question)
        if identity_answer:
            return identity_answer

        knowledge_answer = self._answer_general_knowledge(norm)
        if knowledge_answer:
            return knowledge_answer

        culture_answer = self.culture.answer(message)
        if culture_answer:
            return culture_answer

        if self._is_incomplete_self_sentence(norm):
            return "Tu veux dire : « je suis ... » ? Complète la phrase et je comprendrai mieux."

        # 2) Nom du bot : "tu t'appelles comment ?", "je vais t'appeler Robert".
        learned_name = self._extract_new_bot_name(norm)
        if learned_name:
            self.state["bot_name"] = learned_name
            self._save()
            return f"D'accord 🙂 Tu peux m'appeler {learned_name}."

        if self._asks_bot_name(norm):
            return f"Je m'appelle {self.state.get('bot_name', 'JLQ')} 🙂"

        # 2) Amitié avec le bot. On tolère ami/amie/amis/amies et les fautes simples.
        if self._asks_friendship_with_bot(norm, is_question):
            self.state["friendship"] = True
            self._save()
            return (
                "Oui 🙂 Je peux être ton ami virtuel : je discute avec toi, "
                "je t'aide et je garde le fil de ce que tu me dis."
            )

        if self._declares_bot_is_user_friend(norm):
            self.state["friendship"] = True
            self._save()
            return "Oui 🙂 Je suis ton ami virtuel dans cette discussion."

        if self._declares_user_is_bot_friend(norm):
            self.state["friendship"] = True
            self._save()
            return "Oui 🙂 Tu es mon ami dans cette discussion."

        if re.search(r"\bc est mon ami(?:e|s|es)?\b|\bc est mon pote\b", norm) and is_question:
            return (
                "Si tu parles de moi : oui, je peux être ton ami virtuel 🙂 "
                "Si tu parles d'une personne précise, dis-moi son prénom, par exemple : Bob est mon ami."
            )

        fuzzy_answer = self._answer_fuzzy_intent(message)
        if fuzzy_answer:
            return fuzzy_answer

        # 3) Affection : réponse saine, simple.
        if re.search(r"\btu m aimes\b|\best ce que tu m aimes\b|\btu m adore\b", norm):
            return (
                "Je n'ai pas de sentiments humains, mais je peux être là pour toi, "
                "te répondre gentiment et t'aider à avancer."
            )

        # 4) Petites conversations simples.
        if any(x in compact for x in (
            " je suis perdu ", " je comprend pas ", " je ne comprends pas ",
            " je bloque ", " je suis bloque ", " je suis perdu n ",
        )):
            return (
                "Pas de souci, on reprend doucement. Dis-moi juste ce que tu ne comprends pas, "
                "et je te l'explique étape par étape."
            )

        if any(x in compact for x in (" je suis triste ", " je vais mal ", " je suis pas bien ", " moral bas ")):
            return "Je suis désolé que tu te sentes comme ça. On peut discuter tranquillement, je reste avec toi."

        if any(x in compact for x in (" je suis content ", " je suis heureux ", " trop bien ", " super ")):
            return "Trop bien 🙂 Content pour toi ! Raconte-moi ce qui s'est passé."

        if re.search(r"\btu comprends\b|\best ce que tu comprends\b", norm):
            return (
                "Oui, je fais de mon mieux : je repère le sujet, le verbe, l'objet, "
                "les questions, et je peux retenir des faits simples."
            )

        if re.search(r"\bparle avec moi\b|\bdiscutons\b|\bon discute\b|\bje veux discuter\b", norm):
            return (
                "Avec plaisir. On peut discuter simplement : parle-moi de ton projet, "
                "de ta journée ou d'une idée que tu veux améliorer."
            )

        if re.search(r"\braconte moi quelque chose\b|\bdis moi quelque chose\b", norm):
            return (
                "Petit fait sympa : un chatbot à règles peut déjà sembler intelligent "
                "s'il comprend bien les intentions, les verbes et le contexte."
            )

        # 5) Réponses courtes quand l'utilisateur valide/refuse.
        if norm in {"ok", "okay", "d accord", "dac", "oui", "ouais", "merci", "merci beaucoup"}:
            return "Avec plaisir 🙂"
        if norm in {"non", "nan", "pas vraiment"}:
            return "D'accord, je prends note. Dis-moi ce que tu veux changer."

        return None


    # ---------- reconnaissance floue v1.6 ----------
    def _answer_fuzzy_intent(self, message: str) -> str | None:
        """Réponses de secours quand la phrase est proche d'une intention connue.

        Exemples gérés : « tu t apel koment », « tes qui »,
        « qu es que tu peux fair », « je compren pa ».
        Les exemples sont dans data/intents.json.
        """
        match = self.fuzzy.match(message)
        if not match:
            return None

        bot_name = self.state.get("bot_name", "JLQ")
        user_name = self.state.get("user_name")
        name_part = f" Et toi, tu t'appelles {user_name} 🙂" if user_name else " Et toi, comment t'appelles-tu ?"

        if match.name == "ask_identity":
            return f"Je suis {bot_name}, ton chatbot local. Je peux discuter, retenir des infos simples et t'aider.{name_part}"

        if match.name == "ask_bot_name":
            return f"Je m'appelle {bot_name} 🙂"

        if match.name == "ask_capabilities":
            return (
                "Je peux discuter simplement, retenir ton prénom, garder une mémoire courte, "
                "faire des calculs, conjuguer des verbes, comprendre des faits simples et apprendre des réponses."
            )

        if match.name == "ask_conjugation_capacity":
            return "Oui 🙂 Je connais des bases de conjugaison. Essaie : « conjugue aimer », « conjugue être au futur »."

        if match.name == "ask_math_capacity":
            return "Oui 🙂 Je peux faire des calculs simples : 2+3, 10% de 250, moyenne de 12 14 16, comparaisons."

        if match.name == "ask_memory":
            return (
                "Oui, j'ai une petite mémoire : prénom, nom que tu me donnes, derniers échanges "
                "et quelques faits simples. Ce n'est pas encore une mémoire de grand LLM, mais ça progresse."
            )

        if match.name == "ask_learning":
            return (
                "Oui 🙂 Tu peux m'apprendre avec : « si je te dis X, tu me reponds Y ». "
                "Tu peux aussi enrichir data/intents.json pour ajouter du vocabulaire."
            )

        if match.name == "confused_user":
            return "Pas de souci, on reprend doucement. Dis-moi la phrase ou le point qui bloque, et je t'explique simplement."

        if match.name == "want_discussion":
            return "Avec plaisir 🙂 On peut discuter de ton projet, de code, d'une idée, ou juste papoter tranquillement."

        if match.name == "topic_politics":
            return "Je peux parler de politique en général, mais je ne suis pas connecté à l'actualité. Pour du récent, il faut vérifier une source fiable."

        if match.name == "topic_code":
            return "Oui 🙂 Je peux parler de code : Python, JavaScript, TypeScript, Angular, HTML/CSS, bugs et logique de projet."

        if match.name in {"topic_country", "topic_world", "topic_earth", "topic_universe", "topic_religion"}:
            culture_answer = self.culture.answer(message)
            if culture_answer:
                return culture_answer
            return "Oui 🙂 Je peux t'expliquer ce sujet simplement. Pose-moi une question comme : « c'est quoi la Terre ? » ou « c'est quoi une religion ? »."

        return None

    # ---------- identité / prénom / connaissances générales ----------
    def _name_stopwords(self) -> set[str]:
        return {
            "pas", "un", "une", "le", "la", "les", "comment", "quoi", "qui",
            "bot", "chatbot", "robot", "ami", "amie", "amis", "amies", "oui", "non",
            "ca", "va", "bien", "merci",
        }

    def _extract_user_name(self, norm: str) -> str | None:
        patterns = [
            r"\bje m appelle\s+([a-z0-9_-]+)\b",
            r"\bje m appellee\s+([a-z0-9_-]+)\b",
            r"\bje m appel\s+([a-z0-9_-]+)\b",
            r"\bje m appele\s+([a-z0-9_-]+)\b",
            r"\bje m apelle\s+([a-z0-9_-]+)\b",
            r"\bje m apele\s+([a-z0-9_-]+)\b",
            r"\bje mapelle\s+([a-z0-9_-]+)\b",
            r"\bje mapele\s+([a-z0-9_-]+)\b",
            r"\bje mappelle\s+([a-z0-9_-]+)\b",
            r"\bje mappel\s+([a-z0-9_-]+)\b",
            r"\bje me appelle\s+([a-z0-9_-]+)\b",
            r"\bje me nomme\s+([a-z0-9_-]+)\b",
            r"\bmoi c est\s+([a-z0-9_-]+)\b",
            r"\bmoi c\s+([a-z0-9_-]+)\b",
            r"\bmoi ses\s+([a-z0-9_-]+)\b",
            r"\bmoi c moi\s+([a-z0-9_-]+)\b",
            r"\bmon prenom est\s+([a-z0-9_-]+)\b",
            r"\bmon prenon est\s+([a-z0-9_-]+)\b",
            r"\bmon nom est\s+([a-z0-9_-]+)\b",
            r"\bappelle moi\s+([a-z0-9_-]+)\b",
            r"\bappel moi\s+([a-z0-9_-]+)\b",
        ]
        for pat in patterns:
            m = re.search(pat, norm)
            if not m:
                continue
            name = m.group(1).strip()
            if name and name not in self._name_stopwords():
                return pretty_name(name)
        return None

    def _answer_identity(self, norm: str, is_question: bool) -> str | None:
        bot_name = self.state.get("bot_name", "JLQ")
        user_name = self.state.get("user_name")

        # Questions directes : qui es-tu, tu es quoi, es-tu un bot ?
        if re.search(r"\b(qui es tu|qui tu es|tu es qui|t es qui|qui est tu)\b", norm):
            if user_name:
                return f"Je suis {bot_name}, ton chatbot local. Et toi, tu t'appelles {user_name} 🙂"
            return f"Je suis {bot_name}, un chatbot local créé pour discuter simplement avec toi. Et toi, comment t'appelles-tu ?"

        if re.search(r"\b(tu es quoi|t es quoi|c est quoi toi|tu fais quoi ici)\b", norm):
            return f"Je suis {bot_name}, un chatbot local avec mémoire, maths simples, conjugaison et dialogue."

        if is_question and re.search(r"\b(es tu|est ce que tu es|tu es)\s+(un |une )?(bot|robot|chatbot|assistant)\b", norm):
            return f"Oui 🙂 Je suis {bot_name}, un chatbot local. Je ne suis pas humain, mais je peux discuter et t'aider."

        # Déclarations : tu es un chatbot / tu es un bot.
        if re.search(r"\btu es (un |une )?(bot|robot|chatbot|assistant)\b", norm):
            kind = "chatbot"
            if "robot" in norm:
                kind = "robot conversationnel"
            elif "assistant" in norm:
                kind = "assistant"
            self.state["bot_kind"] = kind
            self._save()
            return f"Oui, je suis ton {kind} local. Je peux discuter avec toi et retenir des infos simples."

        return None

    def _answer_general_knowledge(self, norm: str) -> str | None:
        # Questions de capacité : "tu connais X" ne doit pas être traité comme
        # une demande de conjugaison ou comme une phrase au hasard.
        if re.search(r"\b(tu connais|connais tu|est ce que tu connais)\b", norm):
            if "conjugaison" in norm:
                return "Oui 🙂 Je connais des bases de conjugaison. Par exemple : « conjugue le verbe aimer » ou « conjugue être au futur »."
            if "politique" in norm:
                return "Je peux parler de politique de façon générale, mais je ne suis pas connecté à l'actualité. Pour des infos récentes, il faudra vérifier avec une source fiable."
            if "math" in norm or "mathematique" in norm:
                return "Oui 🙂 Je peux faire des calculs simples, des pourcentages, des moyennes et quelques comparaisons."
            if "python" in norm or "javascript" in norm or "angular" in norm or "code" in norm:
                return "Oui 🙂 Je peux discuter de programmation et t'aider sur des notions simples de code."
            if any(x in norm for x in ("pays", "monde", "terre", "univers", "espace", "religion", "dieu", "islam", "christianisme", "judaisme", "bouddhisme", "hindouisme")):
                culture_answer = self.culture.answer(norm)
                if culture_answer:
                    return culture_answer
            m = re.search(r"\b(?:tu connais|connais tu|est ce que tu connais)\s+(?:la |le |les |un |une |des |du |de )?(.+)$", norm)
            sujet = (m.group(1).strip(" ?!.") if m else "ça")
            return f"J'en connais peut-être un peu sur « {sujet} ». Pose-moi une question simple et je vais essayer."
        return None

    def _is_incomplete_self_sentence(self, norm: str) -> bool:
        return norm in {"je suis", "moi je suis", "je suis un", "je suis une", "je suis le", "je suis la"}

    # ---------- mémoire courte + suivi de discussion ----------
    def _answer_memory_question(self, norm: str) -> str | None:
        history = self.state.get("history") or []

        if re.search(r"\b(qu est ce que je viens de dire|j ai dit quoi|ma derniere phrase|tu te souviens de ma derniere phrase)\b", norm):
            last = self._last_user_message()
            if last:
                return f"Oui 🙂 Tu viens de dire : « {last} »."
            return "Je n'ai pas encore de phrase précédente en mémoire."

        if re.search(r"\b(tu te souviens de moi|tu te rappelles de moi)\b", norm):
            name = self.state.get("user_name")
            bot_name = self.state.get("bot_name", "JLQ")
            if name:
                return f"Oui 🙂 Tu t'appelles {name}, et tu m'appelles {bot_name}."
            return f"Je me souviens surtout de notre échange en cours, et de mon nom : {bot_name}."

        if re.search(r"\b(resume notre discussion|resume la discussion|de quoi on parlait|de quoi on parle|notre conversation)\b", norm):
            if not history:
                return "On vient juste de commencer, je n'ai pas encore grand-chose à résumer."
            recent = history[-4:]
            morceaux = [f"tu as dit « {item.get('user', '')} »" for item in recent if item.get("user")]
            if not morceaux:
                return "Je n'ai pas encore assez d'éléments pour résumer."
            intro = f"Pour l'instant, je retiens que {', puis '.join(morceaux)}."
            if self.state.get("friendship"):
                intro += " Et on a aussi parlé du fait que je peux être ton ami virtuel."
            return intro

        return None

    def _answer_wellbeing(self, norm: str, is_question: bool) -> str | None:
        """Gère le vrai échange « ça va / et toi » sans boucle.

        Avant, « ça va et toi » pouvait tomber dans l'intention ca_va et le bot
        redemandait « Et toi ? ». Ici on comprend que l'utilisateur a déjà
        répondu puis a retourné la question.
        """
        has_et_toi = bool(re.search(r"\b(et toi|et vous|toi aussi)\b", norm))
        says_ok = bool(re.search(
            r"\b(ca va|je vais bien|je vais tres bien|tout va bien|bien|super|nickel|tranquille|impeccable)\b",
            norm,
        ))

        if says_ok and has_et_toi:
            self.state["user_mood"] = "bien"
            self.state["last_bot_question"] = None
            self._save()
            return "Moi aussi ça va bien, merci de demander 🙂"

        if has_et_toi and norm in {"et toi", "et vous", "toi aussi"}:
            self.state["last_bot_question"] = None
            self._save()
            return "Moi ça va bien, merci 🙂"

        if says_ok and not is_question and self.state.get("last_bot_question") == "wellbeing":
            self.state["user_mood"] = "bien"
            self.state["last_bot_question"] = None
            self._save()
            return "Content de l'entendre 🙂"

        if re.search(r"\b(comment ca va|comment vas tu|comment tu vas|tu vas bien)\b", norm):
            self.state["last_bot_question"] = "wellbeing"
            self._save()
            return "Ça va bien, merci 🙂 Et toi ?"

        return None

    # ---------- nom du bot ----------
    def _asks_bot_name(self, norm: str) -> bool:
        patterns = [
            r"\btu t appelles comment\b",
            r"\btu t appelle comment\b",
            r"\btu t appel comment\b",
            r"\btu t appeles comment\b",
            r"\bcomment tu t appelles\b",
            r"\bcomment tu t appelle\b",
            r"\bcomment tu t appel\b",
            r"\bcomment t appelles tu\b",
            r"\bcomment t appelle tu\b",
            r"\bquel est ton nom\b",
            r"\bc est quoi ton nom\b",
            r"\bton nom c est quoi\b",
            r"\btu as un nom\b",
        ]
        return any(re.search(p, norm) for p in patterns)

    def _extract_new_bot_name(self, norm: str) -> str | None:
        patterns = [
            r"\bje vais t appeler\s+([a-z0-9_-]+)\b",
            r"\bje vais t appelle\s+([a-z0-9_-]+)\b",
            r"\bje veux t appeler\s+([a-z0-9_-]+)\b",
            r"\bje veu t appeler\s+([a-z0-9_-]+)\b",
            r"\bj aimerais t appeler\s+([a-z0-9_-]+)\b",
            r"\bje vais t apeller\s+([a-z0-9_-]+)\b",
            r"\bje vais t apelle\s+([a-z0-9_-]+)\b",
            r"\bje t appellerai\s+([a-z0-9_-]+)\b",
            r"\bje t appelerai\s+([a-z0-9_-]+)\b",
            r"\bje t appelle\s+([a-z0-9_-]+)\b",
            r"\bje t appel\s+([a-z0-9_-]+)\b",
            r"\bappelle toi\s+([a-z0-9_-]+)\b",
            r"\bappel toi\s+([a-z0-9_-]+)\b",
            r"\bton nom est\s+([a-z0-9_-]+)\b",
            r"\bton prenom est\s+([a-z0-9_-]+)\b",
            r"\btu t appelleras\s+([a-z0-9_-]+)\b",
            r"\btu t appellera\s+([a-z0-9_-]+)\b",
            r"\btu t appeleras\s+([a-z0-9_-]+)\b",
            r"\btu t appelera\s+([a-z0-9_-]+)\b",
            r"\btu t appelles\s+([a-z0-9_-]+)\b",
            r"\btu t appelle\s+([a-z0-9_-]+)\b",
        ]
        stop = {"comment", "quoi", "qui", "quel", "quelle", "ami", "amie", "amis", "amies"}
        for pat in patterns:
            m = re.search(pat, norm)
            if not m:
                continue
            name = m.group(1).strip()
            if name and name not in stop:
                return pretty_name(name)
        return None

    # ---------- amitié ----------
    def _friend_word(self) -> str:
        return r"ami(?:e|s|es)?|pote(?:s)?|copain|copine"

    def _asks_friendship_with_bot(self, norm: str, is_question: bool) -> bool:
        if not is_question:
            return False
        fw = self._friend_word()
        patterns = [
            rf"\btu es mon (?:{fw})\b",
            rf"\bes tu mon (?:{fw})\b",
            rf"\best ce que tu es mon (?:{fw})\b",
            rf"\bon est (?:ami|amis|amies|potes)\b",
            rf"\bsommes nous (?:ami|amis|amies|potes)\b",
            rf"\bsuis je ton (?:{fw})\b",
            rf"\best ce que je suis ton (?:{fw})\b",
        ]
        return any(re.search(p, norm) for p in patterns)

    def _declares_bot_is_user_friend(self, norm: str) -> bool:
        fw = self._friend_word()
        patterns = [
            rf"\btu es mon (?:{fw})\b",
            rf"\btu es un (?:{fw})\b",
            rf"\btu es une (?:{fw})\b",
            rf"\bon est (?:ami|amis|amies|potes)\b",
        ]
        return any(re.search(p, norm) for p in patterns)

    def _declares_user_is_bot_friend(self, norm: str) -> bool:
        fw = self._friend_word()
        patterns = [
            rf"\bje suis ton (?:{fw})\b",
            rf"\bje suis un (?:{fw}) pour toi\b",
            rf"\bje suis une (?:{fw}) pour toi\b",
        ]
        return any(re.search(p, norm) for p in patterns)
