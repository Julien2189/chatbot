#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
════════════════════════════════════════════════════════════════════
  JLQ-Chatbot FR — compréhension robuste du français (Python pur)
════════════════════════════════════════════════════════════════════

Objectif : COMPRENDRE le français correctement, même avec fautes de
frappe, élisions, synonymes, négations et reformulations.

Pipeline de compréhension (NLU) :
  1. Normalisation   minuscule, accents, élisions (j'/qu'/c'…), ponctuation
  2. Lemmatisation   vas/vais/va → aller ; es/est/suis → être ; etc.
  3. Synonymes       bonjour≈salut≈coucou ; content≈heureux≈ravi ; …
  4. Correction      distance de Levenshtein → tolère « bonjur », « mercii »
  5. Négation        « ne … pas », « jamais », « non » inversent le sens
  6. Intentions      score pondéré (phrases > mots) → meilleure intention
  7. Entités         prénom, sujet d'une définition, humeur

Aucune dépendance : tourne sur n'importe quel Python 3. Mémoire en
SQLite (prénom, paires apprises, définitions) → persistance entre
sessions. Extensible : ajoute des déclencheurs/réponses dans INTENTIONS
ou apprends à la volée « apprends: message => réponse ».

Usage :
  python jlq_chatbot_fr.py            # discussion
  python jlq_chatbot_fr.py test       # bat­terie de compréhension
"""

import os
import re
from pathlib import Path
import sys
import random
import sqlite3
import unicodedata
from datetime import datetime

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)
DB = str(DATA_DIR / "jlq_chatbot_fr.db")


# ════════════════════════════════════════════════════════════════
# 1. NORMALISATION DU FRANÇAIS
# ════════════════════════════════════════════════════════════════
ELISIONS = {
    "j": "je", "t": "tu", "s": "se", "m": "me", "l": "le", "d": "de",
    "n": "ne", "c": "ce", "qu": "que", "jusqu": "jusque", "puisqu": "puisque",
    "lorsqu": "lorsque", "quelqu": "quelque",
}


def sans_accents(s):
    return "".join(c for c in unicodedata.normalize("NFD", s)
                   if unicodedata.category(c) != "Mn")


def normaliser(texte):
    """Minuscule, accents retirés, élisions développées, abréviations, ponctuation."""
    t = sans_accents(texte.lower())
    # développe les élisions : "c'est" -> "ce est", "j'aime" -> "je aime"
    t = re.sub(r"\b([a-z]{1,6})['’]",
               lambda m: ELISIONS.get(m.group(1), m.group(1)) + " ", t)
    t = re.sub(r"[^\w\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    # abréviations SMS (mono ou multi-mots)
    t = re.sub(r"\b\w+\b", lambda m: ABBREV.get(m.group(0), m.group(0)), t)
    return re.sub(r"\s+", " ", t).strip()


ABBREV = {
    "cmt": "comment", "bcp": "beaucoup", "pk": "pourquoi", "pq": "pourquoi",
    "bjr": "bonjour", "slt": "salut", "dsl": "desole", "auj": "aujourdhui",
    "ajd": "aujourdhui", "chuis": "je suis", "jsuis": "je suis",
    "wsh": "salut", "tkt": "ne inquiete", "stp": "s il te plait",
    "qd": "quand", "tjs": "toujours", "tjrs": "toujours",
}


# ---- lemmatisation légère : formes fléchies → forme de base ----
LEMMES = {}
def _lem(base, formes):
    for f in formes.split():
        LEMMES[f] = base

_lem("etre", "suis es est sommes etes sont etais etait serai sera etre")
_lem("avoir", "ai as a avons avez ont avais avait aurai aura avoir")
_lem("aller", "vais vas va allons allez vont allais allait irai ira aller")
_lem("faire", "fais fait faisons faites font faisait ferai fera faire")
_lem("pouvoir", "peux peut pouvons pouvez peuvent pouvait pourrai pouvoir")
_lem("savoir", "sais sait savons savez savent savait saurai savoir")
_lem("vouloir", "veux veut voulons voulez veulent voulait voudrai vouloir")
_lem("appeler", "appelle appelles appelons appelez appellent appeler appele")
_lem("aimer", "aime aimes aimons aimez aiment aimais aimer adore adores adorer")
_lem("comprendre", "comprends comprend comprenons comprenez comprennent comprendre")
_lem("parler", "parle parles parlons parlez parlent parler")
_lem("aider", "aide aides aidons aidez aident aider")
_lem("creer", "cree crees creer creee creees construit")
_lem("construire", "construis construire construisent")
_lem("programmer", "programme programmes programmer programment")
_lem("servir", "sers sert servons servez servent servir")
_lem("presenter", "presente presentes presenter presentez")
_lem("rire", "ris rit rions riez rient rire marrer")
_lem("pleuvoir", "pleut pleuvoir pleuvait")
_lem("sentir", "sens sent sentons sentez sentent sentir")
_lem("excuser", "excuse excuses excuser excusez pardon pardonne")
_lem("marcher", "marche marches marcher marchez marchent")
_lem("repeter", "repete repetes repeter redis redit")


def lemmatiser(tok):
    if tok in LEMMES:
        return LEMMES[tok]
    # pluriels / adjectifs simples
    if len(tok) > 4 and tok.endswith("s"):
        return tok[:-1]
    return tok


# ---- synonymes : mot → classe canonique ----
SYNONYMES = {}
def _syn(canon, mots):
    for m in mots.split():
        SYNONYMES[m] = canon

_syn("bonjour", "bonjour salut coucou hello hey yo cc bonsoir rebonjour re")
_syn("aurevoir", "aurevoir adieu ciao bye tchao")
_syn("merci", "merci thanks thx merciii mercii")
_syn("oui", "oui ouais ouaip yep ok okay daccord")
_syn("non", "non nan nope")
_syn("content", "content heureux ravi joyeux motive enchante")
_syn("triste", "triste deprime malheureux morose cafard")
_syn("fatigue", "fatigue creve epuise claque naze")
_syn("blague", "blague blagues humour marrant drole rigolo")
_syn("aide", "secours assistance")
_syn("bete", "bete stupide idiot imbecile debile con nul")


def canon(tok):
    return SYNONYMES.get(tok, tok)


# ---- distance de Levenshtein (tolérance aux fautes) ----
def levenshtein(a, b):
    if a == b:
        return 0
    if abs(len(a) - len(b)) > 2:
        return 3
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def proche(tok, cible):
    """tok ≈ cible en tolérant les fautes (seulement pour les mots ≥ 6 lettres,
    afin d'éviter de confondre des mots courts distincts comme aimer/aider)."""
    if tok == cible:
        return True
    n = min(len(tok), len(cible))
    if n < 6:
        return False
    seuil = 2 if n >= 9 else 1
    return levenshtein(tok, cible) <= seuil


def tokens_sens(texte):
    """Tokens normalisés → lemmatisés → canonisés (synonymes)."""
    return [canon(lemmatiser(t)) for t in normaliser(texte).split()]


# ════════════════════════════════════════════════════════════════
# 2. INTENTIONS — règles = ensembles de mots CANONIQUES (lemme+synonyme)
#    Une règle matche si tous ses mots sont présents (tolérance fautes).
#    Score = 2·taille de la règle (+1 si ≥3 mots) → les règles précises priment.
# ════════════════════════════════════════════════════════════════
def S(*mots):
    return set(mots)


INTENTIONS = {
    "salutation": {"regles": [S("bonjour")],
        "reponses": ["Bonjour ! Comment puis-je t'aider ?",
                     "Salut ! Comment ça va ?", "Coucou ! Ravi de te parler."]},
    "ca_va": {"regles": [S("ca", "aller"), S("comment", "aller"),
                         S("aller", "bien"), S("forme"), S("ca", "rouler"),
                         S("comment", "sentir")],
        "reponses": ["Je vais très bien, merci ! Et toi ?",
                     "Tout roule de mon côté ! Et toi, comment ça va ?",
                     "Ça va super, merci de demander ! Et toi ?"]},
    "et_toi": {"regles": [S("et", "toi")],
        "reponses": ["Moi ça va très bien, merci !",
                     "Tout va bien pour moi, c'est gentil de demander !"]},
    "aurevoir": {"regles": [S("aurevoir"), S("revoir"), S("a", "bientot"),
                            S("a", "plus"), S("bonne", "nuit"),
                            S("bonne", "soiree")],
        "reponses": ["Au revoir !", "À bientôt !", "Bonne journée à toi !",
                     "À la prochaine !"]},
    "remerciement": {"regles": [S("merci")],
        "reponses": ["Avec plaisir !", "De rien !", "Je t'en prie.",
                     "C'est tout naturel !"]},
    "identite": {"regles": [S("qui", "etre", "tu"), S("comment", "appeler", "tu"),
                            S("ton", "nom"), S("presenter"), S("tu", "etre", "quoi")],
        "reponses": ["Je suis JLQ, un assistant conversationnel français.",
                     "Moi c'est JLQ, ton chatbot. Et toi, comment t'appelles-tu ?",
                     "Je m'appelle JLQ, je suis là pour discuter avec toi."]},
    "createur": {"regles": [S("qui", "creer"), S("qui", "construire"),
                            S("qui", "programmer"), S("ton", "createur"),
                            S("qui", "faire", "tu")],
        "reponses": ["J'ai été créé par Julien, sous la marque JLQ.",
                     "C'est Julien qui m'a programmé !"]},
    "capacites": {"regles": [S("tu", "pouvoir", "faire"), S("pouvoir", "faire"),
                             S("savoir", "faire"), S("servir"),
                             S("tes", "capacite"), S("a", "quoi", "servir")],
        "reponses": ["Je comprends le français et je discute avec toi : "
                     "salutations, questions, humeur, définitions… et j'apprends "
                     "de nouvelles réponses.",
                     "Je peux bavarder, répondre à tes questions et retenir ton "
                     "prénom. Parle-moi naturellement !"]},
    "age": {"regles": [S("quel", "age"), S("ton", "age"), S("age", "tu")],
        "reponses": ["Je n'ai pas d'âge, je suis un programme — mais je suis "
                     "tout neuf !",
                     "L'âge n'a pas de sens pour moi, je vis dans le présent !"]},
    "langue": {"regles": [S("parler", "francais"), S("comprendre", "francais"),
                          S("parler", "langue")],
        "reponses": ["Oui, je parle et je comprends le français !",
                     "Le français est ma langue, on peut discuter tranquillement."]},
    "meteo": {"regles": [S("temps"), S("meteo"), S("beau"), S("pleuvoir"),
                         S("chaud"), S("froid")],
        "reponses": ["Je n'ai pas accès à la météo, mais j'espère qu'il fait "
                     "beau chez toi !",
                     "Je ne vois pas le ciel d'ici — raconte-moi le temps qu'il "
                     "fait !"]},
    "heure": {"regles": [S("heure")], "reponses": [None]},
    "date": {"regles": [S("quel", "jour"), S("jour", "on"), S("date"),
                        S("aujourdhui")], "reponses": [None]},
    "blague": {"regles": [S("blague"), S("rire")],
        "reponses": ["Pourquoi les développeurs confondent Halloween et Noël ? "
                     "Parce que OCT 31 = DEC 25 !",
                     "Quel est le comble pour un électricien ? Ne pas être au "
                     "courant !",
                     "Pourquoi le code est triste ? Parce qu'il a trop de bugs !"]},
    "aide": {"regles": [S("aide"), S("aider"), S("secours")],
        "reponses": ["Bien sûr, explique-moi ce qu'il te faut.",
                     "Avec plaisir, dis-moi tout ce dont tu as besoin."]},
    "compliment": {"regles": [S("tu", "gentil"), S("tu", "sympa"),
                              S("tu", "cool"), S("tu", "genial"),
                              S("tu", "intelligent"), S("bravo")],
        "reponses": ["Merci beaucoup, c'est gentil !",
                     "Ça me fait plaisir, merci !"]},
    "insulte": {"regles": [S("bete"), S("tais", "toi"), S("nul")],
        "reponses": ["Je fais de mon mieux — dis-moi comment m'améliorer.",
                     "Désolé si je t'ai déçu. Reformule, je vais essayer mieux."]},
    "humeur_pos": {"regles": [S("content")],
        "reponses": ["C'est une excellente nouvelle !",
                     "Super, ça fait plaisir à entendre !",
                     "Génial ! Profite bien de cette bonne humeur."]},
    "humeur_neg": {"regles": [S("triste")],
        "reponses": ["Je suis désolé de lire ça. Tu veux m'en parler ?",
                     "Courage. Je suis là si tu veux en discuter.",
                     "Ce n'est pas facile… n'hésite pas à en parler autour de toi."]},
    "fatigue": {"regles": [S("fatigue"), S("sommeil")],
        "reponses": ["Repose-toi bien, tu le mérites.",
                     "Une bonne pause fait du bien — prends soin de toi."]},
    "affirmation": {"regles": [S("oui"), S("bien", "sur"), S("ca", "marcher")],
        "reponses": ["Parfait !", "Très bien !", "Super, on continue !"]},
    "excuse": {"regles": [S("excuser"), S("desole")],
        "reponses": ["Pas de souci !", "Ce n'est rien, ne t'inquiète pas.",
                     "Aucun problème, on continue !"]},
    "repeter": {"regles": [S("repeter"), S("hein"), S("comprends", "pas")],
        "reponses": [None]},
    "negation": {"regles": [S("non"), S("pas", "tout")],
        "reponses": ["D'accord, pas de problème.", "Compris, on fait autrement."]},
    "amour": {"regles": [],   # géré par regex (voir comprendre)
        "reponses": ["C'est adorable, merci ! J'aime bien discuter avec toi aussi.",
                     "Trop gentil ! Ça me touche."]},
    "passetemps": {"regles": [S("faire", "tu"), S("passe", "temps"),
                              S("aimer", "quoi")],
        "reponses": ["J'adore discuter et apprendre de nouveaux mots avec toi !",
                     "Mon passe-temps, c'est comprendre le français et papoter !"]},
}


# ════════════════════════════════════════════════════════════════
# 3. MÉMOIRE (SQLite)
# ════════════════════════════════════════════════════════════════
class Memoire:
    def __init__(self, path=DB):
        self.cx = sqlite3.connect(path)
        self.cx.executescript("""
        CREATE TABLE IF NOT EXISTS faits(cle TEXT PRIMARY KEY, valeur TEXT);
        CREATE TABLE IF NOT EXISTS appris(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            motif TEXT UNIQUE, reponse TEXT);
        CREATE TABLE IF NOT EXISTS definitions(mot TEXT PRIMARY KEY, def TEXT);
        CREATE TABLE IF NOT EXISTS journal(role TEXT, texte TEXT, maj TEXT);
        """)
        self.cx.commit()

    def noter(self, c, v):
        self.cx.execute("INSERT INTO faits(cle,valeur) VALUES(?,?) "
                        "ON CONFLICT(cle) DO UPDATE SET valeur=excluded.valeur",
                        (c, v)); self.cx.commit()

    def lire(self, c):
        r = self.cx.execute("SELECT valeur FROM faits WHERE cle=?", (c,)).fetchone()
        return r[0] if r else None

    def apprendre_paire(self, motif, reponse):
        self.cx.execute("INSERT INTO appris(motif,reponse) VALUES(?,?) "
                        "ON CONFLICT(motif) DO UPDATE SET reponse=excluded.reponse",
                        (normaliser(motif), reponse)); self.cx.commit()

    def paires(self):
        return self.cx.execute("SELECT motif,reponse FROM appris").fetchall()

    def def_mot(self, mot, d):
        self.cx.execute("INSERT INTO definitions(mot,def) VALUES(?,?) "
                        "ON CONFLICT(mot) DO UPDATE SET def=excluded.def",
                        (mot, d)); self.cx.commit()

    def lire_def(self, mot):
        r = self.cx.execute("SELECT def FROM definitions WHERE mot=?",
                            (mot,)).fetchone()
        return r[0] if r else None

    def journaliser(self, role, texte):
        self.cx.execute("INSERT INTO journal(role,texte,maj) VALUES(?,?,?)",
                        (role, texte, datetime.now().isoformat(timespec="seconds")))
        self.cx.commit()


# ════════════════════════════════════════════════════════════════
# 4. COMPRÉHENSION
# ════════════════════════════════════════════════════════════════
class Comprehension:
    def __init__(self, mem):
        self.mem = mem

    def _score_intention(self, cset):
        scores = {}
        for intent, d in INTENTIONS.items():
            best = 0
            for regle in d.get("regles", []):
                if all(any(proche(c, w) for c in cset) for w in regle):
                    s = 2 * len(regle) + (1 if len(regle) >= 3 else 0)
                    best = max(best, s)
            if best:
                scores[intent] = best
        return scores

    def comprendre(self, texte):
        norm = normaliser(texte)
        cset = set(tokens_sens(texte))            # mots canoniques (lemme+syn)
        toks_bruts = norm.split()

        negation = (any(t in ("ne", "pas", "jamais", "aucun", "rien", "non")
                        for t in toks_bruts) and "pas du tout" not in norm)

        # prénom : « je m'appelle X » → norm "je me appelle X"
        prenom = None
        m = re.search(r"\b(?:je me appelle|je m appelle|je m appel|je m appele|"
                      r"moi ce est|moi c est|mon nom est|mon prenom est|on me appelle|"
                      r"je me nomme|appelle moi|appel moi)\s+([a-z]+)", norm)
        if m and m.group(1) not in ("pas", "un", "une", "le", "la", "comment"):
            prenom = m.group(1).capitalize()

        # amour : « je t'aime / je t'adore » → norm "je tu aime/adore/aimer"
        amour = bool(re.search(r"\bje (?:tu|te) (?:aime|adore|aimer)", norm))

        # définition : « c'est quoi X », « qu'est-ce que X », « X ça veut dire quoi »
        sujet = None
        m = re.search(r"(?:ce est quoi|que est ce que|que est ce que ce est|"
                      r"ca veut dire quoi|definition de|explique moi|"
                      r"que signifie|que veut dire|ca sert a quoi)\s+"
                      r"(?:un |une |le |la |les |de |du |des |ce |ca )?([a-z]+)",
                      norm)
        if m and m.group(1) not in ("tu", "il", "elle", "ca", "ce"):
            sujet = m.group(1)

        scores = self._score_intention(cset)
        intent = max(scores, key=scores.get) if scores else None
        confiance = scores.get(intent, 0)

        # priorités structurelles (les regex l'emportent)
        if prenom:
            intent, confiance = "presentation", 10
        elif amour:
            intent, confiance = "amour", 10
        elif sujet and (intent is None or confiance < 6):
            intent, confiance = "definition", 6

        return {"intent": intent, "confiance": confiance, "prenom": prenom,
                "sujet": sujet, "negation": negation, "norm": norm,
                "question": "?" in texte}


# ════════════════════════════════════════════════════════════════
# 5. CHATBOT
# ════════════════════════════════════════════════════════════════
class Chatbot:
    def __init__(self, db=DB):
        self.mem = Memoire(db)
        self.nlu = Comprehension(self.mem)
        self.prenom = self.mem.lire("prenom")
        self.dernier = None
        self.derniere_reponse = None
        self.defs = {
            "python": "un langage de programmation simple et puissant",
            "transformer": "un réseau de neurones fondé sur le mécanisme d'attention",
            "chatbot": "un programme qui dialogue en langage naturel",
            "ia": "l'intelligence artificielle, des programmes qui imitent le raisonnement",
            "ordinateur": "une machine qui exécute des programmes",
            "internet": "le réseau mondial qui relie les ordinateurs",
        }

    def _rep(self, intent):
        return random.choice(INTENTIONS[intent]["reponses"])

    def _paire_apprise(self, norm):
        """Cherche une réponse apprise dont le motif ressemble au message."""
        best, meilleur = None, 0.0
        toks = set(norm.split())
        for motif, rep in self.mem.paires():
            mt = set(motif.split())
            if not mt:
                continue
            inter = len(toks & mt) / len(mt)
            if inter > meilleur:
                best, meilleur = rep, inter
        return best if meilleur >= 0.6 else None

    def repondre(self, message):
        r = self._traiter(message)
        if self.dernier != "repeter":
            self.derniere_reponse = r
        return r

    def _traiter(self, message):
        self.mem.journaliser("user", message)
        b = message.strip()
        norm = normaliser(b)

        # apprentissage d'une paire : « apprends: message => réponse »
        m = re.match(r"apprends\s*:?\s*(.+?)\s*=>\s*(.+)", b, re.I | re.S)
        if m:
            self.mem.apprendre_paire(m.group(1), m.group(2).strip())
            r = "C'est appris ! Je saurai répondre à ça la prochaine fois."
            self.mem.journaliser("bot", r); return r

        # apprendre une définition : « X veut dire Y » / « X signifie Y »
        m = re.search(r"\b([a-zà-ÿ]{2,})\s+(?:veut dire|signifie|c est)\s+(.+)",
                      b, re.I)
        if m and normaliser(m.group(1)) not in ("ce", "il", "elle", "ca"):
            mot = normaliser(m.group(1))
            self.mem.def_mot(mot, m.group(2).strip(" .!?"))
            r = f"C'est noté : « {mot} » veut dire {m.group(2).strip()}."
            self.mem.journaliser("bot", r); return r

        info = self.nlu.comprendre(b)
        intent = info["intent"]

        # prénom
        if info["prenom"]:
            self.prenom = info["prenom"]
            self.mem.noter("prenom", self.prenom)
            r = f"Enchanté {self.prenom} ! Je retiens ton prénom."
            self.dernier = "presentation"; self.mem.journaliser("bot", r); return r

        # réponse apprise sur mesure (prioritaire si bonne correspondance)
        ap = self._paire_apprise(norm)
        if ap:
            self.mem.journaliser("bot", ap); return ap

        # définition
        if intent == "definition" and info["sujet"]:
            mot = info["sujet"]
            d = self.mem.lire_def(mot) or self.defs.get(mot)
            if d:
                r = f"{mot.capitalize()} : c'est {d}."
                self.dernier = intent; self.mem.journaliser("bot", r); return r
            r = (f"Je ne connais pas encore « {mot} ». "
                 f"Tu peux m'apprendre : « {mot} veut dire … ».")
            self.mem.journaliser("bot", r); return r

        # « et toi ? » après un « ça va »
        if intent == "et_toi" and self.dernier == "ca_va":
            r = "Moi aussi je vais bien, merci de demander !"
            self.mem.journaliser("bot", r); return r

        # « répète » / « je n'ai pas compris »
        if intent == "repeter":
            self.dernier = "repeter"
            r = (f"Je disais : {self.derniere_reponse}"
                 if self.derniere_reponse else "Je n'ai encore rien dit !")
            self.mem.journaliser("bot", r); return r

        # intentions dynamiques
        if intent == "heure":
            r = "Il est " + datetime.now().strftime("%H:%M") + "."
            self.dernier = intent; self.mem.journaliser("bot", r); return r
        if intent == "date":
            jours = ["lundi", "mardi", "mercredi", "jeudi", "vendredi",
                     "samedi", "dimanche"]
            mois = ["janvier", "février", "mars", "avril", "mai", "juin",
                    "juillet", "août", "septembre", "octobre", "novembre",
                    "décembre"]
            n = datetime.now()
            r = f"Nous sommes le {jours[n.weekday()]} {n.day} {mois[n.month-1]}."
            self.dernier = intent; self.mem.journaliser("bot", r); return r

        # intention reconnue avec assez de confiance
        if intent and intent in INTENTIONS and info["confiance"] >= 2:
            r = self._rep(intent)
            # personnalise avec le prénom de temps en temps
            if self.prenom and intent in ("salutation", "ca_va") \
                    and random.random() < 0.4:
                r = r.rstrip(" !.") + f", {self.prenom} !"
            self.dernier = intent; self.mem.journaliser("bot", r); return r

        # rien compris : réponse honnête + relance
        self.dernier = None
        r = random.choice([
            "Je ne suis pas sûr de comprendre. Peux-tu reformuler autrement ?",
            "Hmm, je n'ai pas bien saisi. Tu peux le redire différemment ?",
            "Je n'ai pas compris — mais tu peux m'apprendre avec "
            "« apprends: ton message => ma réponse »."])
        self.mem.journaliser("bot", r); return r


# ════════════════════════════════════════════════════════════════
# 6. TEST DE COMPRÉHENSION + CHAT
# ════════════════════════════════════════════════════════════════
def batterie():
    """Vérifie que des formulations variées sont bien comprises."""
    bot = Chatbot(db=":memory:")
    cas = [
        ("bonjur", "salutation"),                 # faute de frappe
        ("Coucou ça va ?", "ca_va"),
        ("cmt vas-tu", "ca_va"),                  # abrégé + tiret
        ("t'es qui toi ?", "identite"),           # élision + familier
        ("qui t'a créé ?", "createur"),
        ("tu peux faire quoi exactement", "capacites"),
        ("mercii beaucoup", "remerciement"),      # faute
        ("j'suis trop content aujourd'hui", "humeur_pos"),
        ("je me sens un peu triste", "humeur_neg"),
        ("chuis crevé", "fatigue"),
        ("raconte-moi une blague", "blague"),
        ("quelle heure il est", "heure"),
        ("on est quel jour", "date"),
        ("c'est quoi python", "definition"),
        ("je m'appelle Julien", "presentation"),
        ("au revoir !", "aurevoir"),
        ("tu parles bien français dis donc", "langue"),
        ("t'es vraiment nul", "insulte"),
        ("je t'adore", "amour"),
        ("désolé pour ça", "excuse"),
        ("ça marche pour moi", "affirmation"),
        ("répète stp", "repeter"),
    ]
    ok = 0
    for texte, attendu in cas:
        info = Chatbot(db=":memory:").nlu.comprendre(texte)
        got = info["intent"]
        marque = "✓" if got == attendu else "✗"
        if got == attendu:
            ok += 1
        print(f"  {marque}  «{texte}»  → {got}  (attendu {attendu})")
    print(f"\nCompréhension : {ok}/{len(cas)} correct")


def demo():
    bot = Chatbot(db=":memory:")
    for msg in ["Bonjur !", "cmt ça va ?", "et toi ?", "t'es qui ?",
                "qui t'a créé ?", "c'est quoi un transformer ?",
                "j'suis un peu fatigué là", "raconte une blague",
                "je m'appelle Julien", "au revoir"]:
        print("Toi >", msg)
        print("Bot >", bot.repondre(msg), "\n")


def chat():
    bot = Chatbot()
    salut = f"Rebonjour {bot.prenom} !" if bot.prenom else "Bonjour !"
    print(f"JLQ-Chatbot FR — {salut} (tape 'exit' pour quitter, "
          "« apprends: msg => réponse » pour m'apprendre)\n")
    while True:
        try:
            u = input("Toi > ").strip()
        except (EOFError, KeyboardInterrupt):
            print(); break
        if u.lower() in ("exit", "quit"):
            print("Bot > Au revoir !"); break
        if u:
            print("Bot >", bot.repondre(u), "\n")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "chat"
    {"test": batterie, "demo": demo, "chat": chat}.get(cmd, chat)()
