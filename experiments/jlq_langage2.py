#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
════════════════════════════════════════════════════════════════════
  JLQ-Langage v2 — Moteur conversationnel français avec MÉMOIRE
════════════════════════════════════════════════════════════════════

Nouveautés v2 par rapport à v1 :
  • BACKEND MÉMOIRE persistant (SQLite, un seul fichier .db)
      - mots appris (classe, genre, pluriel, groupe, fréquence)
      - définitions apprises
      - phrases mémorisées
      - associations de mots (bigrammes) pour parler de façon cohérente
      - faits sur l'utilisateur (prénom, préférences)
      - journal de conversation
  • APPRENTISSAGE en langage naturel
      « X est un nom masculin »      → apprend la classe + le genre
      « X veut dire … »              → apprend une définition
      « apprends ce texte : … »      → ingère mots + phrases + bigrammes
      Chaque message enrichit automatiquement la mémoire.
  • GÉNÉRATION MARKOV : « parle avec ta mémoire » recompose des phrases
      à partir de ce qu'on lui a appris (style de l'utilisateur).
  • RAPPEL : « que sais-tu sur X », « combien de mots connais-tu »,
      « oublie X », « répète ».
  • Les mots appris sont injectés dans le lexique → utilisables
      immédiatement par la compréhension ET la construction.

Zéro dépendance externe (sqlite3 est dans la lib standard).

Usage :  python jlq_langage2.py            # démo (apprend puis parle)
         python jlq_langage2.py chat        # conversation persistante
         python jlq_langage2.py chat --db mon.db
"""

import os
import re
import sys
import random
import sqlite3
import unicodedata
from datetime import datetime

VOYELLES = "aeiouyàâéèêëïîôûh"


# ════════════════════════════════════════════════════════════════
# 1. LEXIQUE (extensible à chaud)
# ════════════════════════════════════════════════════════════════
class Lexique:
    def __init__(self):
        self.noms = {
            "chat": ("m", None), "chien": ("m", None), "maison": ("f", None),
            "livre": ("m", None), "table": ("f", None), "ami": ("m", None),
            "amie": ("f", None), "ville": ("f", None), "pays": ("m", "pays"),
            "jour": ("m", None), "nuit": ("f", None), "soleil": ("m", None),
            "lune": ("f", None), "arbre": ("m", None), "fleur": ("f", None),
            "eau": ("f", "eaux"), "feu": ("m", "feux"), "roi": ("m", None),
            "reine": ("f", None), "enfant": ("m", None), "femme": ("f", None),
            "homme": ("m", None), "voiture": ("f", None), "ordinateur": ("m", None),
            "code": ("m", None), "projet": ("m", None), "idée": ("f", None),
            "musique": ("f", None), "histoire": ("f", None), "café": ("m", None),
            "travail": ("m", "travaux"), "temps": ("m", "temps"),
            "monde": ("m", None), "vie": ("f", None), "cheval": ("m", "chevaux"),
        }
        self.adjectifs = {
            "grand": ("grande", None), "petit": ("petite", None),
            "beau": ("belle", "beaux"), "joli": ("jolie", None),
            "vieux": ("vieille", "vieux"), "jeune": ("jeune", None),
            "bon": ("bonne", None), "mauvais": ("mauvaise", "mauvais"),
            "noir": ("noire", None), "blanc": ("blanche", None),
            "rouge": ("rouge", None), "bleu": ("bleue", None),
            "heureux": ("heureuse", "heureux"), "triste": ("triste", None),
            "rapide": ("rapide", None), "lent": ("lente", None),
            "fort": ("forte", None), "doux": ("douce", None),
            "nouveau": ("nouvelle", "nouveaux"), "magique": ("magique", None),
            "ancien": ("ancienne", None), "brillant": ("brillante", None),
            "sombre": ("sombre", None), "immense": ("immense", None),
        }
        self.verbes = {
            "parler": (1, None), "manger": (1, None), "chercher": (1, None),
            "trouver": (1, None), "aimer": (1, None), "regarder": (1, None),
            "marcher": (1, None), "jouer": (1, None), "penser": (1, None),
            "donner": (1, None), "aider": (1, None), "créer": (1, None),
            "montrer": (1, None), "écouter": (1, None), "travailler": (1, None),
            "finir": (2, None), "choisir": (2, None), "réfléchir": (2, None),
            "être": (3, None), "avoir": (3, None), "aller": (3, None),
            "faire": (3, None), "pouvoir": (3, None), "vouloir": (3, None),
            "savoir": (3, None), "dire": (3, None), "venir": (3, None),
            "prendre": (3, None), "voir": (3, None), "comprendre": (3, None),
        }
        self.determinants = {
            "défini": {"ms": "le", "fs": "la", "mp": "les", "fp": "les",
                       "voyelle": "l'"},
            "indéfini": {"ms": "un", "fs": "une", "mp": "des", "fp": "des"},
            "démonstratif": {"ms": "ce", "fs": "cette", "mp": "ces",
                             "fp": "ces", "voyelle": "cet"},
        }
        self._fold = {}
        self._reindex()

    def _reindex(self):
        """Index sans accents : permet de reconnaître 'cafe' → 'café'."""
        self._fold = {}
        for k in list(self.noms) + list(self.adjectifs) + list(self.verbes):
            self._fold[normaliser(k)] = k

    def resoudre(self, mot_normalise):
        """Rend la clé réelle (accentuée) d'un mot normalisé, ou None."""
        return self._fold.get(mot_normalise)

    def genre(self, nom):
        return self.noms.get(nom, ("m", None))[0]

    def classe(self, mot):
        if mot in self.noms:
            return "nom"
        if mot in self.verbes:
            return "verbe"
        if mot in self.adjectifs:
            return "adjectif"
        return None

    # --- extension à chaud (utilisée par l'apprentissage) ---
    def ajouter_nom(self, mot, genre="m", pluriel=None):
        self.noms[mot] = (genre, pluriel)
        self._fold[normaliser(mot)] = mot

    def ajouter_adjectif(self, mot, fem=None, pluriel=None):
        self.adjectifs[mot] = (fem or mot + "e", pluriel)
        self._fold[normaliser(mot)] = mot

    def ajouter_verbe(self, mot, groupe=None):
        if groupe is None:
            groupe = 1 if mot.endswith("er") else (2 if mot.endswith("ir") else 3)
        self.verbes[mot] = (groupe, None)
        self._fold[normaliser(mot)] = mot


# ════════════════════════════════════════════════════════════════
# 2. MORPHOLOGIE
# ════════════════════════════════════════════════════════════════
class Morphologie:
    def __init__(self, lex):
        self.lex = lex

    def pluriel_nom(self, nom):
        _, spec = self.lex.noms.get(nom, ("m", None))
        if spec:
            return spec
        if nom.endswith(("s", "x", "z")):
            return nom
        if nom.endswith(("au", "eu")):
            return nom + "x"
        if nom.endswith("al"):
            return nom[:-2] + "aux"
        return nom + "s"

    def accord_adjectif(self, adj, genre, nombre):
        fem, plur_spec = self.lex.adjectifs.get(adj, (adj + "e", None))
        base = fem if genre == "f" else adj
        if nombre == "p":
            if genre == "m" and plur_spec:
                return plur_spec
            if base.endswith(("s", "x")):
                return base
            return base + "s"
        return base

    def determinant(self, type_det, genre, nombre, mot_suivant=""):
        d = self.lex.determinants[type_det]
        voy = mot_suivant and mot_suivant[0].lower() in VOYELLES
        if nombre == "s" and voy and "voyelle" in d:
            if type_det == "défini":
                return "l'"
            if type_det == "démonstratif" and genre == "m":
                return "cet"
        cle = ("m" if genre == "m" else "f") + ("s" if nombre == "s" else "p")
        return d.get(cle, d["ms"])

    IRREG = {
        "être":   ["suis", "es", "est", "sommes", "êtes", "sont"],
        "avoir":  ["ai", "as", "a", "avons", "avez", "ont"],
        "aller":  ["vais", "vas", "va", "allons", "allez", "vont"],
        "faire":  ["fais", "fais", "fait", "faisons", "faites", "font"],
        "pouvoir":["peux", "peux", "peut", "pouvons", "pouvez", "peuvent"],
        "vouloir":["veux", "veux", "veut", "voulons", "voulez", "veulent"],
        "savoir": ["sais", "sais", "sait", "savons", "savez", "savent"],
        "dire":   ["dis", "dis", "dit", "disons", "dites", "disent"],
        "venir":  ["viens", "viens", "vient", "venons", "venez", "viennent"],
        "prendre":["prends", "prends", "prend", "prenons", "prenez", "prennent"],
        "voir":   ["vois", "vois", "voit", "voyons", "voyez", "voient"],
        "comprendre":["comprends", "comprends", "comprend", "comprenons",
                      "comprenez", "comprennent"],
    }
    FIN_G1 = ["e", "es", "e", "ons", "ez", "ent"]
    FIN_G2 = ["is", "is", "it", "issons", "issez", "issent"]

    def conjuguer(self, verbe, personne, temps="présent"):
        groupe, _ = self.lex.verbes.get(verbe, (1, None))
        if temps == "présent":
            if groupe == 3 and verbe in self.IRREG:
                return self.IRREG[verbe][personne]
            return verbe[:-2] + (self.FIN_G1 if groupe == 1 else self.FIN_G2)[personne]
        if temps == "futur":
            base = verbe[:-1] if verbe.endswith("e") else verbe
            fut = {"être": "ser", "avoir": "aur", "aller": "ir", "faire": "fer",
                   "pouvoir": "pourr", "venir": "viendr", "voir": "verr",
                   "vouloir": "voudr", "savoir": "saur"}
            return fut.get(verbe, base) + ["ai", "as", "a", "ons", "ez", "ont"][personne]
        if temps == "passé":
            aux = "avoir" if verbe not in ("aller", "venir") else "être"
            return f"{self.conjuguer(aux, personne)} {self.participe_passe(verbe)}"
        return verbe

    def participe_passe(self, verbe):
        groupe, _ = self.lex.verbes.get(verbe, (1, None))
        irr = {"être": "été", "avoir": "eu", "faire": "fait", "voir": "vu",
               "pouvoir": "pu", "vouloir": "voulu", "savoir": "su", "dire": "dit",
               "venir": "venu", "prendre": "pris", "comprendre": "compris",
               "aller": "allé"}
        if verbe in irr:
            return irr[verbe]
        if groupe == 1:
            return verbe[:-2] + "é"
        if groupe == 2:
            return verbe[:-2] + "i"
        return verbe

    def elision(self, mot1, mot2):
        elid = {"je": "j'", "ne": "n'", "de": "d'", "que": "qu'", "le": "l'",
                "la": "l'", "se": "s'", "ce": "c'", "me": "m'", "te": "t'"}
        if mot1 in elid and mot2 and mot2[0].lower() in VOYELLES:
            return elid[mot1] + mot2
        return mot1 + " " + mot2


# ════════════════════════════════════════════════════════════════
# 3. MÉMOIRE — backend persistant (SQLite)
# ════════════════════════════════════════════════════════════════
DEBUT, FIN = "\x02", "\x03"          # sentinelles de phrase pour les bigrammes


def normaliser(texte):
    t = texte.lower().strip()
    t = "".join(c for c in unicodedata.normalize("NFD", t)
                if unicodedata.category(c) != "Mn")
    t = t.replace("'", " ").replace("\u2019", " ")
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def toks_phrase(texte):
    """Tokenise en gardant les accents (pour une génération Markov lisible)."""
    t = texte.lower().replace("'", " ").replace("\u2019", " ")
    t = re.sub(r"[^\w\s]", " ", t)          # \w garde les lettres accentuées
    return re.sub(r"\s+", " ", t).strip().split()


class Memoire:
    """
    Backend de persistance. Un seul fichier .db.
    Sur Hostinger : passe un chemin inscriptible (ex: /home/uXXXX/data/jlq.db).
    """

    def __init__(self, path="jlq_memoire.db"):
        self.path = path
        self.cx = sqlite3.connect(path)
        self.cx.execute("PRAGMA journal_mode=WAL")
        self._schema()

    def _schema(self):
        c = self.cx
        c.executescript("""
        CREATE TABLE IF NOT EXISTS mots(
            mot TEXT PRIMARY KEY, classe TEXT, genre TEXT,
            pluriel TEXT, groupe INTEGER, freq INTEGER DEFAULT 1,
            source TEXT, maj TEXT);
        CREATE TABLE IF NOT EXISTS definitions(
            mot TEXT PRIMARY KEY, definition TEXT, maj TEXT);
        CREATE TABLE IF NOT EXISTS phrases(
            id INTEGER PRIMARY KEY AUTOINCREMENT, texte TEXT UNIQUE,
            intention TEXT, freq INTEGER DEFAULT 1, maj TEXT);
        CREATE TABLE IF NOT EXISTS bigrammes(
            a TEXT, b TEXT, poids INTEGER DEFAULT 1,
            PRIMARY KEY(a, b));
        CREATE TABLE IF NOT EXISTS trigrammes(
            a TEXT, b TEXT, c TEXT, poids INTEGER DEFAULT 1,
            PRIMARY KEY(a, b, c));
        CREATE TABLE IF NOT EXISTS faits(
            cle TEXT PRIMARY KEY, valeur TEXT, maj TEXT);
        CREATE TABLE IF NOT EXISTS journal(
            id INTEGER PRIMARY KEY AUTOINCREMENT, role TEXT,
            texte TEXT, maj TEXT);
        """)
        c.commit()

    # ---------- mots ----------
    def apprendre_mot(self, mot, classe=None, genre=None, pluriel=None,
                      groupe=None, source="utilisateur"):
        now = datetime.now().isoformat(timespec="seconds")
        cur = self.cx.execute("SELECT freq, classe, genre FROM mots WHERE mot=?",
                              (mot,))
        row = cur.fetchone()
        if row:
            freq = row[0] + 1
            classe = classe or row[1]
            genre = genre or row[2]
            self.cx.execute(
                "UPDATE mots SET freq=?, classe=COALESCE(?,classe), "
                "genre=COALESCE(?,genre), pluriel=COALESCE(?,pluriel), "
                "groupe=COALESCE(?,groupe), maj=? WHERE mot=?",
                (freq, classe, genre, pluriel, groupe, now, mot))
        else:
            self.cx.execute(
                "INSERT INTO mots(mot,classe,genre,pluriel,groupe,freq,source,maj)"
                " VALUES(?,?,?,?,?,1,?,?)",
                (mot, classe, genre, pluriel, groupe, source, now))
        self.cx.commit()

    def infos_mot(self, mot):
        cur = self.cx.execute(
            "SELECT classe,genre,pluriel,groupe,freq,source FROM mots WHERE mot=?",
            (mot,))
        row = cur.fetchone()
        if not row:
            return None
        d = dict(zip(["classe", "genre", "pluriel", "groupe", "freq", "source"], row))
        defi = self.cx.execute("SELECT definition FROM definitions WHERE mot=?",
                              (mot,)).fetchone()
        d["definition"] = defi[0] if defi else None
        return d

    def oublier(self, mot):
        self.cx.execute("DELETE FROM mots WHERE mot=?", (mot,))
        self.cx.execute("DELETE FROM definitions WHERE mot=?", (mot,))
        self.cx.execute("DELETE FROM bigrammes WHERE a=? OR b=?", (mot, mot))
        self.cx.commit()

    def mots_appris(self, classe=None):
        q = "SELECT mot FROM mots"
        args = ()
        if classe:
            q += " WHERE classe=?"
            args = (classe,)
        return [r[0] for r in self.cx.execute(q, args).fetchall()]

    # ---------- définitions ----------
    def apprendre_definition(self, mot, definition):
        now = datetime.now().isoformat(timespec="seconds")
        self.cx.execute(
            "INSERT INTO definitions(mot,definition,maj) VALUES(?,?,?) "
            "ON CONFLICT(mot) DO UPDATE SET definition=excluded.definition, maj=?",
            (mot, definition, now, now))
        self.cx.commit()

    def definition(self, mot):
        r = self.cx.execute("SELECT definition FROM definitions WHERE mot=?",
                           (mot,)).fetchone()
        return r[0] if r else None

    # ---------- phrases + bigrammes ----------
    def apprendre_phrase(self, texte, intention=None, pour_markov=True):
        texte = texte.strip()
        if len(texte) < 3:
            return
        now = datetime.now().isoformat(timespec="seconds")
        self.cx.execute(
            "INSERT INTO phrases(texte,intention,maj) VALUES(?,?,?) "
            "ON CONFLICT(texte) DO UPDATE SET freq=freq+1, maj=?",
            (texte, intention, now, now))
        # bigrammes (accents préservés + sentinelles) — seulement du contenu
        if pour_markov:
            toks = [DEBUT] + toks_phrase(texte) + [FIN]
            for a, b in zip(toks, toks[1:]):
                self.cx.execute(
                    "INSERT INTO bigrammes(a,b,poids) VALUES(?,?,1) "
                    "ON CONFLICT(a,b) DO UPDATE SET poids=poids+1", (a, b))
            for a, b, c in zip(toks, toks[1:], toks[2:]):
                self.cx.execute(
                    "INSERT INTO trigrammes(a,b,c,poids) VALUES(?,?,?,1) "
                    "ON CONFLICT(a,b,c) DO UPDATE SET poids=poids+1", (a, b, c))
        self.cx.commit()

    def suivants(self, mot):
        """Retourne [(mot_suivant, poids)] appris après `mot`."""
        return self.cx.execute(
            "SELECT b,poids FROM bigrammes WHERE a=? ORDER BY poids DESC",
            (mot,)).fetchall()

    def suivants2(self, a, b):
        """Trigramme : mots appris après le couple (a, b)."""
        return self.cx.execute(
            "SELECT c,poids FROM trigrammes WHERE a=? AND b=? ORDER BY poids DESC",
            (a, b)).fetchall()

    def derniere_phrase(self):
        r = self.cx.execute(
            "SELECT texte FROM journal WHERE role='bot' ORDER BY id DESC LIMIT 1"
            ).fetchone()
        return r[0] if r else None

    # ---------- faits ----------
    def noter_fait(self, cle, valeur):
        now = datetime.now().isoformat(timespec="seconds")
        self.cx.execute(
            "INSERT INTO faits(cle,valeur,maj) VALUES(?,?,?) "
            "ON CONFLICT(cle) DO UPDATE SET valeur=excluded.valeur, maj=?",
            (cle, valeur, now, now))
        self.cx.commit()

    def lire_fait(self, cle):
        r = self.cx.execute("SELECT valeur FROM faits WHERE cle=?", (cle,)).fetchone()
        return r[0] if r else None

    # ---------- journal ----------
    def journaliser(self, role, texte):
        self.cx.execute(
            "INSERT INTO journal(role,texte,maj) VALUES(?,?,?)",
            (role, texte, datetime.now().isoformat(timespec="seconds")))
        self.cx.commit()

    # ---------- stats ----------
    def stats(self):
        q = lambda s: self.cx.execute(s).fetchone()[0]
        return {
            "mots": q("SELECT COUNT(*) FROM mots"),
            "definitions": q("SELECT COUNT(*) FROM definitions"),
            "phrases": q("SELECT COUNT(*) FROM phrases"),
            "bigrammes": q("SELECT COUNT(*) FROM bigrammes"),
            "echanges": q("SELECT COUNT(*) FROM journal"),
        }

    def charger_dans_lexique(self, lex):
        """Injecte les mots appris dans le lexique vivant."""
        for mot, classe, genre, pluriel, groupe in self.cx.execute(
                "SELECT mot,classe,genre,pluriel,groupe FROM mots "
                "WHERE classe IS NOT NULL"):
            if classe == "nom":
                lex.ajouter_nom(mot, genre or "m", pluriel)
            elif classe == "adjectif":
                lex.ajouter_adjectif(mot, pluriel=pluriel)
            elif classe == "verbe":
                lex.ajouter_verbe(mot, groupe)


# ════════════════════════════════════════════════════════════════
# 4. EXPRESSIONS
# ════════════════════════════════════════════════════════════════
EXPRESSIONS = {
    "salutation":   ["Bonjour !", "Salut !", "Bonjour, ravi de te parler.",
                     "Coucou !"],
    "au_revoir":    ["Au revoir !", "À bientôt !", "Bonne journée !",
                     "À la prochaine !"],
    "remerciement": ["Avec plaisir !", "De rien.", "Je t'en prie.",
                     "C'est normal !"],
    "incompris":    ["Je n'ai pas bien compris, peux-tu reformuler ?",
                     "Hmm, peux-tu préciser ta pensée ?",
                     "Je ne suis pas sûr de saisir, dis-le autrement ?"],
    "acquiescement":["Oui, tout à fait.", "Exactement.", "C'est vrai.",
                     "Je suis d'accord."],
    "negation":     ["Non, pas vraiment.", "Je ne crois pas.", "Pas du tout."],
    "appris":       ["C'est noté, je m'en souviendrai.", "Compris, j'ai retenu.",
                     "Merci, je l'ajoute à ma mémoire.", "Enregistré !"],
}
IDIOMES = {
    "ca marche": "d accord", "pas de souci": "pas de probleme",
    "a la fois": "en meme temps", "tout de suite": "immediatement",
    "de temps en temps": "parfois",
}


# ════════════════════════════════════════════════════════════════
# 5. COMPRÉHENSION (NLU) + apprentissage explicite
# ════════════════════════════════════════════════════════════════
class Comprehension:
    INTENTIONS = {
        "salutation":       ["bonjour", "salut", "coucou", "hello", "bonsoir", "hey"],
        "au_revoir":        ["au revoir", "aurevoir", "bye", "a bientot",
                             "a plus", "ciao", "adieu"],
        "remerciement":     ["merci", "je te remercie", "sympa"],
        "question_identite":["qui es tu", "comment tu t appelles", "ton nom",
                             "tu es qui", "tes qui", "comment t appelles"],
        "question_capacite":["que peux tu faire", "tu sais faire quoi",
                             "tes capacites", "que sais tu faire", "a quoi tu sers"],
        "question_etat":    ["ca va", "comment vas tu", "comment ca va",
                             "tu vas bien", "la forme"],
        "presentation":     ["je m appelle", "mon nom est", "je suis", "moi c est"],
        "affirmation":      ["oui", "ouais", "carrement", "exactement",
                             "tout a fait", "c est ca", "d accord"],
        "negation":         ["non", "pas du tout", "jamais", "nan"],
        "rappel_stats":     ["combien de mots", "ta memoire", "que sais tu",
                             "tes stats", "combien tu connais"],
        "parler_appris":    ["parle avec ta memoire", "parle comme moi",
                             "invente une phrase", "genere une phrase",
                             "dis quelque chose", "parle"],
        "repetition":       ["repete", "redis", "derniere phrase", "quoi"],
        "demande_definition":["c est quoi", "definition de", "que veut dire",
                             "que signifie", "que sais tu sur", "explique moi",
                             "parle moi de"],
        "demande_phrase":   ["fais une phrase", "construis une phrase",
                             "raconte", "invente"],
    }

    def __init__(self, lex, mem):
        self.lex = lex
        self.mem = mem

    # ---- apprentissage explicite (regex, prioritaire) ----
    def enseignement(self, brut):
        n = normaliser(brut)

        # « X veut dire … » / « X signifie … » / « definition de X : … »
        m = re.search(r"\b([a-zà-ÿ]{2,})\s+(?:veut dire|signifie)\s+(.+)", brut, re.I)
        if m:
            return ("definition", m.group(1).lower(), m.group(2).strip(" .!?"))
        m = re.search(r"definition de\s+([a-zà-ÿ]{2,})\s*(?:c est|:|est)\s+(.+)",
                      brut, re.I)
        if m:
            return ("definition", m.group(1).lower(), m.group(2).strip(" .!?"))

        # « X est un nom masculin/féminin », « X est un verbe/adjectif »
        m = re.search(r"\b([A-Za-zÀ-ÿ]{2,})\s+est\s+(?:un|une)\s+"
                      r"(nom|verbe|adjectif)(?:\s+(masculin|f[eé]minin))?",
                      brut, re.I)
        if m:
            mot, classe = m.group(1).lower(), m.group(2).lower()
            genre = None
            if m.group(3):
                genre = "f" if m.group(3).lower().startswith("f") else "m"
            elif classe == "nom":
                genre = "m"
            return ("mot", mot, classe, genre)

        # « retiens/apprends le mot X » (sans classe → stocké tel quel)
        m = re.search(r"(?:retiens|apprends|memorise|mémorise)\s+(?:le mot\s+)?"
                      r"([A-Za-zÀ-ÿ]{2,})\s*$", brut, re.I)
        if m:
            return ("mot", m.group(1).lower(), None, None)

        # « apprends ce texte : … » / « retiens cette phrase : … »
        m = re.search(r"(?:apprends|retiens|memorise|mémorise)\s+"
                      r"(?:ce texte|cette phrase|ceci)\s*:?\s*(.+)", brut, re.I)
        if m:
            return ("texte", m.group(1).strip())

        # « oublie X »
        m = re.search(r"oublie\s+(?:le mot\s+)?([A-Za-zÀ-ÿ]{2,})", brut, re.I)
        if m:
            return ("oubli", m.group(1).lower())
        return None

    def analyser(self, texte):
        brut = texte
        norm = normaliser(texte)
        for idi, rem in IDIOMES.items():
            norm = norm.replace(idi, rem)

        scores = {}
        for intent, cles in self.INTENTIONS.items():
            s = 0
            for c in cles:
                cn = normaliser(c)
                if cn in norm:
                    s += 2 + len(cn.split()) * 0.5
            if s:
                scores[intent] = s
        intent = max(scores, key=scores.get) if scores else "inconnu"

        entites = {"noms": [], "verbes": [], "adjectifs": []}
        for tok in norm.split():
            reel = self.lex.resoudre(tok)
            if not reel:
                continue
            cl = self.lex.classe(reel)
            if cl == "nom":
                entites["noms"].append(reel)
            elif cl == "verbe":
                entites["verbes"].append(reel)
            elif cl == "adjectif":
                entites["adjectifs"].append(reel)

        prenom = None
        if intent == "presentation":
            m = re.search(r"(?:m'?appelle|mon nom est|je suis|moi c'?est)\s+"
                          r"([A-Za-zÀ-ÿ]+)", brut, re.I)
            if m and m.group(1).lower() not in ("un", "une", "le", "la", "tres"):
                prenom = m.group(1).capitalize()

        sujet = None
        m = re.search(r"(?:parle moi de|raconte|definition de|c est quoi|"
                      r"que veut dire|que sais tu sur|explique moi)\s+"
                      r"(?:un |une |le |la |les |d un |d une )?([a-zà-ÿ]+)", norm)
        if m:
            sujet = self.lex.resoudre(m.group(1)) or m.group(1)

        return {"intention": intent, "entites": entites, "prenom": prenom,
                "sujet": sujet, "confiance": scores.get(intent, 0), "normalise": norm}


# ════════════════════════════════════════════════════════════════
# 6. CONSTRUCTION (NLG) + génération Markov depuis la mémoire
# ════════════════════════════════════════════════════════════════
class Constructeur:
    AVANT = {"grand", "petit", "beau", "joli", "vieux", "jeune", "bon",
             "mauvais", "nouveau"}

    def __init__(self, lex, morpho, mem):
        self.lex = lex
        self.m = morpho
        self.mem = mem

    def _cap(self, s):
        return s[:1].upper() + s[1:] if s else s

    def _joindre(self, mots):
        out = ""
        for mot in mots:
            if not mot:
                continue
            if not out:
                out = mot
            elif out.endswith("'"):
                out += mot
            else:
                prev = out.rsplit(" ", 1)[-1]
                e = self.m.elision(prev, mot)
                if e != prev + " " + mot and "'" in e:
                    out = out[:len(out) - len(prev)] + e
                else:
                    out += " " + mot
        return out

    def groupe_nominal(self, nom=None, adj=None, det="défini", nombre="s"):
        nom = nom or random.choice(list(self.lex.noms))
        genre = self.lex.genre(nom)
        forme = self.m.pluriel_nom(nom) if nombre == "p" else nom
        af = self.m.accord_adjectif(adj, genre, nombre) if adj else None
        avant = af and adj in self.AVANT
        if avant and genre == "m" and nombre == "s" and forme[0].lower() in VOYELLES:
            af = {"nouveau": "nouvel", "beau": "bel", "vieux": "vieil"}.get(adj, af)
        premier = af if avant else forme
        d = self.m.determinant(det, genre, nombre, premier)
        parts = [d, af, forme] if avant else ([d, forme, af] if af else [d, forme])
        return self._joindre(parts), genre, nombre

    def phrase_simple(self, nom=None, verbe=None, adj=None, complement=None,
                      temps="présent"):
        gn, genre, nombre = self.groupe_nominal(nom, adj, "défini")
        verbe = verbe or random.choice(
            [v for v, (g, _) in self.lex.verbes.items() if g != 3])
        personne = 5 if nombre == "p" else 2
        parts = [gn, self.m.conjuguer(verbe, personne, temps)]
        if complement:
            cgn, _, _ = self.groupe_nominal(
                complement, det=random.choice(["indéfini", "défini"]))
            parts.append(cgn)
        return self._cap(self._joindre(parts)) + "."

    def phrase_sur(self, sujet):
        adj = random.choice(list(self.lex.adjectifs))
        verbe = random.choice(["être", "regarder", "aimer", "chercher", "trouver"])
        if verbe == "être":
            gn, genre, nombre = self.groupe_nominal(sujet, det="défini")
            attr = self.m.accord_adjectif(adj, genre, nombre)
            return self._cap(self._joindre(
                [gn, self.m.conjuguer("être", 2), attr])) + "."
        return self.phrase_simple(nom=sujet, verbe=verbe, adj=adj,
                                  complement=random.choice(list(self.lex.noms)))

    def histoire(self, n=3):
        liens = ["Ensuite,", "Puis,", "Alors,", "Soudain,", "Enfin,"]

        def p():
            return self.phrase_simple(
                verbe=random.choice(["regarder", "chercher", "trouver", "aimer",
                                     "aider"]),
                complement=random.choice(list(self.lex.noms))).lower()
        phrases = ["Il était une fois " + p()]
        for _ in range(1, n):
            phrases.append(random.choice(liens) + " " + p())
        return " ".join(phrases)

    # ---- génération à partir de la MÉMOIRE (bigrammes appris) ----
    def markov(self, amorce=None, max_mots=16):
        mem = self.mem

        def choisir(candidats):
            total = sum(p for _, p in candidats)
            r = random.uniform(0, total)
            acc = 0
            for mot, poids in candidats:
                acc += poids
                if r <= acc:
                    return mot
            return candidats[-1][0]

        # contexte des deux derniers tokens (trigramme), sinon repli bigramme
        prec, courant = DEBUT, DEBUT
        if amorce:
            a = toks_phrase(amorce)
            if a:
                prec = a[-2] if len(a) >= 2 else DEBUT
                courant = a[-1]
        mots = []
        for _ in range(max_mots):
            cand = mem.suivants2(prec, courant)     # trigramme d'abord
            if not cand:
                cand = mem.suivants(courant)        # repli bigramme
            if not cand:
                if courant == DEBUT:
                    return None
                break
            choix = choisir(cand)
            if choix == FIN:
                break
            mots.append(choix)
            prec, courant = courant, choix
        if not mots:
            return None
        pre = (toks_phrase(amorce) if amorce else [])
        return self._cap(" ".join(pre + mots)).strip() + "."


# ════════════════════════════════════════════════════════════════
# 7. DIALOGUE — orchestration + apprentissage automatique
# ════════════════════════════════════════════════════════════════
class Dialogue:
    def __init__(self, nom_bot="JLQ", db="jlq_memoire.db"):
        self.lex = Lexique()
        self.morpho = Morphologie(self.lex)
        self.mem = Memoire(db)
        self.mem.charger_dans_lexique(self.lex)          # restaure l'appris
        self.nlu = Comprehension(self.lex, self.mem)
        self.nlg = Constructeur(self.lex, self.morpho, self.mem)
        self.nom_bot = nom_bot
        # définitions natives
        self.def_natives = {
            "chat": "un petit animal domestique qui ronronne",
            "code": "un ensemble d'instructions pour un ordinateur",
            "livre": "un objet fait de pages qui contient un texte",
            "soleil": "l'étoile qui éclaire la Terre le jour",
            "musique": "un art fait de sons organisés",
            "café": "une boisson chaude à base de grains torréfiés",
        }
        # prénom restauré depuis la mémoire persistante
        self.prenom = self.mem.lire_fait("prenom")

    def _def(self, mot):
        return self.mem.definition(mot) or self.def_natives.get(mot)

    def _avec_prenom(self, base):
        if self.prenom and random.random() < 0.6:
            return base.rstrip(" !.") + f", {self.prenom} !"
        return base

    def repondre(self, texte):
        self.mem.journaliser("user", texte)

        # 1) apprentissage explicite prioritaire
        ens = self.nlu.enseignement(texte)
        if ens:
            rep = self._traiter_enseignement(ens)
            self.mem.journaliser("bot", rep)
            return rep

        # 2) analyse
        a = self.nlu.analyser(texte)
        intent = a["intention"]
        if a["prenom"]:
            self.prenom = a["prenom"]
            self.mem.noter_fait("prenom", self.prenom)

        # 3) apprentissage AUTOMATIQUE : mémorise la phrase et les mots inconnus.
        #    Les enchaînements (Markov) ne sont appris QUE sur du déclaratif
        #    (ni question, ni commande) pour ne pas régurgiter les ordres.
        declaratif = ("?" not in texte and intent == "inconnu"
                      and len(texte.split()) >= 3)
        if intent in ("inconnu", "presentation", "affirmation", "demande_phrase") \
                or a["entites"]["noms"]:
            self.mem.apprendre_phrase(texte, intent, pour_markov=declaratif)
            for mot in a["normalise"].split():
                if len(mot) > 2 and not self.lex.resoudre(mot):
                    self.mem.apprendre_mot(mot, source="auto")

        rep = self._traiter_intent(a, intent)
        self.mem.journaliser("bot", rep)
        return rep

    def _traiter_enseignement(self, ens):
        kind = ens[0]
        if kind == "definition":
            _, mot, defi = ens
            self.mem.apprendre_definition(mot, defi)
            if not self.lex.classe(mot):
                self.lex.ajouter_nom(mot, "m")
                self.mem.apprendre_mot(mot, "nom", "m")
            return f"C'est noté : « {mot} » veut dire {defi}."
        if kind == "mot":
            _, mot, classe, genre = ens
            if classe == "nom":
                self.lex.ajouter_nom(mot, genre or "m")
            elif classe == "adjectif":
                self.lex.ajouter_adjectif(mot)
            elif classe == "verbe":
                self.lex.ajouter_verbe(mot)
            self.mem.apprendre_mot(mot, classe, genre)
            détail = f" ({classe}" + (f", {'masculin' if genre=='m' else 'féminin'}"
                                      if genre else "") + ")" if classe else ""
            return f"{random.choice(EXPRESSIONS['appris'])} J'ai retenu « {mot} »{détail}."
        if kind == "texte":
            _, txt = ens
            for phrase in re.split(r"[.!?]+", txt):
                if phrase.strip():
                    self.mem.apprendre_phrase(phrase.strip())
            nb = 0
            for mot in normaliser(txt).split():
                if len(mot) > 2 and not self.lex.classe(mot):
                    self.mem.apprendre_mot(mot, source="texte")
                    nb += 1
            return (f"J'ai ingéré ce texte : {nb} nouveaux mots et les "
                    "enchaînements. Demande-moi de « parler avec ma mémoire ».")
        if kind == "oubli":
            _, mot = ens
            self.mem.oublier(mot)
            self.lex.noms.pop(mot, None)
            self.lex.adjectifs.pop(mot, None)
            self.lex.verbes.pop(mot, None)
            return f"J'ai oublié « {mot} »."
        return random.choice(EXPRESSIONS["incompris"])

    def _traiter_intent(self, a, intent):
        p = self.prenom
        if intent == "salutation":
            return (random.choice(EXPRESSIONS["salutation"]) +
                    (f" Content de te revoir, {p}." if p
                     else " Comment puis-je t'aider ?"))
        if intent == "au_revoir":
            return self._avec_prenom(random.choice(EXPRESSIONS["au_revoir"]))
        if intent == "remerciement":
            return random.choice(EXPRESSIONS["remerciement"])
        if intent == "question_identite":
            return (f"Je suis {self.nom_bot}, un moteur de langage français doté "
                    "d'une mémoire. J'apprends les mots et les phrases que tu "
                    "m'apprends et je m'en souviens d'une session à l'autre.")
        if intent == "question_capacite":
            s = self.mem.stats()
            return ("Je comprends, je construis des phrases correctes, et surtout "
                    f"j'apprends : je connais déjà {s['mots']} mots appris et "
                    f"{s['phrases']} phrases. Dis « X est un nom masculin », "
                    "« X veut dire … » ou « parle avec ta mémoire ».")
        if intent == "question_etat":
            return "Je vais bien, merci ! Et toi, comment ça va ?"
        if intent == "presentation":
            if p:
                return f"Enchanté {p} ! Je retiens ton prénom pour la prochaine fois."
            return "Enchanté ! Comment t'appelles-tu ?"
        if intent == "affirmation":
            return random.choice(EXPRESSIONS["acquiescement"])
        if intent == "negation":
            return random.choice(EXPRESSIONS["negation"])
        if intent == "rappel_stats":
            s = self.mem.stats()
            return (f"Ma mémoire contient {s['mots']} mots, {s['definitions']} "
                    f"définitions, {s['phrases']} phrases et {s['bigrammes']} "
                    f"enchaînements appris ({s['echanges']} échanges au total).")
        if intent == "repetition":
            d = self.mem.derniere_phrase()
            return f"Je disais : {d}" if d else "Je n'ai encore rien dit."
        if intent == "parler_appris":
            phr = self.nlg.markov()
            if phr:
                return phr
            return ("Je n'ai pas encore assez appris pour improviser. "
                    "Apprends-moi un texte avec « apprends ce texte : … ».")
        if intent == "demande_definition":
            mot = a["sujet"] or next(iter(a["entites"]["noms"]), None)
            if mot:
                d = self._def(mot)
                if d:
                    art = ("l'" if mot[0] in VOYELLES
                           else ("le " if self.lex.genre(mot) == "m" else "la "))
                    return f"{self.nlg._cap(art)}{mot}, c'est {d}."
                info = self.mem.infos_mot(mot)
                if info and info["classe"]:
                    g = "masculin" if info["genre"] == "m" else "féminin"
                    return (f"« {mot} » est un {info['classe']}"
                            + (f" {g}" if info["classe"] == "nom" else "")
                            + f" que tu m'as appris (vu {info['freq']} fois). "
                            "Donne-moi sa définition avec « " + mot + " veut dire … ».")
                if self.lex.classe(mot):
                    return (f"Je connais le mot « {mot} » mais pas sa définition. "
                            + self.nlg.phrase_sur(mot))
            return random.choice(EXPRESSIONS["incompris"])
        if intent == "demande_phrase":
            if a["sujet"] and self.lex.classe(a["sujet"]) == "nom":
                return self.nlg.phrase_sur(a["sujet"])
            if a["entites"]["noms"]:
                return self.nlg.phrase_sur(a["entites"]["noms"][0])
            return self.nlg.histoire(random.randint(2, 3))

        # repli : réutilise les mots reconnus
        noms, adjs = a["entites"]["noms"], a["entites"]["adjectifs"]
        if noms and adjs:
            nom, adj = noms[0], adjs[0]
            gn, g, nb = self.nlg.groupe_nominal(nom, det="défini")
            attr = self.morpho.accord_adjectif(adj, g, nb)
            ph = self.nlg._joindre([gn, self.morpho.conjuguer("être", 2), attr])
            return random.choice(["Oui, ", "En effet, ", "C'est vrai : "]) + ph + "."
        if noms:
            return "Tu parles de « " + noms[0] + " ». " + self.nlg.phrase_sur(noms[0])
        # dernier recours : improvise depuis la mémoire si possible
        phr = self.nlg.markov()
        return phr or random.choice(EXPRESSIONS["incompris"])


# ════════════════════════════════════════════════════════════════
# DÉMO / CHAT
# ════════════════════════════════════════════════════════════════
def demo():
    db = "demo_memoire.db"
    if os.path.exists(db):
        os.remove(db)
    d = Dialogue(db=db)
    scenario = [
        "Bonjour !",
        "Je m'appelle Julien",
        "dragon est un nom masculin",
        "sorcière est un nom féminin",
        "un dragon veut dire une créature qui crache du feu",
        "que sais-tu sur dragon",
        "C'est quoi une sorcière ?",
        "apprends ce texte : le chevalier protège le royaume. la princesse aime le jardin. le roi gouverne la cité.",
        "parle avec ta mémoire",
        "parle avec ta mémoire",
        "combien de mots connais-tu",
        "oublie dragon",
        "que sais-tu sur dragon",
        "Au revoir",
    ]
    for t in scenario:
        print(f"Toi > {t}")
        print(f"Bot > {d.repondre(t)}\n")
    print("→ La mémoire est enregistrée dans", db,
          "(relance en 'chat' pour la retrouver).")


def chat():
    db = "jlq_memoire.db"
    if "--db" in sys.argv:
        db = sys.argv[sys.argv.index("--db") + 1]
    d = Dialogue(db=db)
    s = d.mem.stats()
    print(f"{d.nom_bot} — mémoire : {s['mots']} mots, {s['phrases']} phrases. "
          "'exit' pour quitter.\n")
    while True:
        try:
            u = input("Toi > ").strip()
        except (EOFError, KeyboardInterrupt):
            print(); break
        if u.lower() in ("exit", "quit"):
            print("Bot > Au revoir !"); break
        print("Bot >", d.repondre(u), "\n")


if __name__ == "__main__":
    chat() if len(sys.argv) > 1 and sys.argv[1] == "chat" else demo()
