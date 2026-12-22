#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
════════════════════════════════════════════════════════════════════
  JLQ-Langage — Moteur conversationnel français (fichier unique)
  Backend linguistique : mots · expressions · compréhension · phrases
════════════════════════════════════════════════════════════════════

Un LLM neuronal pur exige des Go de corpus pour parler correctement.
Ce moteur, lui, PARLE et COMPREND sans entraînement, en combinant :

  1. LEXIQUE       mots classés (noms, verbes, adjectifs…) + traits
  2. MORPHOLOGIE   accord genre/nombre + conjugueur (présent/futur/passé)
  3. EXPRESSIONS   locutions, formules de politesse, idiomes
  4. COMPRÉHENSION normalisation, détection d'intention, entités
  5. CONSTRUCTION  grammaire GN/GV → phrases toujours correctes
  6. DIALOGUE      mémoire de conversation, choix de réponse

Zéro dépendance. Enrichis les dictionnaires du Lexique pour étendre le
vocabulaire. Le réseau neuronal (jlq_llm.py) reste branchable en option.

Usage :  python jlq_langage.py          # démo
         python jlq_langage.py chat      # conversation interactive
"""

import re
import sys
import random
import unicodedata

VOYELLES = "aeiouyàâéèêëïîôûh"


# ════════════════════════════════════════════════════════════════
# 1. LEXIQUE
# ════════════════════════════════════════════════════════════════
class Lexique:
    def __init__(self):
        # NOMS : mot -> (genre, pluriel_special_ou_None)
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
        # ADJECTIFS : masc -> (fém, pluriel_special_ou_None)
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
        # VERBES : infinitif -> (groupe, _)  1=-er 2=-ir(finir) 3=irrégulier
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
        # enrichissement du vocabulaire
        self.noms.update({
            "jardin": ("m", None), "mer": ("f", None), "montagne": ("f", None),
            "château": ("m", "châteaux"), "princesse": ("f", None),
            "dragon": ("m", None), "forêt": ("f", None), "route": ("f", None),
            "chanson": ("f", None), "rêve": ("m", None), "étoile": ("f", None)})
        self.verbes.update({
            "protéger": (1, None), "raconter": (1, None), "chanter": (1, None),
            "danser": (1, None), "rêver": (1, None), "voyager": (1, None)})
        self.adjectifs.update({
            "joyeux": ("joyeuse", "joyeux"), "calme": ("calme", None),
            "sauvage": ("sauvage", None), "profond": ("profonde", None)})
        self._reindex()

    def _reindex(self):
        """Index sans accents : reconnaître 'cafe' → 'café', 'idee' → 'idée'."""
        self._fold = {normaliser(k): k for k in
                      list(self.noms) + list(self.adjectifs) + list(self.verbes)}

    def resoudre(self, mot_normalise):
        if not hasattr(self, "_fold"):
            self._reindex()
        return self._fold.get(mot_normalise)

    def classe(self, mot):
        if mot in self.noms:
            return "nom"
        if mot in self.verbes:
            return "verbe"
        if mot in self.adjectifs:
            return "adjectif"
        return None

    def genre(self, nom):
        return self.noms.get(nom, ("m", None))[0]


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
            radical = verbe[:-2]
            fins = self.FIN_G1 if groupe == 1 else self.FIN_G2
            return radical + fins[personne]
        if temps == "futur":
            base = verbe[:-1] if verbe.endswith("e") else verbe
            fut = {"être": "ser", "avoir": "aur", "aller": "ir", "faire": "fer",
                   "pouvoir": "pourr", "venir": "viendr", "voir": "verr",
                   "vouloir": "voudr", "savoir": "saur"}
            rad = fut.get(verbe, base)
            return rad + ["ai", "as", "a", "ons", "ez", "ont"][personne]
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
# 3. EXPRESSIONS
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
}
IDIOMES = {
    "ca marche": "d accord", "pas de souci": "pas de probleme",
    "a la fois": "en meme temps", "tout de suite": "immediatement",
    "de temps en temps": "parfois",
}


# ════════════════════════════════════════════════════════════════
# 4. COMPRÉHENSION (NLU)
# ════════════════════════════════════════════════════════════════
def normaliser(texte):
    t = texte.lower().strip()
    t = "".join(c for c in unicodedata.normalize("NFD", t)
                if unicodedata.category(c) != "Mn")
    t = t.replace("'", " ").replace("\u2019", " ")
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


class Comprehension:
    INTENTIONS = {
        "salutation":       ["bonjour", "salut", "coucou", "hello", "bonsoir",
                             "hey"],
        "au_revoir":        ["au revoir", "aurevoir", "bye", "a bientot",
                             "a plus", "ciao", "adieu"],
        "remerciement":     ["merci", "je te remercie", "sympa"],
        "question_identite":["qui es tu", "comment tu t appelles", "ton nom",
                             "tu es qui", "tes qui", "comment t appelles"],
        "question_capacite":["que peux tu faire", "tu sais faire quoi",
                             "tes capacites", "que sais tu faire",
                             "a quoi tu sers"],
        "question_etat":    ["ca va", "comment vas tu", "comment ca va",
                             "tu vas bien", "la forme"],
        "presentation":     ["je m appelle", "mon nom est", "je suis",
                             "moi c est"],
        "affirmation":      ["oui", "ouais", "carrement", "exactement",
                             "tout a fait", "c est ca", "d accord"],
        "negation":         ["non", "pas du tout", "jamais", "nan"],
        "demande_definition":["c est quoi", "definition de", "que veut dire",
                             "que signifie", "explique moi"],
        "demande_phrase":   ["fais une phrase", "construis une phrase",
                             "invente une phrase", "dis une phrase",
                             "raconte", "parle moi de"],
    }

    def __init__(self, lex):
        self.lex = lex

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

        mots = norm.split()
        entites = {"noms": [], "verbes": [], "adjectifs": []}
        for tok in mots:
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
            if m and m.group(1).lower() not in ("un", "une", "le", "la"):
                prenom = m.group(1).capitalize()

        sujet = None
        m = re.search(r"(?:parle moi de|raconte|definition de|c est quoi|"
                      r"que veut dire|explique moi)\s+"
                      r"(?:un |une |le |la |les |d un |d une )?([a-zà-ÿ]+)", norm)
        if m and m.group(1) in self.lex.noms:
            sujet = m.group(1)

        return {"intention": intent, "entites": entites, "prenom": prenom,
                "sujet": sujet, "confiance": scores.get(intent, 0),
                "normalise": norm}


# ════════════════════════════════════════════════════════════════
# 5. CONSTRUCTION (NLG)
# ════════════════════════════════════════════════════════════════
class Constructeur:
    AVANT = {"grand", "petit", "beau", "joli", "vieux", "jeune", "bon",
             "mauvais", "nouveau"}

    def __init__(self, lex, morpho):
        self.lex = lex
        self.m = morpho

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
        # liaison masc. sing. devant voyelle : nouveau→nouvel, beau→bel, vieux→vieil
        if avant and genre == "m" and nombre == "s" and forme[0].lower() in VOYELLES:
            af = {"nouveau": "nouvel", "beau": "bel", "vieux": "vieil"}.get(adj, af)
        # le déterminant s'accorde au 1er mot qui le suit (adjectif si placé devant)
        premier = af if avant else forme
        d = self.m.determinant(det, genre, nombre, premier)
        parts = [d]
        if avant:
            parts += [af, forme]
        elif af:
            parts += [forme, af]
        else:
            parts.append(forme)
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
        verbe = random.choice(["être", "regarder", "aimer", "chercher",
                               "trouver"])
        if verbe == "être":
            gn, genre, nombre = self.groupe_nominal(sujet, det="défini")
            attr = self.m.accord_adjectif(adj, genre, nombre)
            return self._cap(self._joindre(
                [gn, self.m.conjuguer("être", 2), attr])) + "."
        return self.phrase_simple(nom=sujet, verbe=verbe, adj=adj,
                                  complement=random.choice(list(self.lex.noms)))

    def histoire(self, n=3):
        debuts = ["Il était une fois", "Un jour,", "Autrefois,", "Ce matin,"]
        liens = ["Ensuite,", "Puis,", "Alors,", "Soudain,", "Enfin,"]

        def p():
            return self.phrase_simple(
                verbe=random.choice(["regarder", "chercher", "trouver",
                                     "aimer", "aider"]),
                complement=random.choice(list(self.lex.noms))).lower()
        phrases = [debuts[0] + " " + p()]
        for _ in range(1, n):
            phrases.append(random.choice(liens) + " " + p())
        return " ".join(phrases)


# ════════════════════════════════════════════════════════════════
# 6. DIALOGUE
# ════════════════════════════════════════════════════════════════
class Dialogue:
    def __init__(self, nom_bot="JLQ"):
        self.lex = Lexique()
        self.morpho = Morphologie(self.lex)
        self.nlu = Comprehension(self.lex)
        self.nlg = Constructeur(self.lex, self.morpho)
        self.nom_bot = nom_bot
        self.memoire = {"prenom": None, "dernier_sujet": None, "tours": 0}
        self.definitions = {
            "chat": "un petit animal domestique qui ronronne",
            "code": "un ensemble d'instructions pour un ordinateur",
            "livre": "un objet fait de pages qui contient un texte",
            "soleil": "l'étoile qui éclaire la Terre le jour",
            "musique": "un art fait de sons organisés",
            "café": "une boisson chaude à base de grains torréfiés",
        }

    def _avec_prenom(self, base):
        p = self.memoire["prenom"]
        if p and random.random() < 0.6:
            return base.rstrip(" !.") + f", {p} !"
        return base

    def repondre(self, texte):
        self.memoire["tours"] += 1
        a = self.nlu.analyser(texte)
        intent = a["intention"]
        if a["prenom"]:
            self.memoire["prenom"] = a["prenom"]
        if a["sujet"]:
            self.memoire["dernier_sujet"] = a["sujet"]
        p = self.memoire["prenom"]

        if intent == "salutation":
            return (random.choice(EXPRESSIONS["salutation"]) +
                    (f" Content de te revoir, {p}." if p
                     else " Comment puis-je t'aider ?"))
        if intent == "au_revoir":
            return self._avec_prenom(random.choice(EXPRESSIONS["au_revoir"]))
        if intent == "remerciement":
            return random.choice(EXPRESSIONS["remerciement"])
        if intent == "question_identite":
            return (f"Je suis {self.nom_bot}, un moteur de langage français. "
                    "Je comprends ce que tu écris et je construis mes phrases "
                    "en respectant la grammaire.")
        if intent == "question_capacite":
            return ("Je sais comprendre ton intention, retenir ton prénom, "
                    "définir des mots et construire des phrases correctes — "
                    "essaie « fais une phrase » ou « parle-moi d'un chat ».")
        if intent == "question_etat":
            return "Je vais bien, merci ! Et toi, comment ça va ?"
        if intent == "presentation":
            if p:
                return (f"Enchanté {p} ! "
                        + self.nlg.phrase_sur(random.choice(list(self.lex.noms))))
            return "Enchanté ! Comment t'appelles-tu ?"
        if intent == "affirmation":
            return random.choice(EXPRESSIONS["acquiescement"])
        if intent == "negation":
            return random.choice(EXPRESSIONS["negation"])
        if intent == "demande_definition":
            mot = a["sujet"] or next(iter(a["entites"]["noms"]), None)
            if mot in self.definitions:
                art = ("l'" if mot[0] in VOYELLES
                       else ("le " if self.lex.genre(mot) == "m" else "la "))
                return f"{self.nlg._cap(art)}{mot}, c'est {self.definitions[mot]}."
            if mot:
                return (f"Je connais le mot « {mot} » mais pas encore sa "
                        f"définition. " + self.nlg.phrase_sur(mot))
            return random.choice(EXPRESSIONS["incompris"])
        if intent == "demande_phrase":
            if a["sujet"]:
                return self.nlg.phrase_sur(a["sujet"])
            if a["entites"]["noms"]:
                return self.nlg.phrase_sur(a["entites"]["noms"][0])
            return self.nlg.histoire(random.randint(2, 3))

        # repli : réutilise les mots reconnus
        noms, adjs = a["entites"]["noms"], a["entites"]["adjectifs"]
        if noms and adjs:
            nom, adj = noms[0], adjs[0]
            self.memoire["dernier_sujet"] = nom
            gn, g, nb = self.nlg.groupe_nominal(nom, det="défini")
            attr = self.morpho.accord_adjectif(adj, g, nb)
            ph = self.nlg._joindre([gn, self.morpho.conjuguer("être", 2), attr])
            return random.choice(["Oui, ", "En effet, ", "C'est vrai : "]) + ph + "."
        if noms:
            self.memoire["dernier_sujet"] = noms[0]
            return "Tu parles de « " + noms[0] + " ». " + self.nlg.phrase_sur(noms[0])
        return random.choice(EXPRESSIONS["incompris"])


# ════════════════════════════════════════════════════════════════
# DÉMO / CHAT
# ════════════════════════════════════════════════════════════════
def demo():
    d = Dialogue()
    for t in ["Bonjour !", "Je m'appelle Julien", "Qui es-tu ?",
              "Que peux-tu faire ?", "C'est quoi un chat ?",
              "Parle-moi d'un soleil", "Fais une phrase",
              "Le chien est magique", "ça marche", "Merci beaucoup",
              "Au revoir"]:
        print(f"Toi > {t}")
        print(f"Bot > {d.repondre(t)}\n")


def chat():
    d = Dialogue()
    print(f"{d.nom_bot} — moteur de langage français. 'exit' pour quitter.\n")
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
