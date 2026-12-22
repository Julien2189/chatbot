#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
════════════════════════════════════════════════════════════════════
  JLQ-Sens — Analyse du SENS d'une phrase française (qui fait quoi)
════════════════════════════════════════════════════════════════════

Ne se contente pas de reconnaître une intention : décompose la phrase en
rôles — SUJET, VERBE (lemme + temps), OBJET, COMPLÉMENTS (lieu, manière,
temps), NÉGATION, et type de phrase (affirmation / question / ordre).

Approche : petit lexique catégorisé + règles de dépendance simples
(déterminant→nom, préposition→complément, pronom sujet, etc.). Python
pur, aucune dépendance, explicable et extensible.

  Exemple : « le chat noir mange la souris dans le jardin »
    → sujet   : le chat noir      (n. m. sing.)
      verbe   : manger (présent)
      objet   : la souris
      lieu    : dans le jardin

Usage :  python jlq_sens.py            # démonstration
         python jlq_sens.py "ta phrase"
"""

import re
import sys
import unicodedata


# ════════════════════════════════════════════════════════════════
# 1. LEXIQUE CATÉGORISÉ
# ════════════════════════════════════════════════════════════════
DETERMINANTS = {"le", "la", "les", "un", "une", "des", "l", "du", "de", "d",
                "ce", "cet", "cette", "ces", "mon", "ma", "mes", "ton", "ta",
                "tes", "son", "sa", "ses", "notre", "nos", "votre", "vos",
                "leur", "leurs"}

PRONOMS_SUJET = {"je": 0, "tu": 1, "il": 2, "elle": 2, "on": 2,
                 "nous": 3, "vous": 4, "ils": 5, "elles": 5}
PRONOMS_OBJET = {"me", "te", "se", "le", "la", "lui", "nous", "vous", "les",
                 "leur", "moi", "toi"}

PREPOSITIONS = {"a", "dans", "sur", "sous", "avec", "sans", "pour", "chez",
                "vers", "par", "entre", "derriere", "devant", "pres", "loin",
                "contre", "depuis", "pendant", "avant", "apres", "de"}

# prépositions → type de complément
ROLE_PREP = {
    "dans": "lieu", "sur": "lieu", "sous": "lieu", "chez": "lieu",
    "vers": "lieu", "derriere": "lieu", "devant": "lieu", "pres": "lieu",
    "avec": "moyen", "sans": "moyen", "par": "moyen",
    "pour": "but", "avant": "temps", "apres": "temps", "pendant": "temps",
    "depuis": "temps", "a": "lieu",
}

ADVERBES = {"vite", "lentement", "bien", "mal", "beaucoup", "peu", "tres",
            "toujours", "souvent", "parfois", "ici", "la", "maintenant", "aujourdhui",
            "hier", "aujourd", "demain", "doucement", "rapidement",
            "silencieusement", "calmement", "gentiment"}

NEGATIONS = {"ne", "n", "pas", "plus", "jamais", "rien", "personne", "aucun",
             "aucune", "guere", "nullement"}

INTERROGATIFS = {"qui", "que", "quoi", "quand", "ou", "comment", "pourquoi",
                 "combien", "quel", "quelle", "quels", "quelles", "est"}

# noms fréquents avec genre (extensible) — sinon deviné
NOMS = {
    "chat": "m", "chien": "m", "souris": "f", "maison": "f", "jardin": "m",
    "table": "f", "livre": "m", "enfant": "m", "femme": "f", "homme": "m",
    "roi": "m", "reine": "f", "voiture": "f", "chevalier": "m", "dragon": "m",
    "princesse": "f", "foret": "f", "ville": "f", "eau": "f", "feu": "m",
    "fille": "f", "garcon": "m", "ballon": "m", "arbre": "m", "fleur": "f",
    "oiseau": "m", "poisson": "m", "professeur": "m", "eleve": "m",
    "ami": "m", "amie": "f", "amis": "m", "amies": "f", "pote": "m", "copain": "m", "copine": "f",
    "chanson": "f", "histoire": "f", "route": "f", "question": "f", "reponse": "f",
    "discussion": "f", "dialogue": "m", "phrase": "f", "mot": "m", "verbe": "m",
    "conjugaison": "f", "projet": "m", "code": "m", "ordinateur": "m", "robot": "m",
    "chatbot": "m", "logique": "f", "mathematique": "f", "erreur": "f", "solution": "f",
    "montagne": "f", "riviere": "f", "cadeau": "m", "lettre": "f", "pomme": "f",
}

ADJECTIFS = {
    "grand", "petit", "beau", "belle", "joli", "vieux", "jeune", "bon",
    "mauvais", "noir", "noire", "blanc", "blanche", "rouge", "bleu", "bleue",
    "vert", "verte", "heureux", "triste", "rapide", "lent", "fort", "doux",
    "gentil", "mechant", "grande", "petite", "jolie", "sauvage", "calme",
    "magique", "immense", "gros", "grosse", "content", "contente", "fatigue",
    "sympa", "facile", "difficile", "simple", "complique", "perdu", "bloque",
    "utile", "clair", "propre", "coherent", "logique", "vrai", "faux",
}

# verbes réguliers connus (lemmes -er) : base du devineur
KNOWN_VERBS = set("""
manger aimer adorer detester preferer jouer donner parler discuter dialoguer regarder chercher trouver marcher penser
aider creer montrer ecouter travailler chanter danser rever voyager porter expliquer raconter questionner repondre
garder proteger gouverner raconter arriver entrer rester tomber passer
appeler demander habiter ecouter fermer ouvrir(x) laisser poser jeter lever
gagner perdre(x) monter descendre(x) commencer terminer continuer expliquer
adorer detester preferer rencontrer visiter acheter payer utiliser lancer installer coder developper vendre acheter corriger tester calculer compter additionner soustraire multiplier diviser apprendre comprendre analyser memoriser conjuguer discuter dialoguer
voler nager chanter danser sauter tomber briller couler mouiller arroser
eclairer rechauffer souffler naviguer galoper butiner enseigner soigner
cuisiner etudier gouverner regner commander combattre proteger transporter
""".split())
KNOWN_VERBS = {v for v in KNOWN_VERBS if "(x)" not in v}

# conjugaisons courantes → (lemme, personne, temps)
VERBES_CONJ = {}
def _vc(lemme, table):
    """table : liste de (forme, personne, temps)."""
    for forme, pers, temps in table:
        VERBES_CONJ[forme] = (lemme, pers, temps)

# présent des irréguliers essentiels
_vc("etre", [("suis",0,"présent"),("es",1,"présent"),("est",2,"présent"),
             ("sommes",3,"présent"),("etes",4,"présent"),("sont",5,"présent"),
             ("etait",2,"passé"),("etaient",5,"passé"),("sera",2,"futur")])
_vc("avoir", [("ai",0,"présent"),("as",1,"présent"),("a",2,"présent"),
              ("avons",3,"présent"),("avez",4,"présent"),("ont",5,"présent"),
              ("avait",2,"passé"),("aura",2,"futur")])
_vc("aller", [("vais",0,"présent"),("vas",1,"présent"),("va",2,"présent"),
              ("allons",3,"présent"),("allez",4,"présent"),("vont",5,"présent"),
              ("allait",2,"passé"),("ira",2,"futur")])
_vc("faire", [("fais",0,"présent"),("fait",2,"présent"),("faisons",3,"présent"),
              ("faites",4,"présent"),("font",5,"présent"),("faisait",2,"passé")])
_vc("prendre", [("prends",1,"présent"),("prend",2,"présent"),
                ("prenons",3,"présent"),("prennent",5,"présent"),("pris",2,"passé")])
_vc("voir", [("vois",1,"présent"),("voit",2,"présent"),("voient",5,"présent")])
_vc("vouloir", [("veux",1,"présent"),("veut",2,"présent"),("veulent",5,"présent")])
_vc("pouvoir", [("peux",1,"présent"),("peut",2,"présent"),("peuvent",5,"présent")])
_vc("courir", [("cours",1,"présent"),("court",2,"présent"),("courent",5,"présent")])
_vc("dire", [("dis",1,"présent"),("dit",2,"présent"),("disent",5,"présent")])
_vc("mettre", [("mets",1,"présent"),("met",2,"présent"),("mettent",5,"présent")])
_vc("partir", [("pars",1,"présent"),("part",2,"présent"),("partent",5,"présent")])
_vc("venir", [("viens",1,"présent"),("vient",2,"présent"),("viennent",5,"présent")])
_vc("dormir", [("dors",1,"présent"),("dort",2,"présent"),("dorment",5,"présent")])
_vc("lire", [("lis",1,"présent"),("lit",2,"présent"),("lisent",5,"présent")])
_vc("boire", [("bois",1,"présent"),("boit",2,"présent"),("boivent",5,"présent")])
_vc("ecrire", [("ecris",1,"présent"),("ecrit",2,"présent"),("ecrivent",5,"présent")])
_vc("attendre", [("attends",1,"présent"),("attend",2,"présent"),("attendent",5,"présent")])
_vc("repondre", [("reponds",1,"présent"),("repond",2,"présent"),("repondent",5,"présent")])
_vc("connaitre", [("connais",1,"présent"),("connait",2,"présent"),("connaissent",5,"présent")])
_vc("savoir", [("sais",1,"présent"),("sait",2,"présent"),("savent",5,"présent")])

PERSONNES = ["je", "tu", "il/elle", "nous", "vous", "ils/elles"]


# ════════════════════════════════════════════════════════════════
# 2. OUTILS
# ════════════════════════════════════════════════════════════════
def sans_accents(s):
    return "".join(c for c in unicodedata.normalize("NFD", s)
                   if unicodedata.category(c) != "Mn")


def tokeniser(texte):
    """Découpe en mots (apostrophes → tokens séparés), minuscule, sans accents."""
    t = sans_accents(texte.lower()).replace("'", " ").replace("\u2019", " ")
    t = t.replace("aujourd hui", "aujourdhui")
    return re.findall(r"[a-z0-9]+|[?!.]", t)


def deviner_verbe(tok):
    """Reconnaît une forme verbale. Contraint : verbe connu OU suffixe très
    verbal (ons/ez/ent) OU radical dont le lemme -er est connu."""
    if tok in VERBES_CONJ:
        return VERBES_CONJ[tok]
    if tok in NOMS or tok in ADJECTIFS or tok in PRONOMS_SUJET \
            or tok in DETERMINANTS or tok in ADVERBES:
        return None
    # présent groupe 1 régulier
    for suf, pers in [("ons", 3), ("ez", 4), ("ent", 5), ("es", 1), ("e", 2)]:
        if tok.endswith(suf) and len(tok) > len(suf) + 1:
            lemme = tok[:-len(suf)] + "er"
            sur = suf in ("ons", "ez")            # ces terminaisons sont sûres
            if sur or lemme in KNOWN_VERBS:
                return (lemme, pers, "présent")
            break
    # groupe 2 (-ir type finir)
    if tok.endswith("issent"):
        return (tok[:-6] + "ir", 5, "présent")
    if tok.endswith("it") and len(tok) > 3 and (tok[:-2] + "ir") in KNOWN_VERBS:
        return (tok[:-2] + "ir", 2, "présent")
    return None


def genre_nom(nom):
    if nom in NOMS:
        return NOMS[nom]
    if nom.endswith(("tion", "sion", "ette", "ee", "ie", "ure", "esse")):
        return "f"
    return "m"


# ════════════════════════════════════════════════════════════════
# 3. ANALYSE DE SENS
# ════════════════════════════════════════════════════════════════
class Sens:
    def analyser(self, texte):
        toks = tokeniser(texte)
        typ = self._type_phrase(texte, toks)
        # Une lettre "n" isolée peut être une faute de frappe de l'utilisateur.
        # On ne marque donc la négation que si un marqueur fort est présent
        # (pas/plus/jamais/rien...) ou si "ne/n" accompagne ce marqueur.
        marqueurs_forts = {"pas", "plus", "jamais", "rien", "personne",
                           "aucun", "aucune", "guere", "nullement"}
        negation = any(t in marqueurs_forts for t in toks)

        # localisation du verbe principal
        vi, vinfo = self._trouver_verbe(toks)
        res = {"phrase": texte.strip(), "type": typ, "negation": negation,
               "sujet": None, "verbe": None, "temps": None, "personne": None,
               "objet": None, "attribut": None, "complements": []}

        if vinfo is None:
            # pas de verbe : on tente un groupe nominal seul
            gn = self._groupe_nominal(toks, 0)
            if gn[0]:
                res["sujet"] = gn[0]
            return res

        lemme, pers, temps = vinfo
        res["verbe"], res["personne"], res["temps"] = lemme, pers, temps

        # --- SUJET : à gauche du verbe (on ignore la négation) ---
        gauche = [t for t in toks[:vi] if t not in NEGATIONS]
        pron = [t for t in gauche if t in PRONOMS_SUJET]
        if pron:
            res["sujet"] = pron[-1]
            res["personne"] = PRONOMS_SUJET[pron[-1]]
        else:
            texte_suj, _ = self._groupe_nominal(gauche, 0, jusqu=len(gauche))
            res["sujet"] = texte_suj or (gauche[-1] if gauche else None)

        # --- DROITE du verbe : objet / attribut / compléments ---
        i = vi + 1
        droite = toks
        while i < len(droite):
            mot = droite[i]
            if mot in (".", "!", "?"):
                i += 1
                continue
            if mot in NEGATIONS:
                i += 1
                continue
            if mot in PREPOSITIONS and mot not in DETERMINANTS:
                # complément prépositionnel
                role = ROLE_PREP.get(mot, "complément")
                gn, j = self._groupe_nominal(droite, i + 1)
                texte_comp = mot + " " + gn if gn else mot
                res["complements"].append({"role": role, "texte": texte_comp})
                i = j if j > i else i + 1
                continue
            if mot in DETERMINANTS or mot in NOMS or mot in PRONOMS_OBJET or self._nom_probable(mot):
                gn, j = self._groupe_nominal(droite, i)
                if gn:
                    # attribut si verbe d'état (être), sinon objet
                    if lemme == "etre":
                        res["attribut"] = gn
                    elif res["objet"] is None:
                        res["objet"] = gn
                    else:
                        res["complements"].append({"role": "complément",
                                                    "texte": gn})
                i = j if j > i else i + 1
                continue
            if mot in ADJECTIFS and lemme == "etre":
                res["attribut"] = (res["attribut"] + " " + mot
                                   if res["attribut"] else mot)
                i += 1
                continue
            if mot in ("tres", "si", "trop", "tout", "plutot", "assez"):
                i += 1                              # intensifieurs : ignorés
                continue
            if mot in ADVERBES:
                role = "temps" if mot in ("hier", "aujourdhui", "demain",
                                          "maintenant") else "manière"
                res["complements"].append({"role": role, "texte": mot})
                i += 1
                continue
            if lemme == "etre" and self._nom_probable(mot):
                res["attribut"] = (res["attribut"] + " " + mot
                                   if res["attribut"] else mot)
                i += 1
                continue
            i += 1
        return res

    # ---------- sous-analyses ----------
    def _type_phrase(self, texte, toks):
        if "?" in texte:
            return "question"
        if toks and toks[0] in INTERROGATIFS:
            return "question"
        # impératif : commence par un verbe sans sujet
        if toks:
            v = deviner_verbe(toks[0])
            if v and toks[0] not in PRONOMS_SUJET:
                if len(toks) == 1 or toks[1] not in PRONOMS_SUJET:
                    return "ordre"
        return "affirmation"

    def _trouver_verbe(self, toks):
        for i, t in enumerate(toks):
            if t in NEGATIONS or t in DETERMINANTS:
                continue
            v = deviner_verbe(t)
            if v:
                return i, v
        return -1, None

    def _groupe_nominal(self, toks, i, jusqu=None):
        """Lit un déterminant + (adj) + nom + (adj) à partir de i.
        Retourne (texte_du_groupe, index_apres)."""
        n = jusqu if jusqu is not None else len(toks)
        debut = i
        mots = []
        # déterminant
        if i < n and toks[i] in DETERMINANTS:
            mots.append(toks[i]); i += 1
        # adjectif antéposé
        while i < n and toks[i] in ADJECTIFS:
            mots.append(toks[i]); i += 1
        # nom (connu, ou mot non fonctionnel)
        if i < n and (toks[i] in NOMS or self._nom_probable(toks[i])):
            mots.append(toks[i]); i += 1
            # adjectifs postposés
            while i < n and toks[i] in ADJECTIFS:
                mots.append(toks[i]); i += 1
        elif i < n and toks[i] in PRONOMS_OBJET:
            mots.append(toks[i]); i += 1
        if not mots:
            return None, debut
        return " ".join(mots), i

    def _nom_probable(self, tok):
        return (tok not in DETERMINANTS and tok not in PREPOSITIONS
                and tok not in ADVERBES and tok not in NEGATIONS
                and tok not in PRONOMS_SUJET and tok not in PRONOMS_OBJET
                and tok not in INTERROGATIFS and not deviner_verbe(tok)
                and len(tok) > 1 and tok not in (".", "!", "?"))

    # ---------- rendu lisible ----------
    def resumer(self, r):
        lignes = [f"« {r['phrase']} »  [{r['type']}"
                  + (", négation" if r["negation"] else "") + "]"]
        if r["sujet"]:
            lignes.append(f"   sujet    : {r['sujet']}")
        if r["verbe"]:
            p = PERSONNES[r["personne"]] if r["personne"] is not None else "?"
            lignes.append(f"   verbe    : {r['verbe']} ({r['temps']}, {p})")
        if r["objet"]:
            lignes.append(f"   objet    : {r['objet']}")
        if r["attribut"]:
            lignes.append(f"   attribut : {r['attribut']}")
        for c in r["complements"]:
            lignes.append(f"   {c['role']:8s} : {c['texte']}")
        return "\n".join(lignes)


# ════════════════════════════════════════════════════════════════
# 4. DÉMO
# ════════════════════════════════════════════════════════════════
def demo():
    s = Sens()
    phrases = [
        "le chat noir mange la souris dans le jardin",
        "je ne mange pas de viande",
        "la princesse aime le vieux roi",
        "tu vas à l'école demain",
        "le chien court vite vers la maison",
        "elle est très heureuse aujourd'hui",
        "donne le ballon à ton ami",
        "qui a pris mon livre ?",
        "les enfants jouent dans le parc avec un ballon",
    ]
    for p in phrases:
        print(s.resumer(s.analyser(p)))
        print()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] not in ("demo",):
        print(Sens().resumer(Sens().analyser(" ".join(sys.argv[1:]))))
    else:
        demo()
