#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
════════════════════════════════════════════════════════════════════
  JLQ-Savoir — Base de connaissances & raisonnement sur le SENS
════════════════════════════════════════════════════════════════════

Donne au moteur une notion du *sens des mots* : non plus des étiquettes
(catégorie, rôle) mais des CONCEPTS reliés entre eux.

Pour chaque concept :
  • est_un      : hyperonymes (chat → mammifère → animal → être vivant)
  • proprietes  : caractéristiques (poilu, des griffes…)
  • actions     : ce qu'il fait typiquement (manger, chasser, dormir)
  • relations   : (action, cible) — chat mange/chasse souris

Le raisonnement permet de :
  • définir un mot à partir de ce qu'on sait (definir)
  • répondre « est-ce qu'un chat est un animal ? » (est_ce_que, transitif)
  • juger la PLAUSIBILITÉ d'une phrase sujet-verbe-objet
      « le chat mange la souris »  → cohérent (prédateur/proie)
      « la souris mange le chat »  → étonnant (rôles inversés)
  • lister ce qu'un concept peut faire (capacites, avec héritage)

Python pur, aucune dépendance. Extensible : ajoute des entrées dans SAVOIR.

Usage :  python jlq_savoir.py            # démonstration
"""

import re
import sys
import unicodedata


def norm(s):
    s = "".join(c for c in unicodedata.normalize("NFD", s.lower())
                if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9 ]", " ", s).strip()


# ════════════════════════════════════════════════════════════════
# BASE DE CONNAISSANCES  (clés sans accents ; textes libres accentués)
# ════════════════════════════════════════════════════════════════
SAVOIR = {
    "etre vivant": {"proprietes": ["vivant", "né et mortel"], "actions": ["naître", "mourir"]},
    "animal": {"est_un": ["etre vivant"], "proprietes": ["se déplace", "respire"],
               "actions": ["bouger", "manger", "dormir"]},
    "mammifere": {"est_un": ["animal"], "proprietes": ["poils", "sang chaud"]},
    "vegetal": {"est_un": ["etre vivant"], "proprietes": ["enraciné", "vert"],
                "actions": ["pousser"]},

    "chat": {"est_un": ["mammifere", "animal domestique"],
             "proprietes": ["poilu", "des griffes", "des moustaches"],
             "actions": ["ronronner", "chasser", "dormir", "miauler"],
             "relations": [("manger", "souris"), ("chasser", "souris"),
                           ("boire", "lait")]},
    "chien": {"est_un": ["mammifere", "animal domestique"],
              "proprietes": ["poilu", "fidèle"],
              "actions": ["aboyer", "courir", "garder"],
              "relations": [("garder", "maison"), ("chasser", "chat")]},
    "souris": {"est_un": ["mammifere", "rongeur"], "proprietes": ["petite", "rapide"],
               "actions": ["courir", "grignoter"],
               "relations": [("manger", "fromage")]},
    "rongeur": {"est_un": ["mammifere"], "proprietes": ["des incisives"]},
    "animal domestique": {"est_un": ["animal"], "proprietes": ["apprivoisé"]},
    "oiseau": {"est_un": ["animal"], "proprietes": ["des plumes", "des ailes", "un bec"],
               "actions": ["voler", "chanter", "pondre"],
               "relations": [("manger", "ver")]},
    "poisson": {"est_un": ["animal"], "proprietes": ["des nageoires", "des écailles"],
                "actions": ["nager"], "relations": [("vivre", "eau")]},
    "cheval": {"est_un": ["mammifere"], "proprietes": ["grand", "une crinière"],
               "actions": ["galoper", "hennir"], "relations": [("manger", "herbe")]},
    "vache": {"est_un": ["mammifere"], "proprietes": ["des cornes"],
              "actions": ["meugler", "brouter"], "relations": [("manger", "herbe"),
                                                               ("donner", "lait")]},
    "lion": {"est_un": ["mammifere", "felin"], "proprietes": ["une crinière", "féroce"],
             "actions": ["rugir", "chasser"], "relations": [("chasser", "gazelle")]},
    "felin": {"est_un": ["mammifere"], "proprietes": ["des griffes", "carnivore"]},
    "abeille": {"est_un": ["insecte"], "proprietes": ["rayée"],
                "actions": ["voler", "butiner"], "relations": [("faire", "miel")]},
    "insecte": {"est_un": ["animal"], "proprietes": ["six pattes"]},

    "humain": {"est_un": ["mammifere"], "proprietes": ["intelligent", "bipède"],
               "actions": ["parler", "penser", "travailler", "marcher", "manger"]},
    "homme": {"est_un": ["humain"]},
    "femme": {"est_un": ["humain"]},
    "enfant": {"est_un": ["humain"], "proprietes": ["jeune"],
               "actions": ["jouer", "apprendre"]},
    "roi": {"est_un": ["humain"], "proprietes": ["puissant", "une couronne"],
            "actions": ["gouverner", "régner", "commander"],
            "relations": [("gouverner", "royaume")]},
    "reine": {"est_un": ["humain"], "proprietes": ["puissante"], "actions": ["régner"]},
    "chevalier": {"est_un": ["humain"], "proprietes": ["courageux", "une armure"],
                  "actions": ["combattre", "protéger"],
                  "relations": [("protéger", "royaume"), ("combattre", "dragon")]},
    "princesse": {"est_un": ["humain"], "proprietes": ["noble"]},
    "professeur": {"est_un": ["humain"], "actions": ["enseigner", "expliquer"],
                   "relations": [("enseigner", "eleve")]},
    "eleve": {"est_un": ["humain"], "actions": ["apprendre", "étudier"]},
    "medecin": {"est_un": ["humain"], "actions": ["soigner"],
                "relations": [("soigner", "malade")]},
    "cuisinier": {"est_un": ["humain"], "actions": ["cuisiner"],
                  "relations": [("cuisiner", "repas")]},

    "fleur": {"est_un": ["vegetal"], "proprietes": ["colorée", "un parfum"]},
    "arbre": {"est_un": ["vegetal"], "proprietes": ["grand", "des feuilles"],
              "relations": [("donner", "fruit")]},
    "herbe": {"est_un": ["vegetal"]},
    "fruit": {"est_un": ["aliment", "vegetal"], "proprietes": ["sucré"]},
    "pomme": {"est_un": ["fruit"], "proprietes": ["ronde", "rouge"]},

    "voiture": {"est_un": ["vehicule"], "proprietes": ["des roues", "un moteur"],
                "actions": ["rouler", "transporter"], "relations": [("consommer", "essence")]},
    "velo": {"est_un": ["vehicule"], "proprietes": ["deux roues"], "actions": ["rouler"]},
    "avion": {"est_un": ["vehicule"], "proprietes": ["des ailes"], "actions": ["voler"]},
    "bateau": {"est_un": ["vehicule"], "actions": ["naviguer"], "relations": [("flotter", "eau")]},
    "vehicule": {"est_un": ["objet"], "actions": ["se déplacer", "transporter"]},
    "objet": {"proprietes": ["inanimé"]},
    "livre": {"est_un": ["objet"], "proprietes": ["des pages"],
              "relations": [("contenir", "histoire")]},
    "ordinateur": {"est_un": ["objet", "machine"], "actions": ["calculer", "afficher"],
                   "relations": [("exécuter", "programme")]},
    "machine": {"est_un": ["objet"], "proprietes": ["mécanique"]},
    "maison": {"est_un": ["objet", "batiment"], "proprietes": ["un toit", "des murs"]},
    "batiment": {"est_un": ["objet"], "proprietes": ["construit"]},

    "royaume": {"proprietes": ["un territoire gouverné par un roi"]},
    "dragon": {"est_un": ["animal", "creature"], "proprietes": ["immense", "des écailles"],
               "actions": ["voler", "cracher du feu"]},
    "creature": {"est_un": ["etre vivant"]},

    "aliment": {"est_un": ["objet"], "proprietes": ["comestible"]},
    "fromage": {"est_un": ["aliment"], "proprietes": ["fait de lait"]},
    "pain": {"est_un": ["aliment"], "proprietes": ["fait de farine"]},
    "lait": {"est_un": ["aliment", "liquide"], "proprietes": ["blanc"]},
    "eau": {"est_un": ["liquide"], "proprietes": ["transparente"],
            "relations": [("éteindre", "feu")]},
    "liquide": {"proprietes": ["coule"]},

    # éléments & phénomènes (pour causes/conséquences)
    "feu": {"proprietes": ["chaud", "lumineux"],
            "cause": [("brûler", "ce qu'il touche"), ("produire", "chaleur")]},
    "soleil": {"proprietes": ["chaud", "lumineux"],
               "cause": [("réchauffer", "la terre"), ("éclairer", "le jour")]},
    "pluie": {"est_un": ["phenomene"], "proprietes": ["humide"],
              "cause": [("mouiller", "le sol"), ("arroser", "les plantes")]},
    "neige": {"est_un": ["phenomene"], "proprietes": ["froide", "blanche"],
              "cause": [("recouvrir", "le sol")]},
    "vent": {"est_un": ["phenomene"], "cause": [("déplacer", "l'air")]},
    "glace": {"proprietes": ["froide", "solide"], "cause": [("geler", "l'eau")]},
    "phenomene": {"proprietes": ["naturel"]},
}

# familles de verbes (le raisonnement compare des lemmes canoniques)
MANGER = {"manger", "devorer", "grignoter", "avaler"}
CHASSER = {"chasser", "attraper", "poursuivre"}

# genre des concepts (pour des articles corrects)
FEMININS = {"souris", "maison", "fleur", "voiture", "reine", "princesse",
            "femme", "herbe", "creature", "couronne", "armure", "vache",
            "abeille", "pomme", "eau", "pluie", "neige", "glace", "machine",
            "gazelle"}

# toutes les actions connues de la base (pour juger l'invraisemblable)
def _actions_connues(base):
    a = set()
    for d in base.values():
        a.update(norm(x) for x in d.get("actions", []))
    return a


# ════════════════════════════════════════════════════════════════
# RAISONNEMENT
# ════════════════════════════════════════════════════════════════
class Savoir:
    def __init__(self, base=SAVOIR):
        self.base = base
        self.actions_connues = _actions_connues(base)

    def existe(self, concept):
        return norm(concept) in self.base

    def concept_dans(self, texte):
        """Trouve le premier concept connu mentionné dans un texte."""
        if not texte:
            return None
        mots = norm(texte).split()
        # essaie les mots (singulier approché) contre la base
        for m in mots:
            cand = m
            if cand not in self.base and cand.endswith("s"):
                cand = cand[:-1]              # pluriel → singulier
            if cand in self.base:
                return cand
        return None

    def hyperonymes(self, concept, vus=None):
        """Chaîne is-a transitive (chat → mammifère → animal → être vivant)."""
        concept = norm(concept)
        vus = vus or set()
        chaine = []
        for h in self.base.get(concept, {}).get("est_un", []):
            if h in vus:
                continue
            vus.add(h)
            chaine.append(h)
            chaine += self.hyperonymes(h, vus)
        return chaine

    def est_ce_que(self, a, b):
        """« a est-il un b ? » via la hiérarchie is-a."""
        a, b = norm(a), norm(b)
        if a == b:
            return True
        return b in self.hyperonymes(a)

    def proprietes(self, concept):
        """Propriétés propres + héritées des hyperonymes."""
        concept = norm(concept)
        props = list(self.base.get(concept, {}).get("proprietes", []))
        for h in self.hyperonymes(concept):
            for p in self.base.get(h, {}).get("proprietes", []):
                if p not in props:
                    props.append(p)
        return props

    def capacites(self, concept):
        """Actions propres + héritées (ce que le concept peut faire)."""
        concept = norm(concept)
        acts = list(self.base.get(concept, {}).get("actions", []))
        for h in self.hyperonymes(concept):
            for a in self.base.get(h, {}).get("actions", []):
                if a not in acts:
                    acts.append(a)
        return acts

    def relations(self, concept):
        concept = norm(concept)
        rels = list(self.base.get(concept, {}).get("relations", []))
        for h in self.hyperonymes(concept):
            rels += self.base.get(h, {}).get("relations", [])
        return rels

    def consequences(self, concept):
        """Ce que le concept PROVOQUE (feu → brûle ; pluie → mouille)."""
        concept = norm(concept)
        cons = list(self.base.get(concept, {}).get("cause", []))
        for h in self.hyperonymes(concept):
            cons += self.base.get(h, {}).get("cause", [])
        return cons

    def _conj3(self, inf):
        """Infinitif → 3e personne du singulier (présent)."""
        irr = {"produire": "produit", "éteindre": "éteint", "recouvrir": "recouvre",
               "faire": "fait", "donner": "donne", "contenir": "contient",
               "exécuter": "exécute"}
        if inf in irr:
            return irr[inf]
        if inf.endswith("er"):
            return inf[:-2] + "e"
        if inf.endswith("ir"):
            return inf[:-2] + "it"
        if inf.endswith("re"):
            return inf[:-2] + "t"
        return inf

    def expliquer(self, concept):
        """Phrase de cause à effet : « le feu brûle ce qu'il touche »."""
        c = self.concept_dans(concept) or norm(concept)
        cons = self.consequences(c)
        if not cons:
            return None
        bouts = [f"{self._conj3(v)} {cible}" for v, cible in cons]
        art = "le" if self._art_indef(c) == "un" else "la"
        return f"{art.capitalize()} {c} {', '.join(bouts)}."

    # ---------- définition en langage naturel ----------
    def definir(self, concept):
        concept = norm(concept)
        if concept not in self.base:
            return None
        hyper = self.base[concept].get("est_un", [])
        props = self.base[concept].get("proprietes", [])
        acts = self.capacites(concept)
        art = self._art_indef(concept)
        phrase = f"{art.capitalize()} {concept}"
        if hyper:
            phrase += f", c'est {self._art_indef(hyper[0])} {hyper[0]}"
        phrase += "."
        if props:
            phrase += f" Caractéristiques : {', '.join(props[:4])}."
        if acts:
            phrase += f" Il peut {', '.join(acts[:4])}."
        return phrase

    def _art_indef(self, mot):
        return "une" if norm(mot) in FEMININS else "un"

    # ---------- plausibilité d'une action ----------
    def plausibilite(self, sujet, verbe, objet):
        """Juge « sujet verbe objet ». Retourne (verdict, explication)."""
        s = self.concept_dans(sujet) if sujet else None
        o = self.concept_dans(objet) if objet else None
        v = norm(verbe) if verbe else None
        if not s or not v:
            return None

        rels_s = self.relations(s)
        # 1) relation connue exacte
        for (rv, rc) in rels_s:
            if norm(rv) == v and (o is None or rc == o):
                return ("cohérent",
                        f"c'est cohérent : {self._art_indef(s)} {s} peut {rv} "
                        f"{self._art_indef(rc)} {rc}")
        # 2) inversion prédateur/proie
        if o and v in MANGER | CHASSER:
            for (rv, rc) in self.relations(o):
                if rc == s and norm(rv) in MANGER | CHASSER:
                    return ("étonnant",
                            f"c'est étonnant : normalement c'est {self._art_indef(o)} "
                            f"{o} qui se fait {rv}, pas l'inverse")
        # 3) action dans les capacités (héritées)
        if v in [norm(a) for a in self.capacites(s)]:
            return ("plausible",
                    f"{self._art_indef(s)} {s} peut effectivement {verbe}")
        # 4) manger/chasser un être vivant = plausible par défaut
        if o and v in MANGER | CHASSER and self.est_ce_que(o, "etre vivant"):
            return ("plausible", f"un {s} peut chasser ou manger un autre être vivant")
        # 5) action connue ailleurs mais pas pour ce concept → douteux
        if v in self.actions_connues and v not in [norm(a) for a in self.capacites(s)]:
            return ("douteux",
                    f"je n'associe pas « {verbe} » à {self._art_indef(s)} {s}")
        return None


# ════════════════════════════════════════════════════════════════
# DÉMO
# ════════════════════════════════════════════════════════════════
def demo():
    sav = Savoir()
    print("— Définitions —")
    for c in ["chat", "roi", "voiture", "dragon"]:
        print("  •", sav.definir(c))
    print("\n— Est-ce que… ? —")
    for a, b in [("chat", "animal"), ("chat", "vegetal"), ("roi", "humain"),
                 ("voiture", "etre vivant"), ("dragon", "animal")]:
        print(f"  • un {a} est-il un {b} ? → {'oui' if sav.est_ce_que(a,b) else 'non'}")
    print("\n— Plausibilité —")
    for s, v, o in [("le chat", "manger", "la souris"),
                    ("la souris", "manger", "le chat"),
                    ("le chevalier", "protéger", "le royaume"),
                    ("le poisson", "voler", "")]:
        r = sav.plausibilite(s, v, o)
        verdict = f"[{r[0]}] {r[1]}" if r else "je ne sais pas juger"
        print(f"  • « {s} {v} {o} ».  → {verdict}")


    print("\n— Causes & conséquences —")
    for c in ["feu", "pluie", "soleil", "glace"]:
        print("  •", sav.expliquer(c))
    print("\n— Concepts connus :", len(sav.base), "—")


if __name__ == "__main__":
    demo()
