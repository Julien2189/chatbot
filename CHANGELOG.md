# Changelog

## 2.3.0 — Isolation des sujets Qwen

- Suppression des exemples LFI/RN/Mars du prompt système global.
- Qwen doit répondre uniquement au sujet demandé.
- Rejet automatique des associations parasites entre France, politique, Mars, LFI, RN et Macron.
- Réponse locale fiable ajoutée pour la France.
- Le contexte envoyé à Qwen ne contient plus la date ni le sujet précédent.
- Nouvelle validation éditée : `oui juste cette réponse : ...`.
- Tests de non-mélange des sujets ajoutés.

## 2.2.0 — Mars, correction utilisateur et filtre Qwen renforcé

- Corrige le faux positif `planète → monde` qui produisait une réponse sur le monde pour Mars.
- Ajoute un sujet Mars local avec distinction entre la planète et le mois.
- Utilise le contexte `Univers/espace` pour comprendre que `et Mars ?` parle de la planète.
- Ajoute des réponses locales stables pour Macron, LFI et RN afin d'éviter les hallucinations du modèle 0.6B.
- Ajoute la classification locale `LFI : gauche` et `RN : extrême droite/droite radicale`, avec prudence sur les étiquettes.
- Rejette les répétitions, les faux développements de sigles, la confusion Mars/mois et les définitions absurdes de noms propres.
- Exige `oui retiens` pour valider une réponse ; un simple `oui` ne sauvegarde plus.
- Ajoute `mauvaise réponse`, `c'est faux`, `non` et `la bonne réponse est ...` pour corriger SQLite.
- Ajoute la suppression d'une réponse SQLite précise par identifiant.
- Contrôle sémantiquement les anciennes réponses Qwen au démarrage et supprime celles qui sont manifestement mauvaises.
- Température Ollama abaissée à `0.05` pour limiter les inventions du petit modèle.
- Tests unitaires : 70/70 OK + batterie NLU 22/22 OK.

## 2.1.0 — contrôle qualité Qwen et nettoyage SQLite

- Utilise `/api/chat` avec un vrai message système séparé de la question utilisateur.
- Désactive le mode de réflexion avec `think: false` par défaut.
- N'envoie plus le nom du bot, le prénom utilisateur ni les anciennes réponses Qwen au modèle.
- Rejette les réponses parasites : `Je suis Maurice`, `Quel est ton sujet`, `Retiens`, annonces de mémorisation, réponses trop courtes ou hors sujet.
- Effectue une deuxième tentative avec une consigne stricte lorsque la première réponse est mauvaise.
- Fournit une réponse locale minimale pour RN, LFI, politique, trous noirs, Qwen et Macron si le petit modèle échoue.
- Ne propose plus de mémoriser automatiquement les sujets politiques quand `learn_volatile_facts` vaut `false`.
- Nettoie au démarrage les anciennes mauvaises réponses Qwen déjà présentes dans SQLite.
- Ajoute `as tu enregistré ?`, `oublie la réponse sur ...` et `nettoie les mauvaises réponses`.
- Corrige `qui es Macron ?`, `quel parti ? LFI ?` et la faute `rassemblement nationnal`.
- Tests unitaires : 62/62 OK + batterie NLU 22/22 OK.


## 2.0.0 — contexte, routage Qwen et faits SQLite

- Corrige `parle-moi de politique` : la demande est maintenant envoyée à Qwen au lieu d'être mal découpée.
- Nettoie les commandes comme `demande à qwen de parle de politique`.
- Ajoute les questions de suivi : `et les trous noirs ?`.
- Ajoute un sujet courant (`last_topic`) dans la mémoire de dialogue.
- Corrige `qui est le président ?` : le bot demande désormais le pays.
- Les fonctions politiques actuelles ne sont pas mémorisées automatiquement depuis Qwen.
- Ajoute une table SQLite `semantic_facts` pour les faits simples donnés par l'utilisateur.
- Corrige `Macron est le président de la France` : sujet, relation et pays sont conservés correctement.
- Améliore le prompt Ollama : réponse directe, sans présentation parasite.
- Ajoute un contexte court des derniers échanges à Qwen.

## v1.9.0 — Fallback Qwen automatique corrigé

- Correction du bug où le bot répondait « je comprends ta question » sans appeler Qwen.
- Ajout d’une détection des réponses faibles : `je ne sais pas`, `je n’ai pas la réponse`, `je comprends ta question`, `reformule`, etc.
- Quand une réponse locale est trop vague, JLQ demande automatiquement à Qwen/Ollama si `auto_fallback` est activé.
- Ajout d’une réponse claire pour `et si tu sais pas ?`.
- Ajout des options `auto_fallback` et `show_auto_fallback_errors` dans `config/ollama.json`.
- Tests unitaires : 49/49 OK + batterie NLU 22/22 OK.

## v1.8.0 — SQLite + Qwen/Ollama + apprentissage validé

- Ajout de `core/memory_db.py` pour la mémoire longue SQLite.
- Ajout de `core/ollama_bridge.py` pour demander de l'aide à Ollama/Qwen en local.
- Ajout de `config/ollama.json` pour changer facilement le modèle (`qwen2.5`, `qwen3`, etc.).
- Création automatique de `data/jlq_memory.db`.
- Nouvelle logique : réponse Qwen en attente → validation par `oui retiens` → stockage SQLite.
- Commandes de chat : `demande a qwen ...`, `qwen: ...`, `oui retiens`, `non`, `qu est ce que tu as appris`, `stats memoire`.
- Commandes terminal : `python main.py qwen "..."` et `python main.py memory`.
- Ajout de `docs/SQLITE_QWEN.md` et `docs/INSTALL_OLLAMA_QWEN.md`.
- Tests unitaires : 47/47 OK + batterie NLU 22/22 OK.

## v1.7.0 — Culture générale + compréhension thématique

- Ajout de `core/general_culture.py`.
- Ajout de `data/general_culture.json` pour enrichir les sujets sans toucher au code.
- Nouveaux thèmes : pays, monde, Terre, univers, espace, religions.
- Réponses neutres et prudentes sur la religion : le bot explique sans déclarer qu'une croyance est vraie ou fausse.
- Ajout de la commande `python main.py culture "c est quoi la Terre"`.
- Ajout de variantes floues dans `data/intents.json` : `tu connais les pays`, `c est quoi l univers`, `dieu existe`, etc.
- Correction : `combien de pays dans le monde ?` n'est plus pris pour un calcul vide.
- Correction : `c est quoi un dragon ?` est reconnu comme une définition même sans apostrophe.
- Ajout de `docs/APPRENDRE_MODELES_IA.md`.
- Tests unitaires : 44/44 OK + batterie NLU 22/22 OK.

## v1.6.0 — Compréhension floue + vocabulaire externe

- Ajout de `core/fuzzy_intents.py` pour reconnaître des phrases proches ou mal orthographiées.
- Ajout de `data/intents.json` : intentions enrichissables sans toucher au code Python.
- Ajout de `data/vocabulary.json` : vocabulaire rangé par thème.
- Ajout de `core/learning_log.py` : les phrases vraiment incomprises sont journalisées dans `data/incomprehensions.jsonl`.
- Nouvelles compréhensions : `tu t apel koment`, `tes qui`, `je mapelle Julien`, `moi ses Julien`, `qu es que tu peux fair`, `je compren pa`, `tu conai angular`.
- Apprentissage naturel enrichi : `quand je dis X tu dois repondre Y`.
- Nouvelle commande : `python main.py intent "phrase"` pour voir l'intention floue détectée.
- Tests unitaires : 39/39 OK + batterie NLU 22/22 OK.


## v1.5 — Compréhension tolérante

- Correction de `qui es tu` et `es tu un bot ?`.
- Reconnaissance de `je m appel Julien`, `je m appelle Julien`, `moi c est Julien`.
- Réponse courte `Julien` mémorisée si le bot vient de demander le prénom.
- `tu connais la conjugaison` ne déclenche plus une fausse demande de conjuguer `connais`.
- Ajout de réponses simples pour politique, maths, code et connaissances générales.
- Meilleure réponse sur les phrases incomplètes comme `je suis`.


## v1.4.0 — Mémoire courte de discussion

- Ajout d'une mémoire courte des derniers échanges dans `core/dialogue.py`.
- Le bot mémorise les derniers messages utilisateur/bot dans `data/dialogue_memory.json`.
- Correction de la boucle `ça va et toi` : le bot ne redemande plus `Et toi ?` quand l'utilisateur a déjà répondu.
- Ajout de questions de mémoire : `qu'est-ce que je viens de dire ?`, `résume notre discussion`, `de quoi on parlait ?`.
- Ajout des variantes de renommage au futur : `tu t appelleras Robert`, `tu t appelera Robert`.
- `core/hybrid.py` enregistre maintenant chaque réponse via une sortie centralisée.
- Tests unitaires mis à jour : 23/23 OK.

## v1.3.0 — Dialogue naturel et correction je/tu

- Le bot comprend maintenant les questions de nom mal formulées : `tu t appel comment ?`, `comment tu t appelles ?`.
- Le bot peut être renommé en conversation : `je vais t appeler Robert`, `je t appelle Robert`, `ton nom est Robert`.
- Correction des phrases d'amitié avec fautes/pluriels : `tu es mon amis N`, `je suis ton amis`.
- Correction des reformulations avec `je/tu` : `je suis ton ami` devient `tu es mon ami`, pas `je est`.
- La négation ne se déclenche plus sur une simple lettre `N` tapée par erreur.
- Ajout de tests unitaires pour ces cas.

## v1.2.0 — Dialogue, amitié et conjugaison

- Ajout de `core/conjugation.py`.
- Ajout de `core/dialogue.py`.
- Le bot répond à `est-ce que tu es mon ami ?`, `tu es mon ami`, `c'est mon ami ?`.
- Le bot peut conjuguer des verbes simples : présent, futur simple, imparfait, passé composé.
- La compréhension répond aux questions oui/non sur des faits retenus : `Bob est mon ami ?`.
- Lexique enrichi : mots de dialogue, projet, code, robot, chatbot, conjugaison, question, réponse, etc.
- Démo, README, architecture et tests mis à jour.

## v1.1.0 — Logique mathématique + compréhension contextuelle

- Ajout de `core/math_logic.py`.
- Calculs arithmétiques sûrs via `ast`.
- Pourcentages, moyenne, somme, minimum, maximum, comparaisons et tables de multiplication.
- Ajout de `core/comprehension.py`.
- Mémoire sémantique légère sujet/verbe/objet/compléments.
- Réponses contextuelles à `qui ?`, `que ?`, `où ?`, `comment ?`.
- Nouvelles commandes `python main.py math ...` et `python main.py understand ...`.

## v1.0.0 — Nettoyage initial

- Structure `core/`, `gui/`, `data/`, `tests/`, `docs/`, `experiments/`.
- Point d'entrée `main.py`.
- Interface Tkinter.
- Conservation des anciennes expérimentations dans `experiments/`.
- Tests de base.
