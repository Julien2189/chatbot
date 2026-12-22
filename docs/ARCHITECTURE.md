# Architecture — JLQ Chatbot Studio

## Objectif

Le projet est organisé comme un chatbot local français, simple à comprendre et extensible. La version stable évite les dépendances lourdes : pas besoin de PyTorch pour lancer le chatbot principal.

## Pipeline principal

Le point d'entrée est `main.py`, qui instancie `core.hybrid.Hybride`.

`Hybride.repondre(message)` suit cet ordre :

1. **Apprentissage naturel**  
   Phrases du type `si je te dis X, tu me reponds Y` ou `quand je dis X tu dois repondre Y`.

2. **Réponses apprises historiques**  
   Le bot cherche si une réponse a déjà été apprise dans l'ancien moteur `chatbot_fr.py`.

3. **Mémoire longue SQLite v1.8** avec `core.memory_db.MemoryDB`  
   Le bot cherche dans `data/jlq_memory.db` si une réponse validée existe déjà.

4. **Dialogue naturel + mémoire courte + culture générale** avec `core.dialogue.DialogueEngine`  
   Nom du bot, renommage, amitié, soutien, discussion simple, prénom utilisateur, derniers échanges, pays, monde, Terre, univers, religions.

5. **Mathématiques** avec `core.math_logic.MathLogic`  
   Calculs, pourcentages, moyennes, comparaisons.

6. **Conjugaison** avec `core.conjugation.ConjugationEngine`  
   Présent, futur simple, imparfait, passé composé.

7. **Reconnaissance floue v1.6/v1.7** avec `core.fuzzy_intents.FuzzyIntentEngine`  
   Cette couche lit `data/intents.json` et compare la phrase utilisateur à des exemples. Elle comprend mieux les fautes comme `tu t apel koment`, `tes qui`, `je compren pa`.

8. **Culture générale v1.7** avec `core.general_culture.GeneralCultureEngine`  
   Réponses simples et prudentes sur pays, monde, Terre, univers et religions depuis `data/general_culture.json`.

9. **Compréhension contextuelle** avec `core.comprehension.ComprehensionEngine`  
   Questions sur des faits déjà retenus : `qui aime Bob ?`, `où est le chat ?`.

10. **Intentions sociales historiques** avec `core.chatbot_fr.Chatbot`  
   Salutations, merci, identité, créateur, aide, etc.

11. **Base de savoir** avec `core.knowledge.Savoir`  
   Définitions simples et relations `est-un` / plausibilité.

12. **Analyse grammaticale** avec `core.sense.Sens`  
    Extraction sujet / verbe / objet / attribut / compléments.

13. **Journal des incompréhensions** avec `core.learning_log.MisunderstandingLog`  
    Si le bot bloque vraiment, il écrit la phrase dans `data/incomprehensions.jsonl`.

14. **Secours Qwen/Ollama v1.8** avec `core.ollama_bridge.OllamaBridge`  
    Si Ollama est lancé, le bot peut demander au modèle configuré dans `config/ollama.json`, puis proposer de retenir la réponse dans SQLite.

## Modules principaux

### `core/memory_db.py`

Nouveau en v1.8. Il fournit une mémoire longue SQLite :

- table `learned_answers` pour les réponses validées ;
- table `pending_answers` pour la dernière réponse Qwen en attente ;
- table `unknown_messages` pour les incompréhensions ;
- recherche exacte et recherche floue légère.

Base générée automatiquement :

```text
data/jlq_memory.db
```

### `core/ollama_bridge.py`

Nouveau en v1.8. Il appelle Ollama en local via HTTP.

Configuration :

```text
config/ollama.json
```

Le modèle peut être modifié sans toucher au code Python.

Commandes :

```bash
python main.py qwen "explique Angular simplement"
python main.py memory
```

### `core/fuzzy_intents.py`

Nouveau en v1.6. Il fournit :

- normalisation légère ;
- correction de fautes courantes ;
- comparaison par ressemblance de phrase ;
- comparaison par mots importants ;
- chargement de `data/intents.json`.

La commande suivante permet de tester cette couche :

```bash
python main.py intent "tu t apel koment"
```

### `data/intents.json`

Fichier modifiable par l'utilisateur. Exemple :

```json
{
  "ask_bot_name": {
    "threshold": 0.70,
    "patterns": ["tu t appelles comment", "tu t apel koment"]
  }
}
```

Tu peux ajouter des phrases dans `patterns` pour enrichir la compréhension sans modifier les fichiers Python.


### `core/general_culture.py`

Nouveau en v1.7. Il répond à des questions simples sur :

- pays et capitales ;
- monde ;
- Terre ;
- univers / espace ;
- religions, avec neutralité.

La commande suivante permet de tester cette couche :

```bash
python main.py culture "c est quoi la Terre"
```

### `data/general_culture.json`

Fichier modifiable par l'utilisateur. Tu peux ajouter un sujet avec :

```json
{
  "angular": {
    "threshold": 0.70,
    "aliases": ["angular"],
    "patterns": ["c est quoi angular", "tu connais angular"],
    "answer": "Angular est un framework TypeScript pour créer des applications web."
  }
}
```

### `core/dialogue.py`

Gère :

- prénom utilisateur ;
- nom du bot ;
- renommage ;
- amitié ;
- mémoire courte ;
- réponses naturelles aux petites phrases.

### `core/chatbot_fr.py`

Ancien moteur d'intentions :

- normalisation ;
- synonymes ;
- lemmatisation légère ;
- mémoire SQLite ;
- apprentissage `apprends: question => réponse`.

### `core/sense.py`

Analyse grammaticale simple : sujet, verbe, objet, attribut, compléments, question, ordre, négation.

### `core/comprehension.py`

Mémoire sémantique légère : le bot retient des faits simples pour répondre ensuite à `qui ?`, `que ?`, `où ?`, `comment ?`.

### `core/math_logic.py`

Calculs sûrs avec `ast`, sans `eval` direct.

### `core/conjugation.py`

Conjugaison simple de verbes courants et réguliers.

### `core/learning_log.py`

Journalise les phrases non comprises dans `data/incomprehensions.jsonl`. Ce fichier sert à repérer les formulations à ajouter dans `data/intents.json`.

## Mémoire : JSON ou SQLite ?

Le projet utilise les deux :

```text
JSON   → configuration, intentions, vocabulaire, culture générale écrite à la main
SQLite → mémoire vivante apprise pendant le chat
```

Pour Qwen/Ollama, la réponse n'est pas enregistrée automatiquement comme vérité. Elle est d'abord stockée en attente. Julien doit répondre `oui retiens` pour la valider.

## Dossier `experiments/`

Contient les anciennes expériences mini-LLM / transformer. Elles sont utiles pour apprendre, mais non nécessaires à la version stable.


## v2.2 — contrôle de qualité et correction

Le routeur privilégie maintenant les réponses locales fiables pour les sujets connus. Qwen est filtré avant affichage et avant mémorisation. La dernière réponse factuelle conserve une métadonnée de provenance (`culture`, `Qwen`, `SQLite`) afin que `mauvaise réponse` puisse supprimer ou corriger précisément l'apprentissage concerné.
