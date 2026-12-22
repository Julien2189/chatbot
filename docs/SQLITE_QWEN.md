# SQLite + Qwen/Ollama — v2.1

## Idée

JLQ essaie d'abord de répondre avec ses propres couches : intentions, dialogue, maths, conjugaison, culture générale, compréhension floue.

S'il ne comprend pas, si sa réponse locale est trop vague, ou si tu écris explicitement :

```text
demande a qwen ta question
qwen: ta question
```

il envoie la question au modèle local configuré dans `config/ollama.json`.

## Apprentissage validé

Qwen ne modifie pas son cerveau. JLQ apprend en stockant la réponse dans SQLite.

Fonctionnement :

```text
1. Julien pose une question.
2. JLQ demande à Qwen/Ollama.
3. Qwen répond.
4. JLQ met la réponse en attente.
5. Julien dit : oui retiens.
6. JLQ enregistre dans data/jlq_memory.db.
```

Si Julien dit `non`, la réponse est oubliée.

## Fichiers

```text
core/ollama_bridge.py   # appel HTTP vers Ollama
core/memory_db.py       # tables SQLite + recherche de réponse
config/ollama.json      # host, modèle, température, timeout
data/jlq_memory.db      # créé automatiquement
```

## Changer le modèle

Dans `config/ollama.json`, modifie :

```json
"model": "qwen3:0.6b"
```

Tu peux mettre le nom exact du modèle installé dans Ollama sur ton PC.

Exemples possibles selon ce que tu as installé :

```json
"model": "qwen2.5:0.5b"
"model": "qwen2.5:1.5b"
"model": "qwen3:0.6b"
"model": "qwen3:1.7b"
```

## Commandes utiles

Dans le chat :

```text
demande a qwen explique Angular simplement
oui retiens
qu est ce que tu as appris
stats memoire
```

Dans le terminal :

```bash
python main.py qwen "explique Angular simplement"
python main.py memory
```

## Voir la base SQLite

Python intègre déjà SQLite avec `sqlite3`.

Pour ouvrir la base visuellement, installe DB Browser for SQLite et ouvre :

```text
data/jlq_memory.db
```

Tables principales :

```text
learned_answers   # réponses validées
pending_answers   # dernière réponse Qwen en attente de validation
unknown_messages  # phrases que JLQ n'a pas comprises
```


## Correction v1.9 : Qwen appelé quand la réponse locale est faible

Avant, une phrase comme :

```text
parle moi de politique ?
```

pouvait produire une réponse du type :

```text
Bonne question — je comprends ta question, mais je ne sais pas.
```

Le bot considérait cette phrase comme une réponse terminée, donc il ne demandait pas à Qwen.

Depuis la v1.9, ces réponses sont détectées comme faibles. Si Ollama fonctionne, JLQ demande Qwen automatiquement et propose ensuite de mémoriser la réponse :

```text
D'après Qwen (qwen3:0.6b) :
...

Tu veux que je retienne cette réponse dans ma mémoire SQLite ?
```

Réglages dans `config/ollama.json` :

```json
"auto_fallback": true,
"show_auto_fallback_errors": true
```


## Contrôle qualité v2.1

Avant de placer une réponse dans `pending_answers`, JLQ vérifie qu'elle n'est pas une présentation du modèle, une question de relance ou une instruction de mémorisation. Une réponse politique n'est pas mémorisée par défaut.

Commandes utiles :

```text
as tu enregistré ?
oublie la réponse sur lfi
nettoie les mauvaises réponses
```

Au démarrage, les anciennes réponses Qwen contenant des marqueurs connus comme `Je suis Maurice`, `Quel est ton sujet` ou `Retiens` sont supprimées automatiquement.
