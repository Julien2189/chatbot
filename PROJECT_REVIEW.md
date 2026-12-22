# Project Review — JLQ Chatbot Studio v2.3

## Avis rapide

La v2.3 rend l'intégration Ollama nettement plus robuste : Qwen ne reçoit plus l'identité de Maurice, ses réponses sont filtrées, une seconde tentative est possible et les mauvaises réponses ne sont plus mémorisées.

## Points forts

- Structure claire : `core/`, `data/`, `config/`, `docs/`, `tests/`.
- Pas de dépendance Python lourde pour lancer la version principale.
- SQLite intégré à Python, donc pas besoin de MySQL.
- Ollama/Qwen optionnel : le bot reste utilisable sans modèle local.
- Réponse Qwen filtrée puis validée avant mémorisation : les sorties méta ou hors sujet sont rejetées.
- Tests : 74 tests unitaires OK + batterie NLU 22/22 OK.

## Limites

- Ce n'est pas un vrai entraînement de Qwen : Qwen ne change pas ses poids.
- JLQ apprend via mémoire externe SQLite, pas par réentraînement neuronal.
- La compréhension locale reste limitée aux règles/intents/sens déjà codés.
- Si Ollama n'est pas lancé ou si le modèle n'est pas installé, la partie Qwen ne répond pas.

## Prochaine étape logique

Une prochaine version pourrait ajouter :

- une interface GUI pour voir/modifier la mémoire SQLite ;
- une validation plus fine : catégorie, correction de la réponse, suppression ;
- une recherche sémantique plus intelligente dans les réponses apprises ;
- un bouton `demander à Qwen` dans l'interface Tkinter.


## Évaluation v2.3

La v2.3 corrige une faiblesse structurelle importante : les réponses locales factuelles sont désormais prioritaires pour les sujets connus et le modèle Qwen 0.6B est traité comme une aide incertaine, pas comme une source automatiquement fiable. La boucle de retour utilisateur (`mauvaise réponse` puis `la bonne réponse est ...`) rend enfin la mémoire SQLite corrigeable.
