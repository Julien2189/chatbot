# JLQ Chatbot Studio

**Version actuelle : v2.3 — isolation des sujets Qwen, culture locale et mémoire SQLite.**

JLQ Chatbot Studio est un chatbot français local en Python. Il combine des règles lisibles, une mémoire SQLite et un modèle Ollama/Qwen utilisé en secours. La v2.3 empêche le petit modèle Qwen de mélanger des sujets sans rapport, par exemple France, LFI, RN, Mars et Univers dans une même réponse.

## Nouveautés v2.3

- Le prompt global ne contient plus d'exemples politiques ou astronomiques pouvant être récités hors sujet.
- `parle moi de la France` reçoit une réponse locale fiable sans appeler Qwen.
- Les réponses Qwen contenant des entités non demandées sont rejetées.
- La date et le sujet précédent ne sont plus injectés automatiquement dans chaque appel Ollama.
- Une réponse Qwen rejetée n'est jamais placée en attente dans SQLite.
- Tu peux remplacer une proposition avant sauvegarde avec :

```text
oui juste cette réponse : La France est un pays en Europe.
```

Dans ce cas, seul ton texte est enregistré.

## Ce qu'il sait faire

- discuter en terminal ou avec une petite interface Tkinter ;
- reconnaître des intentions : salutations, humeur, aide, identité, capacités, etc. ;
- tolérer des fautes courantes : `tu t apel koment`, `tes qui`, `je mapelle julien`, `qu es que tu peux fair` ;
- retenir ton prénom, son nom, les derniers échanges et quelques faits simples ;
- éviter les boucles du style `ça va et toi` → `Et toi ?` ;
- faire des calculs, pourcentages, moyennes, comparaisons ;
- conjuguer des verbes simples ;
- analyser sujet / verbe / objet / lieu ;
- apprendre des réponses personnalisées ;
- répondre simplement à des questions sur les pays, le monde, la Terre, l'univers et les religions ;
- demander à Qwen/Ollama quand le bot local bloque ;
- mettre la réponse de Qwen en attente, puis l'enregistrer dans SQLite seulement si tu valides ;
- retrouver ensuite les réponses apprises sans redemander à Qwen ;
- enregistrer les phrases vraiment incomprises dans `data/incomprehensions.jsonl`.

## Lancement rapide

Depuis le dossier du projet :

```bash
python main.py
```

ou selon ton installation :

```bash
python3 main.py
```

## Commandes utiles

```bash
python main.py demo
python main.py test
python main.py gui
python main.py sense "le chat noir mange la souris dans le jardin"
python main.py math "combien font 2 + 3 * 4 ?"
python main.py understand "le robot transporte le colis avec une pince"
python main.py conjugue "aimer au présent"
python main.py intent "tu t apel koment"
python main.py culture "c est quoi la Terre"
python main.py qwen "explique Angular simplement"
python main.py memory
```

Dans le chat terminal, tu peux écrire :

```text
sens: le chat noir mange la souris dans le jardin
math: 10% de 250
conjugue: être au futur
compris: le robot transporte le colis avec une pince
```

## Qwen/Ollama + SQLite v2.2

La v1.8 ajoute une mémoire longue SQLite pour les réponses apprises avec Qwen/Ollama.

Fichiers ajoutés :

```text
core/memory_db.py        # mémoire longue SQLite
core/ollama_bridge.py   # passerelle vers Ollama/Qwen
config/ollama.json      # modèle Ollama configurable
data/jlq_memory.db      # créé automatiquement au lancement
```

Le chatbot principal fonctionne toujours sans Ollama. Si Ollama n'est pas lancé, le bot reste utilisable avec ses règles locales.

> **Important :** `qwen3:0.6b` est très léger et peut encore halluciner. La v2.2 filtre davantage ses réponses, mais un modèle comme `qwen3:1.7b`, `qwen2.5:1.5b` ou plus grand donnera généralement de meilleurs résultats si ton PC le permet.


### Fallback Qwen automatique v1.9

La v1.9 corrige un problème important : avant, certaines phrases comme `parle moi de politique ?` donnaient une réponse locale vague du style `je comprends ta question`, donc Qwen n’était jamais appelé.

Maintenant, si la réponse locale contient une formulation faible comme `je ne sais pas`, `je n’ai pas la réponse`, `je comprends ta question` ou `reformule`, le bot tente automatiquement Qwen/Ollama.

Tu peux régler ça dans `config/ollama.json` :

```json
"auto_fallback": true,
"show_auto_fallback_errors": true
```

Si Ollama n’est pas lancé, le bot te le dit clairement au lieu de faire semblant.


### Contrôle des réponses Qwen v2.1

La v2.1 corrige les réponses parasites observées avec les très petits modèles :

```text
Je suis Maurice, mon chatbot local.
Quel est ton sujet ?
Retiens.
D'accord, je retiens cette réponse.
```

Le programme utilise maintenant l'endpoint `/api/chat`, désactive le mode de réflexion dans la configuration, n'envoie plus l'identité de Maurice à Qwen et vérifie la réponse avant de la proposer.

Si la première réponse est hors sujet, JLQ essaie une deuxième consigne plus stricte. Si elle reste mauvaise, il donne une réponse locale minimale et **ne l'enregistre pas**.

Les sujets politiques ne sont pas mémorisés automatiquement par défaut :

```json
"learn_volatile_facts": false
```

Nouvelles commandes de mémoire :

```text
as tu enregistré ?
oublie la réponse sur rn
nettoie les mauvaises réponses
qu est ce que tu as appris
stats memoire
```

Au démarrage, les anciennes réponses Qwen contenant des formules comme `Je suis Maurice`, `Quel est ton sujet` ou `Retiens` sont supprimées automatiquement de SQLite.

### Configurer le modèle

Ouvre :

```text
config/ollama.json
```

Puis modifie la ligne :

```json
"model": "qwen3:0.6b"
```

Tu peux mettre le modèle installé sur ton PC, par exemple un modèle Qwen 2.5 ou Qwen 3. `qwen3:0.6b` reste très léger ; pour des réponses françaises plus fiables, essaie `qwen3:1.7b` ou un modèle plus grand si ton PC le permet.

### Utilisation dans le chat

```text
Toi > demande a qwen c est quoi Angular
Bot > Réponse de Qwen (...) : Angular est...
Bot > Tu veux que je retienne cette réponse dans ma mémoire SQLite ? Réponds « oui retiens » ou « non ».

Toi > oui retiens
Bot > D'accord 🙂 J'ai enregistré cette réponse dans ma mémoire SQLite.

Toi > c est quoi Angular
Bot > Angular est...
```

### Commandes utiles

```text
demande a qwen ta question
qwen: ta question
oui retiens
non
qu est ce que tu as appris
stats memoire
```

Depuis le terminal :

```bash
python main.py qwen "explique les composants Angular"
python main.py memory
```

### Pourquoi SQLite ?

Le JSON reste idéal pour les intentions et le vocabulaire que tu modifies à la main. SQLite est mieux pour la mémoire vivante, car le bot peut chercher, dater, valider, modifier et compter les réponses apprises.

## Exemples v1.7

```text
Toi > tu t apel koment ?
Bot > Je m'appelle JLQ 🙂

Toi > je mapelle julien
Bot > Enchanté Julien ! Je retiens ton prénom.

Toi > tes qui ?
Bot > Je suis JLQ, ton chatbot local...

Toi > qu es que tu peux fair ?
Bot > Je peux discuter simplement, retenir ton prénom, garder une mémoire courte...

Toi > je compren pa
Bot > Pas de souci, on reprend doucement...

Toi > tu conai angular
Bot > Oui 🙂 Je peux parler de code : Python, JavaScript, TypeScript, Angular...

Toi > combien de pays dans le monde ?
Bot > On parle souvent d'environ 195 pays dans le monde...

Toi > c est quoi la Terre ?
Bot > La Terre est notre planète...

Toi > parle moi de l univers
Bot > L'Univers contient tout ce qui existe physiquement...

Toi > c est quoi une religion ?
Bot > Une religion est un ensemble de croyances...

Toi > quelle est la vraie religion ?
Bot > Je peux expliquer les religions de façon neutre, mais je ne peux pas déclarer qu'une religion est la seule vraie.
```

## Culture générale v1.7

La v1.7 ajoute :

```text
core/general_culture.py
data/general_culture.json
```

Tu peux enrichir `data/general_culture.json` avec de nouveaux sujets, exemples et réponses sans toucher au moteur principal.

Exemples à tester :

```text
tu connais les pays
combien de pays dans le monde ?
quelle est la capitale de la France ?
c est quoi la Terre ?
la Terre est plate ?
c est quoi l univers ?
c est quoi une religion ?
dieu existe ?
quelle est la vraie religion ?
c est quoi l islam ?
```

## Ajouter du vocabulaire sans modifier Python

La v1.6/v1.7 utilise plusieurs fichiers importants :

```text
data/intents.json
data/vocabulary.json
data/general_culture.json
```

`data/intents.json` contient des exemples de phrases par intention. Exemple :

```json
{
  "ask_bot_name": {
    "threshold": 0.70,
    "patterns": [
      "tu t appelles comment",
      "tu t apel koment",
      "comment tu t apelle",
      "c quoi ton nom"
    ]
  }
}
```

Tu peux ajouter tes propres phrases dans `patterns`, relancer le bot, et il comprendra mieux.

## Apprentissage manuel pendant le chat

Tu peux apprendre une réponse naturelle :

```text
quand je dis salut poto tu dois repondre salut Julien
```

Ensuite :

```text
Toi > salut poto
Bot > salut julien
```

Ancienne syntaxe toujours disponible :

```text
apprends: qui est julien => Julien est le créateur du projet JLQ.
```

## Logique mathématique

```text
combien font 2 + 3 * 4 ?
calcule deux plus trois fois quatre
10% de 250
moyenne de 12, 14 et 16
est-ce que 2 + 2 = 4 ?
table de 7
```

## Conjugaison

```text
conjugue le verbe aimer
conjugue être au présent
conjugue finir au futur
conjugue répondre à l'imparfait
```

## Structure

```text
JLQ-Chatbot-Studio/
├── main.py
├── core/
│   ├── chatbot_fr.py        # intentions historiques + mémoire SQLite
│   ├── fuzzy_intents.py     # compréhension floue v1.6 depuis data/intents.json
│   ├── dialogue.py          # dialogue naturel, prénom, nom du bot, mémoire courte
│   ├── learning_log.py      # journal des phrases incomprises
│   ├── general_culture.py   # pays, monde, Terre, univers, religions
│   ├── memory_db.py         # mémoire longue SQLite v1.8
│   ├── ollama_bridge.py     # passerelle Ollama/Qwen v1.8
│   ├── sense.py             # analyse sujet/verbe/objet
│   ├── knowledge.py         # base de savoir
│   ├── math_logic.py        # calculs sûrs
│   ├── conjugation.py       # conjugaison simple
│   ├── comprehension.py     # mémoire sémantique
│   └── hybrid.py            # fusion de toutes les couches
├── data/
│   ├── intents.json         # exemples d'intentions modifiables
│   ├── vocabulary.json      # vocabulaire rangé par thème
│   ├── general_culture.json # culture générale modifiable
│   └── ...                  # mémoires SQLite/JSON générées automatiquement
├── config/
│   └── ollama.json          # modèle Qwen/Ollama configurable
├── gui/
├── tests/
├── docs/
└── experiments/
```

## Tests

```bash
python main.py test
```

ou :

```bash
python -m unittest discover -s tests
```

Résultat attendu v2.2 : **70 tests unitaires OK** + batterie NLU **22/22 OK**.

## Limite importante

Ce chatbot est un moteur local à règles + mémoire + reconnaissance floue + mini base de culture générale. Avec la v2.1, il peut demander de l'aide à un modèle local via Ollama/Qwen, mais Qwen ne se réentraîne pas : c'est JLQ qui retient les réponses validées dans SQLite.



## Nouveautés v2.1

- passage de la passerelle Ollama à `/api/chat` avec rôles `system` et `user` séparés ;
- `think: false` pour éviter les sorties de raisonnement inutiles ;
- suppression du nom du bot et de l'historique Qwen dans le contexte envoyé au modèle ;
- deuxième tentative automatique lorsque la première réponse est hors sujet ;
- rejet des réponses comme `Je suis Maurice`, `Quel est ton sujet ?`, `Retiens` ;
- aucune mémorisation des réponses politiques par défaut ;
- correction de `qui es Macron ?`, `quel parti ? LFI ?`, `as tu enregistrer ?` ;
- correction de `rassemblement nationnal` vers `Rassemblement national (RN)` ;
- nettoyage automatique des anciennes mauvaises réponses Qwen dans SQLite ;
- commandes pour vérifier, supprimer ou nettoyer les apprentissages.

## Nouveautés v2.0

Le bot sait maintenant mieux router les demandes générales vers Qwen :

```text
Toi > parle moi de politique
Bot > D'après Qwen (...) : ...

Toi > parle moi de l univers
Bot > ...
Toi > et les trous noirs
Bot > D'après Qwen (...) : ...
```

Il comprend aussi les faits relationnels simples et les stocke dans SQLite :

```text
Toi > Macron est le président de la France
Bot > Je le retiens comme une information donnée par toi, sans la considérer comme vérifiée en direct.
```

Pour les fonctions politiques actuelles, le bot précise que Qwen peut être daté car Ollama n'a pas forcément accès à Internet.


## Validation d’une réponse corrigée

Quand une réponse Qwen contient une partie utile et des éléments hors sujet :

```text
Toi > oui juste cette réponse : La France est un pays en Europe.
Bot > J’ai enregistré uniquement ta version dans SQLite.
```

Le bot n’enregistre alors pas le texte original de Qwen.
#   c h a t b o t  
 