# Apprendre à entraîner des modèles IA

Ce document donne une feuille de route simple pour Julien.

## 1. Ne commence pas par entraîner un gros LLM

Pour JLQ Chatbot Studio, le plus rentable est d'abord :

1. intentions JSON ;
2. vocabulaire par thème ;
3. réponses attendues ;
4. journal des phrases incomprises ;
5. petits classifieurs d'intentions plus tard.

Entraîner un vrai grand modèle demande beaucoup de données, de puissance GPU et de nettoyage.

## 2. Sites utiles

- Hugging Face Learn : cours sur Transformers, datasets, tokenizers et fine-tuning.
- Hugging Face Datasets : pour trouver des jeux de données.
- Kaggle Datasets : pour trouver des datasets d'intentions chatbot.
- OpenClassrooms : bases IA / machine learning en français.
- Elements of AI : très bon cours gratuit pour les bases.
- FUN MOOC : cours francophones sur l'IA.
- Rasa : framework open-source de chatbot/NLU avec intentions et entités.

## 3. Feuille de route pratique pour ton bot

### Étape A — intentions

Créer beaucoup d'exemples dans `data/intents.json` :

```json
{
  "ask_bot_name": {
    "threshold": 0.70,
    "patterns": [
      "tu t appelles comment",
      "tu t apel koment",
      "c quoi ton nom"
    ]
  }
}
```

### Étape B — connaissances

Ajouter des réponses dans `data/general_culture.json` :

```json
{
  "angular": {
    "threshold": 0.70,
    "aliases": ["angular", "framework angular"],
    "patterns": ["c est quoi angular", "tu connais angular"],
    "answer": "Angular est un framework TypeScript pour créer des applications web."
  }
}
```

### Étape C — dataset maison

Créer un CSV :

```csv
phrase,intention
"tu t appelles comment",ask_bot_name
"c quoi ton nom",ask_bot_name
"je mapelle julien",give_user_name
"c est quoi la terre",topic_earth
```

### Étape D — modèle léger

Quand tu as 500 à 2000 phrases propres, tu peux entraîner un petit classifieur :

- TF-IDF + LogisticRegression avec scikit-learn ;
- ou fine-tuning CamemBERT/BERT avec Hugging Face.

## 4. Règle d'or

Un bot comprend mieux avec des exemples propres qu'avec un énorme fichier sale.

Commence par 20 intentions avec 20 phrases chacune : 400 phrases bien rangées, c'est déjà très utile.
