# Installer et utiliser Ollama/Qwen avec JLQ

## 1. Installer Ollama

Installe Ollama sur ton PC, puis vérifie dans un terminal :

```bash
ollama --version
```

## 2. Installer un modèle Qwen

Installe le modèle que tu veux utiliser, par exemple :

```bash
ollama pull qwen3:0.6b
```

Tu peux aussi utiliser un modèle Qwen 2.5 ou Qwen 3 plus gros si ton PC le supporte.

## 3. Modifier la config JLQ

Ouvre :

```text
config/ollama.json
```

Et mets le même nom que le modèle installé :

```json
"model": "qwen3:0.6b"
```

## 4. Lancer JLQ

```bash
python main.py
```

Puis teste :

```text
demande a qwen explique ce qu est Angular
```

Si la réponse te plaît :

```text
oui retiens
```

La réponse sera enregistrée dans SQLite.
