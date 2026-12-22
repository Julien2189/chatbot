#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Journal des phrases mal comprises.

Le but est simple : quand le bot bloque vraiment, il garde la phrase dans
``data/incomprehensions.jsonl``. Ensuite tu peux relire ce fichier et ajouter
les phrases dans ``data/intents.json`` ou apprendre une réponse avec :

    si je te dis X, tu me reponds Y
"""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
DEFAULT_LOG = DATA_DIR / "incomprehensions.jsonl"


class MisunderstandingLog:
    def __init__(self, path: str | Path | None = DEFAULT_LOG) -> None:
        self.path = Path(path) if path else None

    def add(self, message: str, reason: str = "fallback", meta: dict[str, Any] | None = None) -> None:
        if not self.path or not message.strip():
            return
        self.path.parent.mkdir(exist_ok=True)
        item = {
            "date": datetime.now().isoformat(timespec="seconds"),
            "message": message,
            "reason": reason,
            "meta": meta or {},
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
