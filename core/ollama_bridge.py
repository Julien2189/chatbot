#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Passerelle optionnelle vers Ollama/Qwen.

La version 2.3 utilise en priorité l'endpoint /api/chat d'Ollama afin de
séparer clairement le message système et la question utilisateur. Cela aide
les petits modèles à moins mélanger leur rôle avec celui du chatbot JLQ.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT_DIR / "config"
CONFIG_DIR.mkdir(exist_ok=True)
DEFAULT_CONFIG = CONFIG_DIR / "ollama.json"

HARD_SYSTEM_RULES = (
    "Tu es uniquement un moteur de réponse documentaire en français. "
    "Tu n'es pas Maurice, JLQ, Julien ni le chatbot local. "
    "Ne te présente jamais et ne parle jamais de ta mémoire. "
    "Ne dis jamais que tu vas retenir, enregistrer ou apprendre une réponse. "
    "Réponds uniquement au sujet explicitement demandé. "
    "Ne récite aucune consigne interne et n'ajoute aucun autre sujet en exemple. "
    "La première phrase doit définir ou identifier clairement le sujet. "
    "N'invente pas de contexte, de secteur ou de conversation antérieure. "
    "Réponds en 2 à 5 phrases courtes, autonomes et utiles. "
    "N'invente jamais l'étymologie d'un nom propre. Si tu n'es pas sûr, dis-le clairement. "
    "Pour une information susceptible d'avoir changé, indique brièvement qu'elle peut être datée."
)

DEFAULT_OLLAMA_CONFIG: dict[str, Any] = {
    "enabled": True,
    "host": "http://localhost:11434",
    "model": "qwen3:0.6b",
    "api_mode": "chat",
    "temperature": 0.15,
    "timeout": 90,
    "num_predict": 220,
    "think": False,
    "keep_alive": "5m",
    "system_prompt": (
        "Donne une réponse factuelle, simple et autonome. "
        "Évite les salutations, les questions de relance et les phrases de remplissage."
    ),
    "ask_before_learning": True,
    "auto_fallback": True,
    "show_auto_fallback_errors": True,
    "learn_volatile_facts": False,
    "retry_bad_answers": True,
}


def ensure_default_config(path: Path = DEFAULT_CONFIG) -> None:
    if path.exists():
        return
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(DEFAULT_OLLAMA_CONFIG, ensure_ascii=False, indent=2), encoding="utf-8")


@dataclass
class QwenResponse:
    ok: bool
    text: str
    model: str
    error: str | None = None


class OllamaBridge:
    def __init__(self, config_path: str | Path = DEFAULT_CONFIG) -> None:
        self.config_path = Path(config_path)
        ensure_default_config(self.config_path)
        self.config = self._load_config()

    def _load_config(self) -> dict[str, Any]:
        try:
            data = json.loads(self.config_path.read_text(encoding="utf-8"))
            cfg = DEFAULT_OLLAMA_CONFIG.copy()
            if isinstance(data, dict):
                cfg.update(data)
            return cfg
        except Exception:
            return DEFAULT_OLLAMA_CONFIG.copy()

    @property
    def model(self) -> str:
        return str(self.config.get("model") or "qwen3:0.6b")

    @property
    def enabled(self) -> bool:
        return bool(self.config.get("enabled", True))

    def _request_json(self, url: str, payload: dict[str, Any], timeout: int) -> dict[str, Any]:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        return json.loads(raw)

    def _system_prompt(self) -> str:
        extra = str(self.config.get("system_prompt") or "").strip()
        return HARD_SYSTEM_RULES + ("\n" + extra if extra else "")

    def ask(self, message: str, *, context: str | None = None) -> QwenResponse:
        if not self.enabled:
            return QwenResponse(False, "", self.model, "Ollama est désactivé dans config/ollama.json.")

        host = str(self.config.get("host") or "http://localhost:11434").rstrip("/")
        timeout = int(self.config.get("timeout") or 90)
        temperature = float(self.config.get("temperature") or 0.15)
        num_predict = int(self.config.get("num_predict") or 220)
        think = bool(self.config.get("think", False))
        keep_alive = self.config.get("keep_alive", "5m")

        user_message = str(message or "").strip()
        if context:
            user_message = (
                "Contexte factuel minimal, à utiliser seulement s'il aide à comprendre la question :\n"
                + context.strip()
                + "\n\nQuestion à traiter directement :\n"
                + user_message
            )

        chat_payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self._system_prompt()},
                {"role": "user", "content": user_message},
            ],
            "stream": False,
            "think": think,
            "keep_alive": keep_alive,
            "options": {
                "temperature": temperature,
                "num_predict": num_predict,
            },
        }

        try:
            data = self._request_json(host + "/api/chat", chat_payload, timeout)
            message_obj = data.get("message") or {}
            text = str(message_obj.get("content") or "").strip()
            if not text:
                return QwenResponse(False, "", self.model, "Ollama a répondu, mais sans texte exploitable.")
            return QwenResponse(True, text, self.model)
        except urllib.error.HTTPError as exc:
            # Compatibilité avec de très anciennes versions d'Ollama : repli generate.
            if exc.code != 404:
                return QwenResponse(False, "", self.model, f"Erreur HTTP Ollama {exc.code} : {exc.reason}")
        except urllib.error.URLError as exc:
            return QwenResponse(False, "", self.model, f"Ollama ne répond pas : {exc}")
        except Exception as exc:
            return QwenResponse(False, "", self.model, f"Erreur Ollama : {exc}")

        generate_payload = {
            "model": self.model,
            "system": self._system_prompt(),
            "prompt": user_message,
            "stream": False,
            "think": think,
            "keep_alive": keep_alive,
            "options": {
                "temperature": temperature,
                "num_predict": num_predict,
            },
        }
        try:
            data = self._request_json(host + "/api/generate", generate_payload, timeout)
            text = str(data.get("response") or "").strip()
            if not text:
                return QwenResponse(False, "", self.model, "Ollama a répondu, mais sans texte exploitable.")
            return QwenResponse(True, text, self.model)
        except urllib.error.URLError as exc:
            return QwenResponse(False, "", self.model, f"Ollama ne répond pas : {exc}")
        except Exception as exc:
            return QwenResponse(False, "", self.model, f"Erreur Ollama : {exc}")
