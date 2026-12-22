#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Mémoire longue SQLite pour JLQ Chatbot Studio.

Cette mémoire sert à stocker ce que le bot apprend pendant la discussion,
notamment les réponses proposées par Qwen/Ollama puis validées par Julien.

Important :
- JSON = configuration/vocabulaire/intents écrits à la main ;
- SQLite = mémoire vivante : questions/réponses, validation, historique d'usage.
"""
from __future__ import annotations

import sqlite3
import unicodedata
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)
DEFAULT_MEMORY_DB = DATA_DIR / "jlq_memory.db"


def normalize_text(text: str) -> str:
    """Normalise une question pour la recherche en mémoire."""
    text = text or ""
    text = "".join(
        c for c in unicodedata.normalize("NFD", text.lower())
        if unicodedata.category(c) != "Mn"
    )
    text = text.replace("'", " ").replace("’", " ")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


@dataclass
class LearnedAnswer:
    id: int
    question: str
    normalized_question: str
    answer: str
    source: str = "manual"
    model: str | None = None
    category: str | None = None
    validated: int = 1
    use_count: int = 0


class MemoryDB:
    """Petite couche SQLite simple et robuste."""

    def __init__(self, db_path: str | Path = DEFAULT_MEMORY_DB) -> None:
        self.db_path = db_path
        self._conn = sqlite3.connect(str(db_path))
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass

    def __del__(self) -> None:
        self.close()

    def _init_schema(self) -> None:
        cur = self._conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS learned_answers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                question TEXT NOT NULL,
                normalized_question TEXT NOT NULL,
                answer TEXT NOT NULL,
                source TEXT DEFAULT 'manual',
                model TEXT,
                category TEXT,
                validated INTEGER DEFAULT 1,
                use_count INTEGER DEFAULT 0,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_learned_normalized ON learned_answers(normalized_question)"
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_learned_validated ON learned_answers(validated)"
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS pending_answers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                question TEXT NOT NULL,
                normalized_question TEXT NOT NULL,
                answer TEXT NOT NULL,
                source TEXT DEFAULT 'qwen',
                model TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS unknown_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                message TEXT NOT NULL,
                normalized_message TEXT NOT NULL,
                meta TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS semantic_facts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                subject TEXT NOT NULL,
                normalized_subject TEXT NOT NULL,
                relation TEXT NOT NULL,
                normalized_relation TEXT NOT NULL,
                object TEXT NOT NULL,
                normalized_object TEXT NOT NULL,
                source TEXT DEFAULT 'user',
                verified INTEGER DEFAULT 0,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(normalized_subject, normalized_relation, normalized_object)
            )
            """
        )
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_facts_relation_object "
            "ON semantic_facts(normalized_relation, normalized_object)"
        )
        self._conn.commit()

    # ---------- réponses apprises ----------
    def add_answer(
        self,
        question: str,
        answer: str,
        *,
        source: str = "manual",
        model: str | None = None,
        category: str | None = None,
        validated: bool = True,
    ) -> int:
        nq = normalize_text(question)
        if not nq or not answer.strip():
            raise ValueError("Question ou réponse vide.")
        cur = self._conn.cursor()
        # Remplace la réponse exacte normalisée pour éviter les doublons inutiles.
        cur.execute(
            "SELECT id FROM learned_answers WHERE normalized_question = ? ORDER BY validated DESC, id DESC LIMIT 1",
            (nq,),
        )
        row = cur.fetchone()
        if row:
            cur.execute(
                """
                UPDATE learned_answers
                SET question = ?, answer = ?, source = ?, model = ?, category = ?,
                    validated = ?, updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (question, answer.strip(), source, model, category, 1 if validated else 0, row["id"]),
            )
            self._conn.commit()
            return int(row["id"])
        cur.execute(
            """
            INSERT INTO learned_answers
            (question, normalized_question, answer, source, model, category, validated)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (question, nq, answer.strip(), source, model, category, 1 if validated else 0),
        )
        self._conn.commit()
        return int(cur.lastrowid)

    def find_answer(
        self,
        question: str,
        *,
        validated_only: bool = True,
        min_score: float = 0.86,
    ) -> LearnedAnswer | None:
        nq = normalize_text(question)
        if not nq:
            return None
        cur = self._conn.cursor()
        where = "WHERE validated = 1" if validated_only else ""
        cur.execute(
            f"SELECT * FROM learned_answers {where} ORDER BY use_count DESC, id DESC LIMIT 500"
        )
        rows = list(cur.fetchall())
        if not rows:
            return None

        # 1) Exact normalisé.
        for row in rows:
            if row["normalized_question"] == nq:
                self._increment_use(int(row["id"]))
                return self._row_to_answer(row)

        # 2) Ressemblance floue, volontairement assez stricte.
        best_row = None
        best_score = 0.0
        words = set(nq.split())
        for row in rows:
            rq = row["normalized_question"]
            score = SequenceMatcher(None, nq, rq).ratio()
            row_words = set(rq.split())
            if words and row_words:
                overlap = len(words & row_words) / max(len(words | row_words), 1)
                score = max(score, (score * 0.65) + (overlap * 0.35))
            if score > best_score:
                best_score = score
                best_row = row
        if best_row is not None and best_score >= min_score:
            self._increment_use(int(best_row["id"]))
            return self._row_to_answer(best_row)
        return None

    def _increment_use(self, answer_id: int) -> None:
        self._conn.execute(
            "UPDATE learned_answers SET use_count = use_count + 1, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
            (answer_id,),
        )
        self._conn.commit()

    def _row_to_answer(self, row: sqlite3.Row) -> LearnedAnswer:
        return LearnedAnswer(
            id=int(row["id"]),
            question=row["question"],
            normalized_question=row["normalized_question"],
            answer=row["answer"],
            source=row["source"],
            model=row["model"],
            category=row["category"],
            validated=int(row["validated"]),
            use_count=int(row["use_count"]),
        )

    def list_answers(self, limit: int = 10, *, validated_only: bool = True) -> list[LearnedAnswer]:
        cur = self._conn.cursor()
        where = "WHERE validated = 1" if validated_only else ""
        cur.execute(
            f"SELECT * FROM learned_answers {where} ORDER BY updated_at DESC, id DESC LIMIT ?",
            (limit,),
        )
        return [self._row_to_answer(r) for r in cur.fetchall()]



    def last_answer(self) -> LearnedAnswer | None:
        """Retourne la dernière réponse validée, sans modifier son compteur."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM learned_answers WHERE validated = 1 "
            "ORDER BY updated_at DESC, id DESC LIMIT 1"
        )
        row = cur.fetchone()
        return self._row_to_answer(row) if row else None

    def delete_answer_by_id(self, answer_id: int) -> int:
        """Supprime une réponse précise et retourne 1 si elle existait."""
        cur = self._conn.cursor()
        cur.execute("DELETE FROM learned_answers WHERE id = ?", (int(answer_id),))
        self._conn.commit()
        return int(cur.rowcount or 0)

    def delete_answers_matching(self, query: str, *, min_score: float = 0.55) -> int:
        """Supprime les apprentissages proches d'un sujet donné."""
        nq = normalize_text(query)
        if not nq:
            return 0
        cur = self._conn.cursor()
        cur.execute("SELECT id, normalized_question FROM learned_answers")
        to_delete: list[int] = []
        qwords = set(nq.split())
        for row in cur.fetchall():
            rq = row["normalized_question"]
            rwords = set(rq.split())
            score = SequenceMatcher(None, nq, rq).ratio()
            overlap = len(qwords & rwords) / max(len(qwords), 1) if qwords else 0.0
            if nq in rq or rq in nq or max(score, overlap) >= min_score:
                to_delete.append(int(row["id"]))
        if not to_delete:
            return 0
        cur.executemany("DELETE FROM learned_answers WHERE id = ?", [(i,) for i in to_delete])
        self._conn.commit()
        return len(to_delete)

    def purge_bad_answers(self, markers: Iterable[str]) -> int:
        """Supprime les réponses Qwen clairement méta, vides ou corrompues."""
        normalized_markers = [normalize_text(m) for m in markers if normalize_text(m)]
        cur = self._conn.cursor()
        cur.execute("SELECT id, answer, source FROM learned_answers")
        to_delete: list[int] = []
        for row in cur.fetchall():
            if str(row["source"] or "").lower() != "qwen":
                continue
            answer = normalize_text(row["answer"] or "")
            if len(answer) < 12 or any(marker in answer for marker in normalized_markers):
                to_delete.append(int(row["id"]))
        if not to_delete:
            return 0
        cur.executemany("DELETE FROM learned_answers WHERE id = ?", [(i,) for i in to_delete])
        self._conn.commit()
        return len(to_delete)

    # ---------- faits sémantiques simples ----------
    def add_fact(
        self,
        subject: str,
        relation: str,
        object_value: str,
        *,
        source: str = "user",
        verified: bool = False,
    ) -> int:
        ns = normalize_text(subject)
        nr = normalize_text(relation)
        no = normalize_text(object_value)
        if not ns or not nr or not no:
            raise ValueError("Fait incomplet.")
        cur = self._conn.cursor()
        cur.execute(
            """
            SELECT id FROM semantic_facts
            WHERE normalized_subject = ? AND normalized_relation = ? AND normalized_object = ?
            """,
            (ns, nr, no),
        )
        row = cur.fetchone()
        if row:
            cur.execute(
                """
                UPDATE semantic_facts
                SET subject = ?, relation = ?, object = ?, source = ?, verified = ?,
                    updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (subject.strip(), relation.strip(), object_value.strip(), source, 1 if verified else 0, row["id"]),
            )
            self._conn.commit()
            return int(row["id"])
        cur.execute(
            """
            INSERT INTO semantic_facts
            (subject, normalized_subject, relation, normalized_relation, object, normalized_object, source, verified)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (subject.strip(), ns, relation.strip(), nr, object_value.strip(), no, source, 1 if verified else 0),
        )
        self._conn.commit()
        return int(cur.lastrowid)

    def find_fact(
        self,
        *,
        relation: str,
        object_value: str | None = None,
        subject: str | None = None,
    ) -> dict[str, Any] | None:
        nr = normalize_text(relation)
        clauses = ["normalized_relation = ?"]
        params: list[str] = [nr]
        if object_value:
            clauses.append("normalized_object = ?")
            params.append(normalize_text(object_value))
        if subject:
            clauses.append("normalized_subject = ?")
            params.append(normalize_text(subject))
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM semantic_facts WHERE " + " AND ".join(clauses) +
            " ORDER BY updated_at DESC, id DESC LIMIT 1",
            params,
        )
        row = cur.fetchone()
        return dict(row) if row else None

    def list_facts(self, limit: int = 10) -> list[dict[str, Any]]:
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM semantic_facts ORDER BY updated_at DESC, id DESC LIMIT ?",
            (limit,),
        )
        return [dict(row) for row in cur.fetchall()]

    # ---------- réponse en attente de validation ----------
    def save_pending(
        self,
        question: str,
        answer: str,
        *,
        source: str = "qwen",
        model: str | None = None,
    ) -> int:
        self.clear_pending()
        nq = normalize_text(question)
        cur = self._conn.cursor()
        cur.execute(
            """
            INSERT INTO pending_answers (question, normalized_question, answer, source, model)
            VALUES (?, ?, ?, ?, ?)
            """,
            (question, nq, answer.strip(), source, model),
        )
        self._conn.commit()
        return int(cur.lastrowid)

    def get_pending(self) -> dict[str, Any] | None:
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM pending_answers ORDER BY id DESC LIMIT 1")
        row = cur.fetchone()
        return dict(row) if row else None

    def clear_pending(self) -> None:
        self._conn.execute("DELETE FROM pending_answers")
        self._conn.commit()

    def validate_pending(self) -> LearnedAnswer | None:
        pending = self.get_pending()
        if not pending:
            return None
        answer_id = self.add_answer(
            pending["question"],
            pending["answer"],
            source=pending.get("source") or "qwen",
            model=pending.get("model"),
            validated=True,
        )
        self.clear_pending()
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM learned_answers WHERE id = ?", (answer_id,))
        row = cur.fetchone()
        return self._row_to_answer(row) if row else None

    # ---------- incompréhensions ----------
    def record_unknown(self, message: str, meta: str | None = None) -> None:
        nm = normalize_text(message)
        if not nm:
            return
        self._conn.execute(
            "INSERT INTO unknown_messages (message, normalized_message, meta) VALUES (?, ?, ?)",
            (message, nm, meta),
        )
        self._conn.commit()

    def stats(self) -> dict[str, int]:
        cur = self._conn.cursor()
        cur.execute("SELECT COUNT(*) FROM learned_answers WHERE validated = 1")
        learned = int(cur.fetchone()[0])
        cur.execute("SELECT COUNT(*) FROM learned_answers WHERE validated = 0")
        unvalidated = int(cur.fetchone()[0])
        cur.execute("SELECT COUNT(*) FROM unknown_messages")
        unknown = int(cur.fetchone()[0])
        cur.execute("SELECT COUNT(*) FROM pending_answers")
        pending = int(cur.fetchone()[0])
        cur.execute("SELECT COUNT(*) FROM semantic_facts")
        facts = int(cur.fetchone()[0])
        return {
            "learned": learned,
            "unvalidated": unvalidated,
            "unknown": unknown,
            "pending": pending,
            "facts": facts,
        }
