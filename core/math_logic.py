#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Logique mathématique sûre pour JLQ Chatbot Studio.

Objectif : permettre au bot de répondre à des calculs simples sans utiliser
`eval` directement. Le module traduit des phrases françaises courantes en
expressions mathématiques, puis les évalue via `ast` avec une liste blanche.

Exemples pris en charge :
- combien font 2 + 3 * 4
- calcule deux plus trois fois quatre
- 10% de 250
- moyenne de 12, 14 et 16
- est-ce que 2 + 2 = 4 ?
- table de 7
"""
from __future__ import annotations

import ast
import math
import operator
import re
import unicodedata
from dataclasses import dataclass
from typing import Callable


@dataclass
class MathResult:
    kind: str
    value: float | bool | list[str]
    expression: str = ""
    explanation: str = ""


def _strip_accents(text: str) -> str:
    return "".join(
        c for c in unicodedata.normalize("NFD", text.lower())
        if unicodedata.category(c) != "Mn"
    )


def _format_number(value: float | int) -> str:
    if isinstance(value, bool):
        return "vrai" if value else "faux"
    if isinstance(value, int) or abs(value - int(value)) < 1e-12:
        return str(int(value))
    # 10 chiffres utiles, puis nettoyage des zéros inutiles.
    return f"{value:.10g}".replace(".", ",")


# Vocabulaire volontairement simple : le but est de comprendre des calculs
# de conversation, pas de remplacer SymPy.
UNITS = {
    "zero": 0, "un": 1, "une": 1, "deux": 2, "trois": 3, "quatre": 4,
    "cinq": 5, "six": 6, "sept": 7, "huit": 8, "neuf": 9,
    "dix": 10, "onze": 11, "douze": 12, "treize": 13, "quatorze": 14,
    "quinze": 15, "seize": 16,
}
TENS = {
    "vingt": 20, "trente": 30, "quarante": 40, "cinquante": 50,
    "soixante": 60,
}
NUMBER_WORDS = set(UNITS) | set(TENS) | {"et"}


class SafeEvaluator(ast.NodeVisitor):
    """Évalue uniquement une expression arithmétique autorisée."""

    BIN_OPS: dict[type, Callable[[float, float], float]] = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
    }
    UNARY_OPS: dict[type, Callable[[float], float]] = {
        ast.UAdd: operator.pos,
        ast.USub: operator.neg,
    }
    FUNCTIONS: dict[str, Callable[..., float]] = {
        "sqrt": math.sqrt,
        "racine": math.sqrt,
        "abs": abs,
        "round": round,
        "arrondi": round,
        "min": min,
        "max": max,
    }

    def visit_Expression(self, node: ast.Expression) -> float:
        return self.visit(node.body)

    def visit_Constant(self, node: ast.Constant) -> float:
        if isinstance(node.value, (int, float)):
            return float(node.value)
        raise ValueError("constante interdite")

    def visit_BinOp(self, node: ast.BinOp) -> float:
        op_type = type(node.op)
        if op_type not in self.BIN_OPS:
            raise ValueError("opérateur interdit")
        left = self.visit(node.left)
        right = self.visit(node.right)
        if op_type is ast.Pow and abs(right) > 12:
            raise ValueError("puissance trop grande")
        return float(self.BIN_OPS[op_type](left, right))

    def visit_UnaryOp(self, node: ast.UnaryOp) -> float:
        op_type = type(node.op)
        if op_type not in self.UNARY_OPS:
            raise ValueError("opérateur unaire interdit")
        return float(self.UNARY_OPS[op_type](self.visit(node.operand)))

    def visit_Call(self, node: ast.Call) -> float:
        if not isinstance(node.func, ast.Name) or node.func.id not in self.FUNCTIONS:
            raise ValueError("fonction interdite")
        args = [self.visit(arg) for arg in node.args]
        return float(self.FUNCTIONS[node.func.id](*args))

    def generic_visit(self, node):  # noqa: ANN001
        raise ValueError(f"élément interdit : {type(node).__name__}")


class MathLogic:
    KEYWORDS = {
        "combien", "calcule", "calculer", "resultat", "font", "fait",
        "plus", "moins", "fois", "multiplie", "multiplication", "divise",
        "division", "pourcent", "pourcentage", "moyenne", "somme", "total",
        "minimum", "maximum", "table", "racine", "carre", "puissance",
    }

    def looks_like_math(self, text: str) -> bool:
        t = _strip_accents(text)
        if re.search(r"\d\s*[%+\-*/x×÷^=<>]", t):
            return True
        words = set(re.findall(r"[a-z]+", t))
        return bool(words & self.KEYWORDS)

    def answer(self, text: str) -> str | None:
        if not self.looks_like_math(text):
            return None
        try:
            result = self.calculate(text)
        except Exception as exc:
            return f"Je vois une demande de calcul, mais je n'arrive pas à l'évaluer proprement ({exc})."
        return self.render(result)

    def calculate(self, text: str) -> MathResult:
        t = self._prepare(text)

        table = self._try_table(t)
        if table:
            return table

        percent = self._try_percentage(t)
        if percent:
            return percent

        stat = self._try_statistics(t)
        if stat:
            return stat

        rule_three = self._try_rule_of_three(t)
        if rule_three:
            return rule_three

        comparison = self._try_comparison(t)
        if comparison:
            return comparison

        expression = self._to_expression(t)
        value = self._safe_eval(expression)
        return MathResult("expression", value, expression=expression)

    def render(self, result: MathResult) -> str:
        if result.kind == "table" and isinstance(result.value, list):
            return "Voici la table demandée :\n" + "\n".join(result.value)
        if result.kind == "comparison":
            return "Oui, c'est vrai." if result.value else "Non, c'est faux."
        if result.kind == "percentage":
            return f"{result.explanation} = {_format_number(float(result.value))}."
        if result.kind == "statistics":
            return f"{result.explanation} = {_format_number(float(result.value))}."
        if result.kind == "rule_three":
            return f"Par proportion, {result.explanation} = {_format_number(float(result.value))}."
        return f"Le résultat de {result.expression} est {_format_number(float(result.value))}."

    # ---------- préparations ----------
    def _prepare(self, text: str) -> str:
        t = _strip_accents(text)
        t = t.replace("’", "'")
        # "est-ce" ne doit pas devenir une soustraction : tiret entre lettres -> espace.
        t = re.sub(r"(?<=[a-z])-+(?=[a-z])", " ", t)
        t = re.sub(r"[,](?=\d)", ".", t)
        t = re.sub(r"[^a-z0-9_+\-*/x×÷^%=<>().,\s']", " ", t)
        t = re.sub(r"\s+", " ", t).strip()
        return self._replace_number_words(t)

    def _replace_number_words(self, text: str) -> str:
        words = text.split()
        out: list[str] = []
        i = 0
        while i < len(words):
            if words[i] not in NUMBER_WORDS:
                out.append(words[i])
                i += 1
                continue
            start = i
            total = 0
            consumed = False
            # unités ou dizaines simples : vingt trois, trente et un, etc.
            if i < len(words) and words[i] in TENS:
                total += TENS[words[i]]
                i += 1
                if i < len(words) and words[i] == "et":
                    i += 1
                if i < len(words) and words[i] in UNITS and UNITS[words[i]] < 10:
                    total += UNITS[words[i]]
                    i += 1
                consumed = True
            elif i < len(words) and words[i] in UNITS:
                total += UNITS[words[i]]
                i += 1
                consumed = True
            if consumed:
                out.append(str(total))
            else:
                out.extend(words[start:i + 1])
                i += 1
        return " ".join(out)

    def _numbers(self, text: str) -> list[float]:
        return [float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", text)]

    # ---------- cas particuliers ----------
    def _try_table(self, t: str) -> MathResult | None:
        m = re.search(r"table(?: de multiplication)?(?: de)?\s+(-?\d+)", t)
        if not m:
            return None
        n = int(m.group(1))
        lignes = [f"{n} × {i} = {n * i}" for i in range(1, 11)]
        return MathResult("table", lignes, expression=str(n))

    def _try_percentage(self, t: str) -> MathResult | None:
        m = re.search(r"(-?\d+(?:\.\d+)?)\s*(?:%|pourcent|pour cent)\s+(?:de|sur)\s+(-?\d+(?:\.\d+)?)", t)
        if not m:
            return None
        pct, base = float(m.group(1)), float(m.group(2))
        return MathResult("percentage", base * pct / 100, explanation=f"{_format_number(pct)} % de {_format_number(base)}")

    def _try_statistics(self, t: str) -> MathResult | None:
        nums = self._numbers(t)
        if len(nums) < 2:
            return None
        if "moyenne" in t:
            return MathResult("statistics", sum(nums) / len(nums), explanation="la moyenne")
        if "somme" in t or "total" in t or "additionne" in t:
            return MathResult("statistics", sum(nums), explanation="la somme")
        if "minimum" in t or "plus petit" in t:
            return MathResult("statistics", min(nums), explanation="le minimum")
        if "maximum" in t or "plus grand" in t:
            return MathResult("statistics", max(nums), explanation="le maximum")
        return None

    def _try_rule_of_three(self, t: str) -> MathResult | None:
        # Exemple : "si 3 pommes coutent 6 euros combien coutent 5 pommes"
        m = re.search(
            r"si\s+(-?\d+(?:\.\d+)?)\D+(-?\d+(?:\.\d+)?)\D+combien\D+(-?\d+(?:\.\d+)?)",
            t,
        )
        if not m:
            return None
        a, b, c = map(float, m.groups())
        if a == 0:
            raise ZeroDivisionError("division par zéro")
        return MathResult("rule_three", b * c / a, explanation=f"{_format_number(b)} × {_format_number(c)} / {_format_number(a)}")

    def _try_comparison(self, t: str) -> MathResult | None:
        cleaned = self._to_expression(t, keep_comparison=True)
        for op in (">=", "<=", "==", "!=", ">", "<"):
            if op in cleaned:
                left, right = cleaned.split(op, 1)
                lv = self._safe_eval(left.strip())
                rv = self._safe_eval(right.strip())
                return MathResult("comparison", self._compare(lv, rv, op), expression=cleaned)
        return None

    def _compare(self, a: float, b: float, op: str) -> bool:
        return {
            ">=": a >= b, "<=": a <= b, "==": abs(a - b) < 1e-12,
            "!=": abs(a - b) >= 1e-12, ">": a > b, "<": a < b,
        }[op]

    # ---------- expression générale ----------
    def _to_expression(self, t: str, keep_comparison: bool = False) -> str:
        replacements = [
            (r"\bcombien\s+(font|fait)\b", ""),
            (r"\bquel\s+est\s+le\s+resultat\s+de\b", ""),
            (r"\bcalcule(r)?\b", ""),
            (r"\ble\s+resultat\s+de\b", ""),
            (r"\best\s+ce\s+que\b", ""),
            (r"\best\s+egal\s+a\b", "=="),
            (r"\begale?\b", "=="),
            (r"\bplus\b", "+"),
            (r"\bmoins\b", "-"),
            (r"\bfois\b", "*"),
            (r"\bmultiplie\s+par\b", "*"),
            (r"\bdivise\s+par\b", "/"),
            (r"\bsur\b", "/"),
            (r"\bpuissance\b", "**"),
            (r"\bau\s+carre\b", "**2"),
            (r"\bracine\s+de\b", "sqrt"),
        ]
        expr = f" {t} "
        for pattern, repl in replacements:
            expr = re.sub(pattern, repl, expr)
        expr = expr.replace("×", "*").replace("÷", "/").replace("^", "**")
        expr = re.sub(r"(?<=\d)\s*x\s*(?=\d)", "*", expr)
        # 2(3+4) -> 2*(3+4)
        expr = re.sub(r"(?<=\d)\s*\(", "*(", expr)
        expr = re.sub(r"\)\s*(?=\d)", ")*", expr)
        allowed = r"0-9+\-*/%().\s<>=!_a-z" if keep_comparison else r"0-9+\-*/%().\s_a-z"
        expr = re.sub(fr"[^{allowed}]", " ", expr)
        # On retire les mots qui restent, sauf fonctions autorisées.
        keep = set(SafeEvaluator.FUNCTIONS)
        parts = []
        for token in re.findall(r"sqrt|racine|abs|round|arrondi|min|max|\d+(?:\.\d+)?|[()+\-*/%<>=!]+|,", expr):
            if token.isalpha() and token not in keep:
                continue
            parts.append(token)
        expr = " ".join(parts).replace(" = ", " == ")
        expr = re.sub(r"(?<![<>=!])=(?!=)", "==", expr)
        expr = re.sub(r"\s+", "", expr)
        if not expr:
            raise ValueError("expression vide")
        return expr

    def _safe_eval(self, expression: str) -> float:
        if len(expression) > 160:
            raise ValueError("expression trop longue")
        if re.search(r"\*\*\s*\*", expression):
            raise ValueError("expression invalide")
        tree = ast.parse(expression, mode="eval")
        value = SafeEvaluator().visit(tree)
        if not math.isfinite(value):
            raise ValueError("résultat non fini")
        return float(value)


if __name__ == "__main__":
    engine = MathLogic()
    for sample in [
        "combien font 2 + 3 * 4 ?",
        "calcule deux plus trois fois quatre",
        "10% de 250",
        "moyenne de 12, 14 et 16",
        "est-ce que 2+2 = 4 ?",
        "table de 7",
    ]:
        print(sample)
        print(engine.answer(sample))
        print()
