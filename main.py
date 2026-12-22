#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
JLQ Chatbot Studio - lanceur principal.

Commandes :
  python main.py              # chat terminal
  python main.py demo         # démo rapide
  python main.py test         # tests de compréhension
  python main.py gui          # interface graphique Tkinter
  python main.py sense "phrase" # analyse du sens
  python main.py math "calcul"  # logique mathématique
  python main.py understand "phrase" # résumé de compréhension
  python main.py conjugue "aimer au présent" # conjugaison
  python main.py intent "tu t apel koment" # intention floue v1.6
  python main.py culture "c est quoi la terre" # culture générale v1.7
  python main.py qwen "explique Angular" # demander à Qwen/Ollama v1.8/v1.9
  python main.py memory              # voir la mémoire SQLite v1.8
"""
from __future__ import annotations

import argparse
import sys
import unittest

from core.hybrid import Hybride
from core.chatbot_fr import batterie
from core.fuzzy_intents import FuzzyIntentEngine
from core.general_culture import GeneralCultureEngine


def run_chat() -> None:
    bot = Hybride()
    print("JLQ Chatbot Studio — tape 'exit' pour quitter.")
    print("Astuces : 'sens: ta phrase', 'math: 2+2', 'compris: ta phrase'.")
    print("Qwen/Ollama : 'demande a qwen ta question', puis 'oui retiens' pour mémoriser.\n")
    while True:
        try:
            message = input("Toi > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if message.lower() in {"exit", "quit", "q"}:
            print("Bot > Au revoir !")
            break
        if not message:
            continue
        if message.lower().startswith("sens:"):
            print(bot.analyser_sens(message[5:].strip()), "\n")
            continue
        if message.lower().startswith("math:"):
            print(bot.calculer(message[5:].strip()), "\n")
            continue
        if message.lower().startswith(("compris:", "comprends:")):
            sep = ":"
            print(bot.analyser_comprehension(message.split(sep, 1)[1].strip()), "\n")
            continue
        print("Bot >", bot.repondre(message), "\n")


def run_demo() -> None:
    bot = Hybride(db=":memory:")
    exemples = [
        "Bonjour !",
        "ca va et toi",
        "qu'est-ce que je viens de dire ?",
        "je m'appelle Julien",
        "le chat noir mange la souris dans le jardin",
        "que mange le chat noir ?",
        "Alice aime Bob",
        "qui aime Bob ?",
        "tu t apel koment ?",
        "je mapelle julien",
        "qu es que tu peux fair ?",
        "je compren pa",
        "tu conai angular",
        "c est quoi la Terre ?",
        "combien de pays dans le monde ?",
        "c est quoi l univers ?",
        "c est quoi une religion ?",
        "quelle est la vraie religion ?",
        "qu est ce que tu as appris",
        "tu t appel comment ?",
        "je vais t appeler Robert",
        "tu t appel comment ?",
        "tu t appelera Maurice",
        "tu t appel comment ?",
        "résume notre discussion",
        "Bob est mon ami",
        "est-ce que Bob est mon ami ?",
        "tu es mon amis N",
        "je suis ton amis",
        "est-ce que tu es mon ami ?",
        "conjugue le verbe aimer au présent",
        "conjugue être au futur",
        "combien font 2 + 3 * 4 ?",
        "10% de 250",
        "la souris mange le chat",
        "c'est quoi un dragon ?",
        "est-ce qu'un chat est un animal ?",
        "donne le ballon à ton ami",
        "merci beaucoup !",
    ]
    for message in exemples:
        print("Toi >", message)
        print("Bot >", bot.repondre(message), "\n")


def run_sense(phrase: str) -> None:
    bot = Hybride(db=":memory:")
    print(bot.analyser_sens(phrase))


def run_math(calcul: str) -> None:
    bot = Hybride(db=":memory:")
    print(bot.calculer(calcul))


def run_conjugue(demande: str) -> None:
    bot = Hybride(db=":memory:")
    print(bot.conjuguer("conjugue " + demande))


def run_understand(phrase: str) -> None:
    bot = Hybride(db=":memory:")
    print(bot.analyser_comprehension(phrase))


def run_intent(phrase: str) -> None:
    engine = FuzzyIntentEngine()
    print(engine.explain(phrase))


def run_culture(phrase: str) -> None:
    engine = GeneralCultureEngine()
    print(engine.answer(phrase) or engine.explain(phrase))


def run_qwen(phrase: str) -> None:
    bot = Hybride()
    print(bot.repondre("demande a qwen " + phrase))


def run_memory() -> None:
    bot = Hybride()
    print(bot.repondre("qu est ce que tu as appris"))


def run_gui() -> None:
    from gui.app import main as gui_main
    gui_main()


def run_tests() -> None:
    print("Batterie NLU :")
    batterie()
    print("\nTests unitaires :")
    suite = unittest.defaultTestLoader.discover("tests")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="JLQ Chatbot Studio")
    sub = parser.add_subparsers(dest="cmd")

    sub.add_parser("chat", help="ouvrir le chat terminal")
    sub.add_parser("demo", help="lancer une démonstration")
    sub.add_parser("test", help="lancer les tests de compréhension")
    sub.add_parser("gui", help="ouvrir l'interface graphique Tkinter")

    p_sense = sub.add_parser("sense", help="analyser le sens d'une phrase")
    p_sense.add_argument("phrase", nargs="+", help="phrase à analyser")

    p_math = sub.add_parser("math", help="calculer une expression ou une phrase mathématique")
    p_math.add_argument("calcul", nargs="+", help="calcul à résoudre")

    p_conj = sub.add_parser("conjugue", help="conjuguer un verbe")
    p_conj.add_argument("demande", nargs="+", help="ex: aimer au présent")

    p_understand = sub.add_parser("understand", help="résumer ce que le bot comprend d'une phrase")
    p_understand.add_argument("phrase", nargs="+", help="phrase à comprendre")

    p_intent = sub.add_parser("intent", help="tester la reconnaissance floue d'intention")
    p_intent.add_argument("phrase", nargs="+", help="phrase à tester")

    p_culture = sub.add_parser("culture", help="tester la culture générale v1.7")
    p_culture.add_argument("phrase", nargs="+", help="question de culture générale")

    p_qwen = sub.add_parser("qwen", help="demander une réponse à Ollama/Qwen v1.8")
    p_qwen.add_argument("phrase", nargs="+", help="question à envoyer à Qwen")

    sub.add_parser("memory", help="afficher les réponses apprises dans SQLite")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    cmd = args.cmd or "chat"

    if cmd == "chat":
        run_chat()
    elif cmd == "demo":
        run_demo()
    elif cmd == "test":
        run_tests()
    elif cmd == "gui":
        run_gui()
    elif cmd == "sense":
        run_sense(" ".join(args.phrase))
    elif cmd == "math":
        run_math(" ".join(args.calcul))
    elif cmd == "conjugue":
        run_conjugue(" ".join(args.demande))
    elif cmd == "understand":
        run_understand(" ".join(args.phrase))
    elif cmd == "intent":
        run_intent(" ".join(args.phrase))
    elif cmd == "culture":
        run_culture(" ".join(args.phrase))
    elif cmd == "qwen":
        run_qwen(" ".join(args.phrase))
    elif cmd == "memory":
        run_memory()
    else:
        parser.print_help()


if __name__ == "__main__":
    main(sys.argv[1:])
