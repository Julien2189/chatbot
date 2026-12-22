#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Interface Tkinter simple pour JLQ Chatbot Studio."""
from __future__ import annotations

import tkinter as tk
from tkinter import scrolledtext, messagebox

from core.hybrid import Hybride


class ChatbotGUI(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("JLQ Chatbot Studio")
        self.geometry("760x540")
        self.minsize(560, 400)
        self.bot = Hybride()
        self._build_ui()
        self._write("Bot", "Bonjour ! Je suis JLQ Chatbot Studio. Pose-moi une question ou écris une phrase à analyser.")

    def _build_ui(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)

        self.output = scrolledtext.ScrolledText(self, wrap=tk.WORD, state=tk.DISABLED, font=("Arial", 11))
        self.output.grid(row=0, column=0, columnspan=3, padx=12, pady=(12, 8), sticky="nsew")

        self.entry = tk.Entry(self, font=("Arial", 12))
        self.entry.grid(row=1, column=0, padx=(12, 8), pady=(0, 12), sticky="ew")
        self.entry.bind("<Return>", lambda _event: self.send())
        self.entry.focus_set()

        tk.Button(self, text="Envoyer", command=self.send).grid(row=1, column=1, padx=(0, 8), pady=(0, 12))
        tk.Button(self, text="Analyse sens", command=self.analyse_sens).grid(row=1, column=2, padx=(0, 12), pady=(0, 12))

        menu = tk.Menu(self)
        actions = tk.Menu(menu, tearoff=0)
        actions.add_command(label="Effacer l'écran", command=self.clear)
        actions.add_command(label="À propos", command=self.about)
        menu.add_cascade(label="Actions", menu=actions)
        self.config(menu=menu)

    def _write(self, role: str, text: str) -> None:
        self.output.configure(state=tk.NORMAL)
        self.output.insert(tk.END, f"{role} > {text}\n\n")
        self.output.configure(state=tk.DISABLED)
        self.output.see(tk.END)

    def _get_message(self) -> str:
        message = self.entry.get().strip()
        self.entry.delete(0, tk.END)
        return message

    def send(self) -> None:
        message = self._get_message()
        if not message:
            return
        self._write("Toi", message)
        try:
            response = self.bot.repondre(message)
        except Exception as exc:  # garde-fou pour ne pas fermer la fenêtre
            response = f"Erreur interne : {exc}"
        self._write("Bot", response)

    def analyse_sens(self) -> None:
        message = self._get_message()
        if not message:
            return
        self._write("Toi", f"sens: {message}")
        try:
            response = self.bot.analyser_sens(message)
        except Exception as exc:
            response = f"Erreur interne : {exc}"
        self._write("Analyse", response)

    def clear(self) -> None:
        self.output.configure(state=tk.NORMAL)
        self.output.delete("1.0", tk.END)
        self.output.configure(state=tk.DISABLED)

    def about(self) -> None:
        messagebox.showinfo(
            "JLQ Chatbot Studio",
            "Chatbot français local : intentions, mémoire SQLite, analyse du sens et mini base de savoir."
        )


def main() -> None:
    app = ChatbotGUI()
    app.mainloop()


if __name__ == "__main__":
    main()
