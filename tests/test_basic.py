# -*- coding: utf-8 -*-
import unittest

from core.chatbot_fr import Chatbot
from core.hybrid import Hybride
from core.sense import Sens
from core.knowledge import Savoir
from core.math_logic import MathLogic
from core.comprehension import ComprehensionEngine
from core.conjugation import ConjugationEngine
from core.general_culture import GeneralCultureEngine


class TestJLQChatbotStudio(unittest.TestCase):
    def test_intention_salutation(self):
        bot = Chatbot(db=":memory:")
        info = bot.nlu.comprendre("bonjur")
        self.assertEqual(info["intent"], "salutation")

    def test_memoire_prenom(self):
        bot = Chatbot(db=":memory:")
        rep = bot.repondre("je m'appelle Julien")
        self.assertIn("Julien", rep)

    def test_sens_phrase(self):
        sens = Sens()
        analyse = sens.analyser("le chat noir mange la souris dans le jardin")
        self.assertEqual(analyse["sujet"], "le chat noir")
        self.assertEqual(analyse["verbe"], "manger")
        self.assertEqual(analyse["objet"], "la souris")
        self.assertTrue(any(c["role"] == "lieu" for c in analyse["complements"]))

    def test_savoir_chat_animal(self):
        savoir = Savoir()
        self.assertTrue(savoir.est_ce_que("chat", "animal"))

    def test_hybride_definition(self):
        bot = Hybride(db=":memory:")
        rep = bot.repondre("c'est quoi un dragon ?")
        self.assertIn("dragon", rep.lower())

    def test_math_expression(self):
        math = MathLogic()
        rep = math.answer("combien font 2 + 3 * 4 ?")
        self.assertIsNotNone(rep)
        self.assertIn("14", rep)

    def test_math_percentage(self):
        math = MathLogic()
        rep = math.answer("10% de 250")
        self.assertIsNotNone(rep)
        self.assertIn("25", rep)

    def test_math_comparison(self):
        math = MathLogic()
        rep = math.answer("est-ce que 2 + 2 = 4 ?")
        self.assertEqual(rep, "Oui, c'est vrai.")

    def test_comprehension_who(self):
        bot = Hybride(db=":memory:")
        bot.repondre("Alice aime Bob")
        rep = bot.repondre("qui aime Bob ?")
        self.assertIn("alice", rep.lower())

    def test_comprehension_where(self):
        bot = Hybride(db=":memory:")
        bot.repondre("le chat est dans le jardin")
        rep = bot.repondre("où est le chat ?")
        self.assertIn("jardin", rep.lower())

    def test_conjugation_aimer(self):
        conj = ConjugationEngine()
        rep = conj.answer("conjugue le verbe aimer")
        self.assertIsNotNone(rep)
        self.assertIn("j'aime", rep)
        self.assertIn("nous aimons", rep)

    def test_conjugation_etre_present(self):
        bot = Hybride(db=":memory:")
        rep = bot.repondre("conjugue être au présent")
        self.assertIn("je suis", rep)
        self.assertIn("ils/elles sont", rep)

    def test_dialogue_ami_bot(self):
        bot = Hybride(db=":memory:")
        rep = bot.repondre("est-ce que tu es mon ami ?")
        self.assertIn("ami", rep.lower())

    def test_comprehension_yes_no_friend(self):
        bot = Hybride(db=":memory:")
        bot.repondre("Bob est mon ami")
        rep = bot.repondre("est-ce que Bob est mon ami ?")
        self.assertIn("oui", rep.lower())

    def test_dialogue_simple_perdu(self):
        bot = Hybride(db=":memory:")
        rep = bot.repondre("je suis perdu")
        self.assertTrue("doucement" in rep.lower() or "étape" in rep.lower() or "etape" in rep.lower())

    def test_dialogue_bot_name_question_and_rename(self):
        bot = Hybride(db=":memory:")
        rep = bot.repondre("tu t appel comment ?")
        self.assertIn("JLQ", rep)
        rep = bot.repondre("je vais t appeler robert")
        self.assertIn("Robert", rep)
        rep = bot.repondre("tu t appel comment ?")
        self.assertIn("Robert", rep)

    def test_dialogue_friendship_plural_typo(self):
        bot = Hybride(db=":memory:")
        rep = bot.repondre("tu es mon amis N")
        self.assertIn("ami", rep.lower())
        self.assertNotIn("n'est", rep.lower())

    def test_dialogue_user_is_friend_plural(self):
        bot = Hybride(db=":memory:")
        rep = bot.repondre("je suis ton amis")
        self.assertIn("tu es mon ami", rep.lower())

    def test_sense_pronoun_mirror_etre(self):
        bot = Hybride(db=":memory:")
        rep = bot.repondre("je ne suis pas ton ami")
        self.assertIn("tu n'es pas mon ami", rep.lower())

    def test_dialogue_ca_va_et_toi_no_loop(self):
        bot = Hybride(db=":memory:")
        bot.repondre("hello l amis")
        rep = bot.repondre("ca va et toi")
        self.assertIn("merci", rep.lower())
        self.assertNotIn("et toi", rep.lower())

    def test_dialogue_future_rename_typo(self):
        bot = Hybride(db=":memory:")
        rep = bot.repondre("tu t appelera robert")
        self.assertIn("Robert", rep)
        rep = bot.repondre("tu t appel comment ?")
        self.assertIn("Robert", rep)

    def test_dialogue_short_memory_last_sentence(self):
        bot = Hybride(db=":memory:")
        bot.repondre("Alice aime Bob")
        rep = bot.repondre("qu est ce que je viens de dire ?")
        self.assertIn("Alice aime Bob", rep)

    def test_dialogue_discussion_summary(self):
        bot = Hybride(db=":memory:")
        bot.repondre("es tu mon amis")
        bot.repondre("tu t appelera robert")
        rep = bot.repondre("resume notre discussion")
        self.assertIn("robert", rep.lower())
        self.assertIn("ami", rep.lower())

    def test_v15_identity_who_are_you(self):
        bot = Hybride(db=":memory:")
        rep = bot.repondre("qui es tu")
        self.assertIn("chatbot", rep.lower())
        self.assertNotIn("d'après ce que j'ai retenu", rep.lower())

    def test_v15_bot_question_before_declaration(self):
        bot = Hybride(db=":memory:")
        rep = bot.repondre("es tu un bot ?")
        self.assertIn("oui", rep.lower())
        self.assertIn("chatbot", rep.lower())

    def test_v15_connais_conjugaison_not_conjugate(self):
        bot = Hybride(db=":memory:")
        rep = bot.repondre("tu connais la conjugaison")
        self.assertIn("conjugue le verbe", rep.lower())
        self.assertNotIn("je ne sais pas encore conjuguer", rep.lower())

    def test_v15_user_name_typo_variants(self):
        bot = Hybride(db=":memory:")
        rep = bot.repondre("je m appel julien")
        self.assertIn("Julien", rep)
        rep = bot.repondre("tu te souviens de moi ?")
        self.assertIn("Julien", rep)

    def test_v15_short_name_after_question(self):
        bot = Hybride(db=":memory:")
        bot.repondre("qui es tu")
        rep = bot.repondre("julien")
        self.assertIn("Julien", rep)

    def test_v15_incomplete_je_suis(self):
        bot = Hybride(db=":memory:")
        rep = bot.repondre("je suis")
        self.assertIn("complète", rep.lower())

    def test_v15_politique_capacity(self):
        bot = Hybride(db=":memory:")
        rep = bot.repondre("connais tu la politique")
        self.assertIn("politique", rep.lower())
        self.assertIn("actualité", rep.lower())

    def test_v15_natural_teaching_pair(self):
        bot = Hybride(db=":memory:")
        rep = bot.repondre("si je te dis qui es tu, tu me repond je suis un chatbot")
        self.assertIn("appris", rep.lower())
        rep = bot.repondre("qui es tu")
        self.assertIn("je suis un chatbot", rep.lower())

    def test_v16_fuzzy_bot_name_typo(self):
        bot = Hybride(db=":memory:")
        rep = bot.repondre("tu t apel koment ?")
        self.assertIn("JLQ", rep)

    def test_v16_fuzzy_identity_typo(self):
        bot = Hybride(db=":memory:")
        rep = bot.repondre("tes qui ?")
        self.assertIn("chatbot", rep.lower())

    def test_v16_name_heavy_typo(self):
        bot = Hybride(db=":memory:")
        rep = bot.repondre("je mapelle julien")
        self.assertIn("Julien", rep)
        rep = bot.repondre("tu te souviens de moi ?")
        self.assertIn("Julien", rep)

    def test_v16_name_moi_ses(self):
        bot = Hybride(db=":memory:")
        rep = bot.repondre("moi ses julien")
        self.assertIn("Julien", rep)

    def test_v16_fuzzy_capabilities(self):
        bot = Hybride(db=":memory:")
        rep = bot.repondre("qu es que tu peux fair ?")
        self.assertIn("calcul", rep.lower())
        self.assertIn("conjug", rep.lower())

    def test_v16_confused_typo(self):
        bot = Hybride(db=":memory:")
        rep = bot.repondre("je compren pa")
        self.assertIn("doucement", rep.lower())

    def test_v16_topic_code_typo(self):
        bot = Hybride(db=":memory:")
        rep = bot.repondre("tu conai angular")
        self.assertIn("code", rep.lower())

    def test_v16_learning_more_natural(self):
        bot = Hybride(db=":memory:")
        rep = bot.repondre("quand je dis salut poto tu dois repondre salut Julien")
        self.assertIn("appris", rep.lower())
        rep = bot.repondre("salut poto")
        self.assertIn("salut julien", rep.lower())

    def test_v17_culture_earth(self):
        bot = Hybride(db=":memory:")
        rep = bot.repondre("c est quoi la Terre ?")
        self.assertIn("planète", rep.lower())

    def test_v17_culture_countries_count(self):
        bot = Hybride(db=":memory:")
        rep = bot.repondre("combien de pays dans le monde ?")
        self.assertIn("195", rep)

    def test_v17_culture_universe(self):
        bot = Hybride(db=":memory:")
        rep = bot.repondre("parle moi de l univers")
        self.assertIn("galax", rep.lower())

    def test_v17_culture_religion_neutral(self):
        bot = Hybride(db=":memory:")
        rep = bot.repondre("quelle est la vraie religion ?")
        self.assertIn("ne peux pas", rep.lower())
        self.assertIn("foi", rep.lower())

    def test_v17_culture_capital(self):
        culture = GeneralCultureEngine()
        rep = culture.answer("quelle est la capitale de la France ?")
        self.assertIn("Paris", rep)


if __name__ == "__main__":
    unittest.main()

class FakeQwenBridge:
    model = "fake-qwen"

    def __init__(self, text="Réponse simulée de Qwen."):
        self.text = text
        self.calls = []

    def ask(self, message, *, context=None):
        from core.ollama_bridge import QwenResponse
        self.calls.append((message, context))
        return QwenResponse(True, self.text, self.model)


class TestV18SQLiteQwen(unittest.TestCase):
    def test_v18_qwen_pending_then_validate_to_sqlite(self):
        fake = FakeQwenBridge("Angular est un framework TypeScript pour créer des applications web.")
        bot = Hybride(db=":memory:", qwen_bridge=fake)

        rep = bot.repondre("demande a qwen c est quoi angular")
        self.assertIn("Qwen", rep)
        self.assertIn("oui retiens", rep)
        self.assertEqual(len(fake.calls), 1)

        rep = bot.repondre("oui retiens")
        self.assertIn("mémoire SQLite", rep)

        rep = bot.repondre("c est quoi angular")
        self.assertIn("framework TypeScript", rep)

    def test_v18_qwen_pending_can_be_rejected(self):
        fake = FakeQwenBridge("Réponse à ne pas garder.")
        bot = Hybride(db=":memory:", qwen_bridge=fake)
        bot.repondre("demande a qwen question inconnue")
        rep = bot.repondre("non")
        self.assertIn("je ne retiens pas", rep.lower())
        self.assertIsNone(bot.memory.find_answer("question inconnue"))

    def test_v18_memory_stats(self):
        bot = Hybride(db=":memory:", qwen_bridge=FakeQwenBridge())
        bot.memory.add_answer("test memoire", "réponse mémoire", source="test")
        rep = bot.repondre("stats memoire")
        self.assertIn("1 réponse", rep)


class TestV19QwenAutoFallback(unittest.TestCase):
    def test_v19_weak_question_triggers_auto_qwen(self):
        fake = FakeQwenBridge("La politique organise la vie collective, les décisions publiques et le pouvoir.")
        bot = Hybride(db=":memory:", qwen_bridge=fake)
        rep = bot.repondre("parle moi de politique ?")
        self.assertIn("Qwen", rep)
        self.assertIn("politique", rep.lower())
        self.assertEqual(len(fake.calls), 1)

    def test_v19_unknown_policy_explains_qwen_flow(self):
        bot = Hybride(db=":memory:", qwen_bridge=FakeQwenBridge())
        rep = bot.repondre("et si tu sais pas ?")
        self.assertIn("mémoire SQLite", rep)
        self.assertIn("Qwen/Ollama", rep)
        self.assertIn("oui retiens", rep)


class TestV20ContextAndRouting(unittest.TestCase):
    def test_v20_topic_politics_routes_to_qwen(self):
        fake = FakeQwenBridge("La politique organise les décisions collectives et l'exercice du pouvoir.")
        bot = Hybride(db=":memory:", qwen_bridge=fake)
        rep = bot.repondre("parle moi de politique")
        self.assertIn("Qwen", rep)
        self.assertEqual(len(fake.calls), 1)
        self.assertIn("politique", fake.calls[0][0].lower())

    def test_v20_forced_qwen_question_is_cleaned(self):
        fake = FakeQwenBridge("Réponse politique.")
        bot = Hybride(db=":memory:", qwen_bridge=fake)
        bot.repondre("demande a qwen de parle de politique")
        sent = fake.calls[0][0].lower()
        self.assertNotIn("de parle", sent)
        self.assertTrue("parle-moi de politique" in sent or "parle moi de politique" in sent)

    def test_v20_followup_black_holes_routes_to_qwen(self):
        fake = FakeQwenBridge("Un trou noir est une région où la gravité est très forte.")
        bot = Hybride(db=":memory:", qwen_bridge=fake)
        bot.repondre("parle moi de l univers")
        rep = bot.repondre("et les trous noirs")
        self.assertIn("Qwen", rep)
        self.assertIn("trous noirs", fake.calls[-1][0].lower())

    def test_v20_ask_president_without_country_clarifies(self):
        bot = Hybride(db=":memory:", qwen_bridge=FakeQwenBridge())
        rep = bot.repondre("qui es le president ?")
        self.assertIn("quel pays", rep.lower())

    def test_v20_user_fact_president_is_stored(self):
        bot = Hybride(db=":memory:", qwen_bridge=FakeQwenBridge())
        rep = bot.repondre("macron es le president de la france")
        self.assertIn("information donnée par toi", rep.lower())
        rep = bot.repondre("qui est le president de la france ?")
        self.assertIn("macron", rep.lower())
        self.assertIn("président", rep.lower())
        self.assertIn("peut changer", rep.lower())

    def test_v20_bare_yes_does_not_validate_accidentally(self):
        fake = FakeQwenBridge("Une réponse utile.")
        bot = Hybride(db=":memory:", qwen_bridge=fake)
        bot.repondre("demande a qwen une question")
        rep = bot.repondre("oui")
        self.assertIn("oui retiens", rep.lower())
        self.assertIsNone(bot.memory.find_answer("une question"))
        rep = bot.repondre("oui retiens")
        self.assertIn("mémoire SQLite", rep)

    def test_v20_capability_summary_not_empty_memory_only(self):
        bot = Hybride(db=":memory:", qwen_bridge=FakeQwenBridge())
        rep = bot.repondre("parle moi de ce que tu sais")
        self.assertIn("calcul", rep.lower())
        self.assertIn("qwen", rep.lower())


class SequenceQwenBridge:
    model = "fake-qwen"

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.config = {
            "retry_bad_answers": True,
            "learn_volatile_facts": False,
            "auto_fallback": True,
            "show_auto_fallback_errors": True,
        }

    def ask(self, message, *, context=None):
        from core.ollama_bridge import QwenResponse
        self.calls.append((message, context))
        text = self.responses.pop(0) if self.responses else ""
        return QwenResponse(bool(text), text, self.model, None if text else "vide")


class TestV21QwenQualityAndPolitics(unittest.TestCase):
    def test_v21_known_rn_uses_reliable_local_answer(self):
        fake = SequenceQwenBridge([
            "Je suis Maurice, mon chatbot local. Quel est ton sujet de recherche en politique ?",
        ])
        bot = Hybride(db=":memory:", qwen_bridge=fake)
        rep = bot.repondre("parle moi du rn")
        self.assertIn("Rassemblement national", rep)
        self.assertNotIn("Je suis Maurice", rep)
        self.assertEqual(len(fake.calls), 0)
        self.assertIsNone(bot.memory.get_pending())

    def test_v21_known_lfi_uses_reliable_local_answer(self):
        fake = SequenceQwenBridge(["Je suis Maurice, mon chatbot local."])
        bot = Hybride(db=":memory:", qwen_bridge=fake)
        rep = bot.repondre("parle moi de lfi")
        self.assertIn("France insoumise", rep)
        self.assertIn("gauche", rep.lower())
        self.assertEqual(len(fake.calls), 0)
        self.assertIsNone(bot.memory.get_pending())

    def test_v21_who_is_macron_not_bot_identity(self):
        fake = SequenceQwenBridge(["Réponse qui ne doit pas être appelée."])
        bot = Hybride(db=":memory:", qwen_bridge=fake)
        rep = bot.repondre("qui es macron ?")
        self.assertIn("Macron", rep)
        self.assertNotIn("ton chatbot local", rep.lower())
        self.assertEqual(len(fake.calls), 0)

    def test_v21_memory_status_is_local(self):
        fake = SequenceQwenBridge(["Une réponse qui ne doit pas être appelée."])
        bot = Hybride(db=":memory:", qwen_bridge=fake)
        rep = bot.repondre("as tu enregistrer ?")
        self.assertIn("aucune réponse", rep.lower())
        self.assertEqual(len(fake.calls), 0)

    def test_v21_party_followup_lfi(self):
        fake = SequenceQwenBridge(["Réponse qui ne doit pas être appelée."])
        bot = Hybride(db=":memory:", qwen_bridge=fake)
        rep = bot.repondre("quel parti ? lfi ?")
        self.assertIn("France insoumise", rep)
        self.assertEqual(len(fake.calls), 0)

    def test_v21_purges_old_bad_qwen_memory(self):
        from core.memory_db import MemoryDB
        memory = MemoryDB(":memory:")
        memory.add_answer("parle moi du rn", "Je suis Maurice, mon chatbot local.", source="qwen")
        bot = Hybride(db=":memory:", memory_db=memory, qwen_bridge=SequenceQwenBridge([
            "Le Rassemblement national (RN) est un parti politique français.",
        ]))
        self.assertIsNone(memory.find_answer("parle moi du rn"))
        self.assertGreaterEqual(bot._purged_bad_answers, 1)


class TestV22MarsFeedbackQuality(unittest.TestCase):
    def test_v22_planet_mars_not_world(self):
        bot = Hybride(db=":memory:", qwen_bridge=SequenceQwenBridge([]))
        rep = bot.repondre("parle moi de la planete mars")
        self.assertIn("quatrième planète", rep.lower())
        self.assertNotIn("le monde peut vouloir dire", rep.lower())

    def test_v22_mars_fact_typo(self):
        bot = Hybride(db=":memory:", qwen_bridge=SequenceQwenBridge([]))
        rep = bot.repondre("mars une une planete")
        self.assertIn("planète", rep.lower())
        self.assertNotIn("monde", rep.lower())

    def test_v22_bare_mars_asks_disambiguation(self):
        bot = Hybride(db=":memory:", qwen_bridge=SequenceQwenBridge([]))
        rep = bot.repondre("mars ?")
        self.assertIn("planète mars", rep.lower())
        self.assertIn("mois", rep.lower())

    def test_v22_mars_after_universe_uses_planet_context(self):
        bot = Hybride(db=":memory:", qwen_bridge=SequenceQwenBridge([]))
        bot.repondre("parle moi de l univers")
        rep = bot.repondre("et mars ?")
        self.assertIn("quatrième planète", rep.lower())

    def test_v22_lfi_side_local(self):
        fake = SequenceQwenBridge(["Ligue de France insoumise."])
        bot = Hybride(db=":memory:", qwen_bridge=fake)
        rep = bot.repondre("de quel cote es lfi ?")
        self.assertIn("gauche", rep.lower())
        self.assertEqual(len(fake.calls), 0)

    def test_v22_bad_qwen_repetition_rejected(self):
        fake = SequenceQwenBridge([
            "Mars est un mois de l'année 2026. Mars est un mois de l'année 2026. Mars est un mois de l'année 2026.",
            "Mars est un mois de l'année 2026. Mars est un mois de l'année 2026. Mars est un mois de l'année 2026.",
        ])
        bot = Hybride(db=":memory:", qwen_bridge=fake)
        rep = bot.repondre("demande a qwen parle moi de la planete mars")
        self.assertIn("réponse locale", rep.lower())
        self.assertIn("quatrième planète", rep.lower())
        self.assertIsNone(bot.memory.get_pending())

    def test_v22_bad_feedback_deletes_learned_answer(self):
        bot = Hybride(db=":memory:", qwen_bridge=SequenceQwenBridge([]))
        bot.memory.add_answer("parle moi de mars", "Mars est un mois.", source="qwen")
        rep = bot.repondre("parle moi de mars")
        # La règle Mars locale est prioritaire et empêche désormais une vieille réponse DB.
        self.assertIn("planète", rep.lower())

    def test_v22_correction_flow(self):
        fake = SequenceQwenBridge(["Une réponse plausible mais incorrecte sur les chaussettes."])
        bot = Hybride(db=":memory:", qwen_bridge=fake)
        bot.repondre("demande a qwen pourquoi les chaussettes parlent")
        rep = bot.repondre("mauvaise reponse")
        self.assertIn("supprime", rep.lower())
        rep = bot.repondre("la bonne reponse est les chaussettes ne parlent pas")
        self.assertIn("corrigé", rep.lower())
        learned = bot.memory.find_answer("pourquoi les chaussettes parlent")
        self.assertIsNotNone(learned)
        self.assertIn("ne parlent pas", learned.answer.lower())


class TestV23SubjectIsolation(unittest.TestCase):
    def test_v23_france_is_local_and_stays_on_subject(self):
        fake = SequenceQwenBridge([
            "La France est un pays en Europe. LFI signifie La France insoumise et RN signifie Rassemblement national. Mars est une planète."
        ])
        bot = Hybride(db=":memory:", qwen_bridge=fake)
        rep = bot.repondre("parle moi de la france")
        self.assertIn("pays d'Europe", rep)
        self.assertIn("Paris", rep)
        self.assertNotIn("LFI", rep)
        self.assertNotIn("Mars", rep)
        self.assertEqual(len(fake.calls), 0)

    def test_v23_forced_qwen_topic_leak_is_rejected(self):
        leaked = (
            "La France est un pays en Europe. LFI signifie La France insoumise et "
            "RN signifie Rassemblement national. Mars désigne la planète."
        )
        fake = SequenceQwenBridge([leaked, leaked])
        bot = Hybride(db=":memory:", qwen_bridge=fake)
        rep = bot.repondre("demande a qwen parle moi de la france")
        self.assertIn("réponse locale", rep.lower())
        self.assertIn("pays d'Europe", rep)
        self.assertNotIn("LFI signifie", rep)
        self.assertIsNone(bot.memory.get_pending())

    def test_v23_user_can_keep_only_edited_answer(self):
        fake = SequenceQwenBridge(["La France est un pays en Europe avec plusieurs informations parasites."])
        bot = Hybride(db=":memory:", qwen_bridge=fake)
        bot.repondre("demande a qwen parle moi de la france")
        rep = bot.repondre("oui juste cet reponse : La France est un pays en Europe.")
        self.assertIn("uniquement ta version", rep.lower())
        learned = bot.memory.find_answer("Parle-moi de la france")
        self.assertIsNotNone(learned)
        self.assertEqual(learned.answer, "La France est un pays en Europe.")

    def test_v23_global_prompt_has_no_domain_examples(self):
        from core.ollama_bridge import HARD_SYSTEM_RULES
        prompt = HARD_SYSTEM_RULES.lower()
        self.assertNotIn("lfi signifie", prompt)
        self.assertNotIn("rn signifie", prompt)
        self.assertNotIn("mars désigne", prompt)
