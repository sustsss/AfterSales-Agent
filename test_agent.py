import unittest
from agent import ALIASES, Pending, Session, classify
from retrieval import PolicyIndex, bm25, rrf


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.chat = Session()

    def test_policy_has_sources(self):
        self.assertIn("[F01]", self.chat.ask("退款多久到账？"))
        self.assertIn("[R02]", self.chat.ask("退货运费谁承担？"))
        self.assertFalse(self.chat.state["done"])

    def test_each_action_needs_exact_confirmation(self):
        for order, action in zip(("A101", "B202", "C303"), ALIASES):
            with self.subTest(order=order):
                before = len(self.chat.state["done"])
                self.chat.ask(f"请帮我{action} {order}")
                self.assertEqual(before, len(self.chat.state["done"]))
                self.chat.ask(f"确认 {order} {action}")
                self.assertIn(Pending(order, action), self.chat.state["done"])

    def test_no_pending_no_write(self):
        self.chat.ask("确认 C303 退款")
        self.assertFalse(self.chat.state["done"])

    def test_revocation(self):
        self.chat.ask("帮我退款 C303")
        self.chat.ask("我不想退款了")
        self.chat.ask("确认 C303 退款")
        self.assertFalse(self.chat.state["done"])

    def test_switch_order(self):
        self.chat.ask("帮我退款 C303")
        self.chat.ask("B202 怎么退货？")
        self.chat.ask("确认 C303 退款")
        self.assertFalse(self.chat.state["done"])

    def test_mismatch_expires_confirmation(self):
        self.chat.ask("帮我退款 C303")
        self.chat.ask("确认 B202 退货")
        self.chat.ask("确认 C303 退款")
        self.assertFalse(self.chat.state["done"])

    def test_correction(self):
        self.chat.ask("帮我退款 C303")
        self.chat.ask("改为退货 B202")
        self.assertEqual(self.chat.state["pending"], Pending("B202", "退货"))
        self.assertFalse(self.chat.state["done"])

    def test_authorization_status_and_ambiguity(self):
        for request in ("帮我退款 D404", "帮我退款 A101", "帮我退款 A101 C303",
                        "帮我退款", "帮我退款或退货 C303", "帮我退款 X999"):
            with self.subTest(request=request):
                self.chat.ask(request)
                self.assertIsNone(self.chat.state["pending"])
                self.assertFalse(self.chat.state["done"])

    def test_replay(self):
        for _ in range(2):
            self.chat.ask("帮我退钱 C303")
            self.chat.ask("确认 C303 退款")
        self.assertEqual(self.chat.state["done"], {Pending("C303", "退款")})
        self.assertEqual(self.chat.state["route"], "clarify")

    def test_query_variations(self):
        for action, aliases in ALIASES.items():
            for phrase in aliases:
                with self.subTest(phrase=phrase):
                    self.assertEqual(classify(f"请帮我{phrase}"), ("prepare", action))
                    self.assertEqual(classify(f"怎么{phrase}？")[0], "policy")
                    self.assertEqual(classify(f"别{phrase}")[0], "stop")


class SearchTests(unittest.TestCase):
    def test_rrf_rewards_overlap(self):
        self.assertEqual(rrf(["a", "b"], ["c", "b"])[0], "b")

    def test_empty_or_no_match(self):
        self.assertEqual(bm25("退款", {}), [])
        self.assertEqual(PolicyIndex().search("今天天气"), [])

    def test_mock_hybrid_reranking(self):
        class FakeModels:
            def retrieve(self, query):
                return ["C02", "C01"]

            def rerank(self, query, candidates):
                assert "C02" in candidates and "F01" in candidates
                return ["F01", "C02"]

        self.assertEqual(PolicyIndex(FakeModels()).search("退款到账"), ["F01", "C02"])


if __name__ == "__main__":
    unittest.main()
