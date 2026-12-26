import tempfile
import unittest
from pathlib import Path
from app.mrg_core import MemoryGate


class GateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.gate = MemoryGate(Path(self.temp.name) / "test.db")

    def tearDown(self):
        self.temp.cleanup()

    def approve(self, key, value, scope="general"):
        pid, report = self.gate.propose(key, value, scope)
        self.gate.decide(pid, True)
        return report

    def test_only_boolean_decisions(self):
        pid, _ = self.gate.propose("tone", "friendly")
        for value in ("нет", "ДА", 1, 0, None):
            with self.subTest(value=value), self.assertRaises(TypeError):
                self.gate.decide(pid, value)
        self.assertIsNone(self.gate.resolve("tone"))
        self.assertEqual(self.gate.decide(pid, False)["status"], "rejected")

    def test_demo_uses_fresh_temporary_database(self):
        import io
        from contextlib import redirect_stdout
        from unittest.mock import patch
        import demo_mrg

        with (patch.object(demo_mrg, "run_demo", wraps=demo_mrg.run_demo) as run,
              patch("builtins.input", side_effect=["ДА", "ДА", "нет", "нет"])):
            for expected in ("detailed", "None"):
                with redirect_stdout(io.StringIO()) as output:
                    demo_mrg.main()
                self.assertIn("study:programming: " + expected, output.getvalue())
                self.assertFalse(run.call_args.args[0].db_path.parent.exists())
        self.assertEqual(run.call_count, 2)

    def test_no_memory_without_approval(self):
        pid, _ = self.gate.propose("response_length", "short")
        self.assertIsNone(self.gate.resolve("response_length"))
        self.gate.decide(pid, False)
        self.assertIsNone(self.gate.resolve("response_length"))

    def test_general_preference(self):
        self.approve("response_length", "short")
        self.assertEqual(self.gate.resolve("response_length", "work"), "short")

    def test_scoped_exception_preserves_general(self):
        self.approve("response_length", "short")
        report = self.approve("response_length", "detailed", "study:programming")
        self.assertEqual(report["classification"], "new_rule")
        self.assertEqual(self.gate.resolve("response_length", "personal"), "short")
        self.assertEqual(self.gate.resolve("response_length", "study:programming"), "detailed")

    def test_replacement_keeps_history(self):
        self.approve("response_length", "short")
        report = self.approve("response_length", "detailed")
        self.assertEqual(report["classification"], "replacement")
        self.assertEqual(len(self.gate.history()), 2)
        self.assertEqual([r["active"] for r in self.gate.history()], [0, 1])

    def test_duplicate_does_not_create_new_version(self):
        self.approve("answer_format", "plain")
        report = self.approve("answer_format", "plain")
        self.assertEqual(report["classification"], "duplicate")
        self.assertEqual(len(self.gate.history()), 1)

    def test_stale_proposal_rejected(self):
        proposal, _ = self.gate.propose("response_length", "short")
        self.approve("response_language", "ru")
        with self.assertRaisesRegex(ValueError, "Память изменилась"):
            self.gate.decide(proposal, True)

    def test_invalid_rule_rejected(self):
        with self.assertRaises(ValueError):
            self.gate.propose("shell_command", "powershell", "general")

    def test_no_double_approval(self):
        proposal, _ = self.gate.propose("response_length", "short")
        self.gate.decide(proposal, True)
        with self.assertRaisesRegex(ValueError, "уже обработано"):
            self.gate.decide(proposal, True)

    def test_unrelated_rule_unchanged(self):
        self.approve("response_language", "ru")
        _, report = self.gate.propose("response_length", "short")
        self.assertTrue(report["unrelated_rules_unchanged"])
        self.assertEqual(self.gate.resolve("response_language"), "ru")


if __name__ == "__main__":
    unittest.main()
