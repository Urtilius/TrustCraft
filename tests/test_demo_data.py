import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from app.demo_data import ensure_demo
from app.mrg_core import MemoryGate
from app.record_memory import RecordGate


class DemoDataTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name) / 'data'

    def test_first_start(self):
        gate = MemoryGate(ensure_demo(self.data))
        self.assertEqual(gate.settings('general'), {'response_length': 'short'})
        self.assertEqual(gate.settings('work'), {'response_length': 'detailed', 'examples': 'on'})
        records = RecordGate(gate)
        self.assertEqual([r['value'] for r in records.records('general')], ['Казань'])
        self.assertIn('Фотография', [r['value'] for r in records.records('personal')])
        self.assertIn('Я изучаю Python', [r['value'] for r in records.records('work')])
        versions = records.history('plan', 'доклад', 'work')
        self.assertEqual([(r['due'], r['active']) for r in versions],
                         [('2027-01-15', 0), ('2027-01-20', 1)])
        self.assertFalse((self.data / 'trustcraft.db').exists())

    def test_restart_preserves_both_files(self):
        self.data.mkdir()
        personal = self.data / 'trustcraft.db'
        personal.write_bytes(b'private')
        path = ensure_demo(self.data)
        gate = MemoryGate(path)
        gate.decide(gate.propose('tone', 'friendly', 'general')[0], True)
        before = path.read_bytes()
        self.assertEqual(ensure_demo(self.data).read_bytes(), before)
        self.assertEqual(personal.read_bytes(), b'private')

    def test_failed_setup_is_retryable(self):
        with patch('app.demo_data._seed', side_effect=OSError('interrupted')):
            with self.assertRaises(OSError):
                ensure_demo(self.data)
        self.assertEqual(list(self.data.iterdir()), [])
        self.assertTrue(ensure_demo(self.data).is_file())

    def test_does_not_replace_another_launch(self):
        def other_launch(candidate):
            candidate.write_bytes(b'second')
            (self.data / 'demo.db').write_bytes(b'first')
        with patch('app.demo_data._seed', side_effect=other_launch):
            self.assertEqual(ensure_demo(self.data).read_bytes(), b'first')

    def test_alias_to_personal_database_is_rejected(self):
        self.data.mkdir()
        personal = self.data / 'trustcraft.db'
        personal.write_bytes(b'private')
        try:
            os.link(personal, self.data / 'demo.db')
        except OSError:
            self.skipTest('Filesystem does not support hard links')
        with self.assertRaises(OSError):
            ensure_demo(self.data)
        self.assertEqual(personal.read_bytes(), b'private')
