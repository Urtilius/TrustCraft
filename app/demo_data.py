"""First desktop launch. All sample records belong to the demo database."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .mrg_core import MemoryGate
from .record_memory import RecordGate


def _seed(path):
    gate = MemoryGate(path)
    for key, value, scope in (
        ('response_length', 'short', 'general'),
        ('response_length', 'detailed', 'work'),
        ('examples', 'on', 'work'),
    ):
        proposal, _ = gate.propose(key, value, scope)
        gate.decide(proposal, True)

    records = RecordGate(gate)
    for key, scope, value in (
        ('город', 'general', 'Казань'),
        ('учёба', 'work', 'Я изучаю Python'),
        ('хобби', 'personal', 'Фотография'),
    ):
        token, _ = records.propose('fact', key, scope, value)
        records.decide(token, True)
    for due in ('2027-01-15', '2027-01-20'):
        token, _ = records.propose(
            'plan', 'доклад', 'work', 'Показать, как робот объезжает препятствия', due=due
        )
        records.decide(token, True)


def ensure_demo(directory: Path) -> Path:
    path = directory / 'demo.db'
    if not os.path.lexists(path):
        directory.mkdir(parents=True, exist_ok=True)
        # Publish only a complete database. Never replace a concurrent winner.
        with TemporaryDirectory(dir=directory, prefix='.demo-') as tmp:
            candidate = Path(tmp) / 'demo.db'
            _seed(candidate)
            try:
                if os.name == 'nt':
                    candidate.rename(path)  # On Windows rename refuses an existing file.
                else:
                    os.link(candidate, path)
            except FileExistsError:
                pass

    if path.is_symlink() or not path.is_file():
        raise OSError('Для демонстрации нужен обычный файл data/demo.db.')
    personal = directory / 'trustcraft.db'
    if personal.exists() and path.samefile(personal):
        raise OSError('Демонстрационная и личная базы должны быть разными файлами.')
    return path
