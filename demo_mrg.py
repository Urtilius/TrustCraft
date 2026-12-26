"""Demonstrate TrustCraft MRG without contacting Ollama."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from app.mrg_core import MemoryGate


def propose_and_confirm(engine: MemoryGate, key: str, value: str, scope: str) -> None:
    proposal_id, report = engine.propose(key, value, scope)
    print(f"\nПРЕДЛОЖЕНИЕ #{proposal_id}: {key}={value}, контекст={scope}")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    try:
        answer = input("Для подтверждения введите ДА: ").strip()
    except (EOFError, KeyboardInterrupt):
        answer = ""
    result = engine.decide(proposal_id, approve=answer == "ДА")
    print("РЕШЕНИЕ:", result["status"])


def run_demo(engine: MemoryGate) -> None:
    print("TrustCraft MRG — демонстрация на временной базе")
    print("Данные демонстрации удалятся при выходе. Рабочая память чата не используется.")
    print("Нет вызовов нейросети, интернета или системных команд.")
    propose_and_confirm(engine, "response_length", "short", "general")
    propose_and_confirm(engine, "response_length", "detailed", "study:programming")
    print("\nИТОГ:")
    for scope in ("general", "personal", "study:programming"):
        print(f"  {scope}: {engine.resolve('response_length', scope)}")
    print("\nАктивная память:")
    print(json.dumps(engine.active(), ensure_ascii=False, indent=2))
    print("\nВсе версии:")
    print(json.dumps(engine.history(), ensure_ascii=False, indent=2))


def main() -> None:
    with TemporaryDirectory(prefix="trustcraft-mrg-") as directory:
        run_demo(MemoryGate(Path(directory) / "demo.db"))


if __name__ == "__main__":
    main()
