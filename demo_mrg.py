"""Demonstrate TrustCraft MRG without contacting Ollama."""
import json
from pathlib import Path
from app.mrg_core import MemoryGate

DB = Path(__file__).resolve().parent / "data" / "trustcraft.db"
engine = MemoryGate(DB)


def propose_and_confirm(key: str, value: str, scope: str) -> None:
    proposal_id, report = engine.propose(key, value, scope)
    print(f"\nПРЕДЛОЖЕНИЕ #{proposal_id}: {key}={value}, контекст={scope}")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    answer = input("Подтвердить сохранение? [да/нет]: ").strip().lower()
    result = engine.decide(proposal_id, approve=answer in {"да", "д", "yes", "y"})
    print("РЕШЕНИЕ:", result["status"])


if __name__ == "__main__":
    print("TrustCraft MRG — первая локальная демонстрация")
    print("База:", DB)
    print("Нет вызовов нейросети, интернета или системных команд.")
    propose_and_confirm("response_length", "short", "general")
    propose_and_confirm("response_length", "detailed", "study:programming")
    print("\nИТОГ:")
    for scope in ("general", "personal", "study:programming"):
        print(f"  {scope}: {engine.resolve('response_length', scope)}")
    print("\nАктивная память:")
    print(json.dumps(engine.active(), ensure_ascii=False, indent=2))
    print("\nВсе версии:")
    print(json.dumps(engine.history(), ensure_ascii=False, indent=2))
