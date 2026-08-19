"""Smoke-test real ANCHOR assets, routing, and all supported retrieval directions.

Run from anchor_demo: python verify_system.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.gateway import ANCHORGateway
from modules.loader import get_system

ROUTES = (
    ("optical", "optical"), ("optical", "s1"), ("optical", "s2"),
    ("s1", "s1"), ("s1", "s2"), ("s1", "optical"),
    ("s2", "s2"), ("s2", "s1"), ("s2", "optical"),
    ("pan", "pan"), ("pan", "ms"), ("ms", "ms"), ("ms", "pan"),
)


def main() -> None:
    state = get_system()
    if state.using_mock_data:
        raise RuntimeError("Verification requires real models, galleries, and FAISS indexes.")
    if state.load_errors:
        raise RuntimeError(f"Loader errors: {state.load_errors}")

    gateway = ANCHORGateway(state)
    for source, target in ROUTES:
        result = gateway.query_from_gallery(source, target, query_index=0, top_k=5)
        if result.num_results != 5 or any(item["image"] is None for item in result.results):
            raise RuntimeError(f"Route failed: {source} -> {target}")
        print(f"PASS  {source:7} -> {target:7}  first={result.results[0]['gallery_idx']}")
    print("PASS  real assets, models, indexes, labels, images, and all routes")


if __name__ == "__main__":
    main()
