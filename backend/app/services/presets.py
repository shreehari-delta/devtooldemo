"""Preset example loader."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any, Dict, List, Optional

from backend.app.config import settings


@lru_cache(maxsize=1)
def load_presets() -> List[Dict[str, Any]]:
    path = settings.kb_dir / "presets.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    return raw.get("presets", [])


def get_preset_by_id(preset_id: str) -> Optional[Dict[str, Any]]:
    for p in load_presets():
        if p["id"] == preset_id:
            return p
    return None
