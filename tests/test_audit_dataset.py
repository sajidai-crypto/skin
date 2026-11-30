"""Tests de la classification des noms de fichiers du script d'audit."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "audit_dataset.py"
_spec = importlib.util.spec_from_file_location("audit_dataset", _SCRIPT)
audit = importlib.util.module_from_spec(_spec)
sys.modules["audit_dataset"] = audit  # requis par @dataclass avant exécution
_spec.loader.exec_module(audit)


@pytest.mark.parametrize(
    ("stem", "expected"),
    [
        ("Psoriasis-Chronic-Plaque-170", "psoriasis - plaques chroniques"),
        ("Psoriasis-Chronic-Plaque-170_jpeg.rf.bcba7319835e212dc689056e7beaacea",
         "psoriasis - plaques chroniques"),
        ("psoriasis-inversus-12", "psoriasis - inverse"),
        ("psoriasis-hand-3", "psoriasis - main et doigts"),
        # Régression : « planus » contient « anus » mais n'est pas une zone intime.
        ("lichen-planus-98", "autre dermatose : lichen-planus"),
        ("lichen-planus-palm-soles-2", "autre dermatose : lichen-planus-palm-soles"),
        ("lichen-planus-penis-4", "exclu - zone intime"),
        ("08psoriasisanus", "exclu - zone intime"),
        ("08lsaanal", "exclu - zone intime"),
        ("08glutealpinking", "exclu - zone intime"),
        ("psoriasis-histology-5", "exclu - histologie (pas une photographie cutanee)"),
    ],
)
def test_classify_psoriasis_class_names(stem: str, expected: str) -> None:
    _, subcategory, _ = audit.classify_name("PSORIASIS", stem)
    assert subcategory == expected


def test_roboflow_suffix_is_detected_and_stripped() -> None:
    base, _, roboflow = audit.classify_name(
        "PSORIASIS", "lichen-planus-12_jpg.rf.3762cb25f32880736bc6182c622af46a")
    assert roboflow is True
    assert base == "lichen-planus-12"


def test_normal_class_is_not_subclassified() -> None:
    _, subcategory, roboflow = audit.classify_name("NORMAL", "img494")
    assert subcategory == "normal"
    assert roboflow is False
