"""Sélection des cas SCIN : étiquette principale, ex æquo, poids minimal (sans réseau)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "download_scin.py"
_spec = importlib.util.spec_from_file_location("download_scin", _SCRIPT)
scin = importlib.util.module_from_spec(_spec)
sys.modules["download_scin"] = scin
_spec.loader.exec_module(scin)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("{'Psoriasis': 0.7, 'Eczema': 0.3}", ("Psoriasis", 0.7)),
        ("{'Psoriasis': 0.5, 'Eczema': 0.5}", None),       # ex æquo : ambigu
        ("{}", None),
        ("", None),
        ("   ", None),
    ],
)
def test_primary_label(raw, expected):
    assert scin.primary_label(raw) == expected


def _fixtures():
    def case(case_id, *files):
        row = {"case_id": case_id}
        for index, (name, shot) in enumerate(files, start=1):
            row[f"image_{index}_path"] = f"dataset/images/{name}"
            row[f"image_{index}_shot_type"] = shot
        return row

    cases = {
        "1": case("1", ("a.png", "CLOSE_UP"), ("b.png", "AT_DISTANCE"), ("", "")),
        "2": case("2", ("c.png", "CLOSE_UP")),
        "3": case("3", ("d.png", "CLOSE_UP")),
        "4": case("4", ("e.png", "CLOSE_UP")),
    }
    cases["1"]["image_3_path"] = ""
    labels = {
        "1": {"weighted_skin_condition_label": "{'Psoriasis': 0.8, 'Tinea': 0.2}",
              "dermatologist_fitzpatrick_skin_type_label_1": "FST2",
              "dermatologist_fitzpatrick_skin_type_label_2": "FST2",
              "dermatologist_fitzpatrick_skin_type_label_3": "FST3",
              "monk_skin_tone_label_us": "3"},
        "2": {"weighted_skin_condition_label": "{'Eczema': 0.4, 'Psoriasis': 0.35, 'X': 0.25}"},
        "3": {"weighted_skin_condition_label": "{'Urticaria': 1.0}"},       # hors étude
        "4": {"weighted_skin_condition_label": "{'Rosacea': 0.5, 'Acne': 0.5}"},  # ex æquo
    }
    return cases, labels


def test_select_images():
    cases, labels = _fixtures()
    images = scin.select_images(cases, labels)
    assert [(i.case_id, i.image_file, i.study_class) for i in images] == [
        ("1", "a.png", "psoriasis"), ("1", "b.png", "psoriasis"), ("2", "c.png", "eczema")]
    assert images[0].efst == "FST2" and images[0].monk_us == "3"
    assert images[2].efst == ""


def test_min_weight():
    cases, labels = _fixtures()
    images = scin.select_images(cases, labels, min_weight=0.5)
    assert {i.case_id for i in images} == {"1"}


def test_download_refuses_unexpected_paths(tmp_path):
    assert scin.download_one("../secret.png", tmp_path / "x.png") == "chemin refusé"
    assert scin.download_one("dataset/../../x.png", tmp_path / "x.png") == "chemin refusé"
