"""Hiérarchie d'exceptions métier d'ESPACE.

Chaque exception porte :

- ``message_fr`` : un message en français, destiné à l'utilisateur ;
- ``detail`` : un détail technique (facultatif), destiné au journal local.

La couche d'interface intercepte :class:`PsoriasisAppError` et affiche
``message_fr`` ; toute autre exception est traitée comme une erreur inattendue
(voir ``documentation/phase_A/05_architecture.md`` §8).
"""

from __future__ import annotations


class PsoriasisAppError(Exception):
    """Erreur métier de l'application (classe de base)."""

    def __init__(self, message_fr: str, detail: str = "") -> None:
        super().__init__(message_fr)
        self.message_fr = message_fr
        self.detail = detail

    def __str__(self) -> str:
        if self.detail:
            return f"{self.message_fr} ({self.detail})"
        return self.message_fr


class ImageValidationError(PsoriasisAppError):
    """Fichier ou image refusé : format, taille, corruption, dimensions, image vide."""


class PreprocessingError(PsoriasisAppError):
    """Échec d'une opération de prétraitement."""


class SegmentationError(PsoriasisAppError):
    """Échec d'une segmentation (classe de base)."""


class BodySegmentationError(SegmentationError):
    """Échec de la segmentation du membre (région de référence)."""


class LesionSegmentationError(SegmentationError):
    """Échec de la segmentation de la zone candidate."""


class MaskConsistencyError(PsoriasisAppError):
    """Masque incohérent : dimensions, type, valeurs non binaires, masque vide."""


class CalculationError(PsoriasisAppError):
    """Calcul impossible : dénominateur nul, résultat hors de [0, 100]."""


class ExportError(PsoriasisAppError):
    """Échec d'un export (PNG, CSV, JSON, PDF)."""
