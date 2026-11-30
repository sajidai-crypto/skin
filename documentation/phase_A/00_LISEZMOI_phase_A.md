# Phase A — Analyse, spécifications et architecture

> **Projet** : estimation automatique du pourcentage de surface d'une zone cutanée visuellement candidate (psoriasis en plaques) par rapport à la surface visible d'un membre.
> **Statut** : ✅ **validée le 27/11/2026** (réponses et amendements en fin de document).
> **Date de rédaction** : 26/11/2026

## Contenu du dossier

| # | Document | Livrable demandé |
|---|---|---|
| 01 | [Note de cadrage](01_note_de_cadrage.md) | Contexte, problématique, objectifs, périmètre, hypothèses, risques, cadre éthique |
| 02 | [État de l'art](02_etat_de_l_art.md) | Méthodes classiques ; statut implémenté / étudié / perspective ; références |
| 03 | [Spécifications fonctionnelles](03_specifications_fonctionnelles.md) | 63 exigences EF priorisées (dont EF-63, ajoutée en Phase B), entrées/sorties, statuts de qualité, scénarios, pages |
| 04 | [Spécifications non fonctionnelles](04_specifications_non_fonctionnelles.md) | 55 exigences ENF mesurables (performance, confidentialité, reproductibilité…) |
| 05 | [Architecture](05_architecture.md) | Arborescence amendée, diagrammes (couches, flux, dépendances, maquette), conventions, choix techniques |
| 06 | [Stratégie algorithmique](06_strategie_algorithmique.md) | Pipeline détaillé, paramètres par défaut, contrôle qualité, calcul, étude cm², métriques |
| 08 | [Amendement backbones](08_amendement_backbones.md) | **29/11** : **nouveau concept** de l'article — comparaison de 4 backbones pré-entraînés (ResNet-50, DenseNet-121, EfficientNet-B0, ViT-B/16) sur SCIN, en sonde linéaire et en fine-tuning, avec les descripteurs faits main comme référence ; GPU RTX 5080 |
| 07 | [Amendement conférence](07_amendement_conference.md) | **27/11** : ajout de la classification, jeu DermNet, biais de source mesuré ; **§10** : conférence AISA'27 (LNNS, 8 pages, 31/01/2027), **licence DermNet incompatible avec l'entraînement et le test de modèles**, options de données, modules de base réalisés — *décision sur les données attendue* |

## Synthèse en 10 points

1. **Mesure** : P = |L ∩ M| / |M| × 100, en pixels, sur la **surface visible projetée** en 2D. Ce n'est ni la surface réelle (biais géométrique pouvant atteindre environ 36 % sur un membre cylindrique), ni la BSA, ni le PASI.
2. **Architecture** : cœur métier `src/` en Python pur, **sans Streamlit** (testable et réutilisable) ; interface `ui/` en 9 pages ; orchestration unique `pipeline.py` ; paramètres typés en Pydantic.
3. **Membre** : 3 méthodes (peau YCrCb, modèle de fond estimé sur la bordure, **GrabCut hybride par défaut**). **Remplissage des trous** obligatoire pour que les lésions restent dans le dénominateur.
4. **Zone candidate** : 4 méthodes (HSV fixe, Lab absolu/adaptatif, **score combiné érythème + squames + texture par défaut**, K-means).
5. **Seuils relatifs à la peau du sujet** (médiane et MAD robustes dans le membre) pour réduire la dépendance au phototype et à l'éclairage. Ce biais reste néanmoins une limite majeure, analysée et non masquée.
6. **Garde-fou** contre les images sans lésion : seuil plancher z_min, de sorte qu'Otsu ou K-means ne « trouvent » pas toujours quelque chose.
7. **Contrôle qualité** à trois niveaux (VALIDE / À VÉRIFIER / INVALIDE) avec motifs ; **P n'est pas affiché comme résultat si le statut est INVALIDE**. Un intervalle de sensibilité au contour [P−, P+] accompagne P.
8. **Correction manuelle** : couches ajout/retrait rejouables, distinction masque automatique / corrigé / final, solution de repli si le composant de dessin est incompatible.
9. **Exports** PNG/CSV/JSON/PDF sans donnée identifiante (EXIF supprimés, nom de fichier non conservé, identifiant aléatoire). Exécution 100 % locale, `localhost`, télémétrie désactivée.
10. **Validation** : banc **synthétique** à vérité terrain exacte (qui vérifie l'implémentation, pas la performance clinique) et protocole pour des images réelles annotées (Dice, IoU, précision, rappel, F1, erreur de surface, Bland–Altman). **Aucun résultat inventé.**

## Environnement constaté sur le poste

| Élément | Constat | Conséquence |
|---|---|---|
| Python | 3.10, 3.11, 3.13 et 3.14 installés ; **3.14 par défaut** | L'environnement virtuel sera créé explicitement avec `py -3.11` |
| VS Code | 1.147 | — |
| LaTeX | MiKTeX 25.12 (`pdflatex`) | L'article pourra être compilé et vérifié localement |
| Dossier projet | vide au départ | Projet créé dans `psoriasis_surface_app/` |

## Décisions techniques prises

| Décision | Choix | Référence |
|---|---|---|
| Séparation interface / métier | `src/` sans Streamlit, `ui/` séparé | 05 §1–3 |
| Navigation | `st.navigation` + `st.Page`, 9 pages | 05 §9 |
| OpenCV | `opencv-python-headless` | ENF-45 |
| Résolution de travail | côté max. 1024 px (GrabCut à 512 px) | 06 §2, §3.3 |
| Unités couleur | Lab en unités CIE, HSV en degrés (pas les échelles 8 bits d'OpenCV) | 05 §5 |
| Méthode membre par défaut | M3 GrabCut hybride | 06 §3.3 |
| Méthode zone par défaut | C score combiné | 06 §4.4 |
| Watershed, GLCM, LBP | étudiés, **non implémentés** (justifiés) | 02 §2 |
| Surface en cm² | **non implémentée** (étude géométrique fournie) | 06 §6.3 |
| PDF | fpdf2 | 05 §9 |
| Correction manuelle | canevas si compatible, sinon repli (clic, formes, import PNG) | 05 §6 |
| Langue | interface, documentation, docstrings et commentaires en **français** ; identifiants Python en **anglais** (convention, cohérent avec les noms de modules imposés) | — |
| Article | LaTeX multi-fichiers + BibTeX, compilation MiKTeX | 05 §2 |

## Validation (27/11/2026)

| Point | Réponse | Conséquence |
|---|---|---|
| 1. Architecture amendée | Validée | Mise en place en Phase B |
| 2. Images | Jeu **Kaggle** placé dans `projet_conference\dataset` | Audité en Phase B : jeu de classification sans masques, classe PSORIASIS hétérogène, filigrane DermNet, licence à vérifier → voir [dataset_audit.md](../dataset_audit.md) |
| 3. Langue du code | Validée | Identifiants en anglais ; commentaires, docstrings et interface en français |
| 4. Périmètre | Exclusion des cm² ; pas d'annotation de sévérité | Conforme au périmètre proposé |
| 5. Nom | Laissé au choix | **ESPACE** — *Estimation de la Surface Psoriasique par Analyse Colorimétrique Expérimentale* |

## Amendements issus de la Phase B

| Sujet | Amendement |
|---|---|
| Risque R1 (canevas) | **Levé côté Python** : `streamlit-drawable-canvas` 0.13.0 ne dépend plus de l'API interne qui posait problème et exige `streamlit ≥ 1.53` ; test de fumée réussi avec Streamlit 1.67.0. Le rendu interactif sera vérifié dans le navigateur en Phase E |
| Versions | OpenCV **5.1**, NumPy 2.4, Pillow 13, pandas 3.1, scikit-image 0.26 : toutes les API du pipeline ont été vérifiées par des appels réels |
| scikit-image 0.26 | `remove_small_objects(min_size=…)` est déprécié → filtrage par taille implémenté avec `cv2.connectedComponentsWithStats` (API stable) |
| Formats | **WEBP** ajouté (EF-01) |
| Nouvelle exigence **EF-63** | **Zones d'exclusion** : pixels non évaluables (filigrane, reflet, pansement) retirés du numérateur **et** du dénominateur ; voir [dataset_audit.md §8](../dataset_audit.md) |
