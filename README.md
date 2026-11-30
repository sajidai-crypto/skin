# ESPACE

**E**stimation de la **S**urface **P**soriasique par **A**nalyse **C**olorimétrique **E**xpérimentale

Application locale (Python, Streamlit, OpenCV) qui estime, à partir d'une photographie, le **pourcentage de la surface visible d'un membre** occupé par des **zones cutanées visuellement candidates** (cas d'étude : psoriasis en plaques).

> ⚠️ **Usage expérimental et pédagogique uniquement.** ESPACE ne pose aucun diagnostic. Il détecte des régions *visuellement candidates* selon des critères colorimétriques et texturaux. Les pourcentages portent sur la surface **projetée en 2D** dans l'image, pas sur la surface réelle de la peau. Ils ne remplacent pas l'avis d'un professionnel de santé.

---

## État d'avancement

| Phase | Contenu | État |
|---|---|---|
| A | Analyse, spécifications, architecture | ✅ validée — [documentation/phase_A/](documentation/phase_A/00_LISEZMOI_phase_A.md) |
| B | Initialisation (arborescence, dépendances, scripts, audit des données) | ✅ |
| C | Modules de traitement (`src/`) | 🟡 cœur fait : chargement, validation, prétraitement, membre (M1–M3), zone (A–D), surface, métriques, banc synthétique, pipeline, **descripteurs**, **classification** — 227 tests. Données : **SCIN** ([scin_dataset.md](documentation/scin_dataset.md)) ; premières expériences en cours |
| D | Interface Streamlit (`ui/`) | ⏳ |
| E | Correction manuelle et exports | ⏳ |
| F | Tests et validation | ⏳ |
| G | Documentation, article IMRAD, présentation | 🟡 article AISA'27 (comparaison de backbones) rédigé, 8 pages — à relire |
| H | Finalisation | ⏳ |

Seule la page d'accueil est fonctionnelle à ce stade. Le pipeline d'analyse est utilisable en Python (`src/pipeline.py`) ; les pages d'analyse seront ajoutées en Phase D.

**Objectif de communication** : conférence AISA'27 (Springer LNNS, article en anglais de 8 pages, date limite de soumission le 31/01/2027). **Les images DermNet ne doivent pas servir à entraîner ni à évaluer des modèles** : leur licence l'interdit (voir [07 §10.2](documentation/phase_A/07_amendement_conference.md)). Les expériences utilisent le jeu **SCIN** (Google Research, *SCIN Data Use License*).

Chaîne d'expériences (depuis `psoriasis_surface_app`, Windows) :

```bat
.venv\Scripts\python.exe -I scripts\download_scin.py --root ..\scin
.venv\Scripts\python.exe -I scripts\audit_dataset.py --dataset ..\scin\images --flat-class SCIN --out outputs\scin_audit
.venv\Scripts\python.exe -I scripts\extract_features.py --root ..\scin --out outputs\features\scin_features.csv
.venv\Scripts\python.exe -I scripts\run_experiments.py --features outputs\features\scin_features.csv --out outputs\experiments\scin_v1
```

Le premier script suppose que `..\scin\metadata\` contient déjà `scin_cases.csv`, `scin_labels.csv` et `LICENSE.txt` (voir [scin_dataset.md](documentation/scin_dataset.md)).

**Nouveau concept (29/11, [amendement 08](documentation/phase_A/08_amendement_backbones.md))** : l'article compare 4 backbones pré-entraînés (ResNet-50, DenseNet-121, EfficientNet-B0, ViT-B/16) sur SCIN, en sonde linéaire et en fine-tuning, avec les descripteurs faits main comme référence :

```bat
.venv\Scripts\python.exe -m pip install -r requirements-deep.txt
.venv\Scripts\python.exe -I scripts\download_weights.py
.venv\Scripts\python.exe -I scripts\run_backbones.py --out outputs\backbones\v1 --seeds 0,1,2
.venv\Scripts\python.exe scripts\measure_costs.py --run outputs\backbones\v1
.venv\Scripts\python.exe -I scripts\report_backbones.py --run outputs\backbones\v1
.venv\Scripts\python.exe -I scripts\gradcam_examples.py --run outputs\backbones\v1 --backbone densenet121
```

`measure_costs.py` mesure les coûts **sur secteur uniquement** (sur batterie, le GPU d'un portable est bridé et le script refuse de mesurer) ; il écrit `costs.json`, qui remplace les temps enregistrés pendant l'entraînement. Toute figure Grad-CAM doit être **inspectée visuellement** avant publication (membres seulement, ni visage ni zone intime).

**Contenu de ce dépôt** : le code, les scripts, les tests et la documentation uniquement. L'article AISA'27, les résultats (`outputs/`), les poids pré-entraînés et les données ne sont **pas publiés ici** :
- les poids se téléchargent avec `scripts/download_weights.py`, et leurs empreintes sont dans `models/pretrained/weights_manifest.json` ;
- les données SCIN s'obtiennent auprès de Google Research, sous la *SCIN Data Use License* ;
- les tableaux et figures se régénèrent avec la chaîne de commandes ci-dessus.

---

## Objectifs

1. Segmenter automatiquement le **membre** visible (masque de référence).
2. Segmenter automatiquement les **zones candidates** à l'intérieur du membre (plusieurs méthodes comparables).
3. Permettre la **correction manuelle** des masques.
4. Calculer **P = A_zone / A_membre × 100** avec contrôle qualité et intervalle de sensibilité.
5. Exporter les résultats (PNG, CSV, JSON, PDF) **sans donnée identifiante**.

## Fonctionnalités prévues

- Importation sécurisée (JPG, JPEG, PNG, WEBP) : validation par décodage, limites de taille, suppression des métadonnées EXIF.
- Prétraitement configurable (redimensionnement, débruitage médian, gaussien ou bilatéral ; CLAHE et balance des blancs en option).
- Segmentation du membre : règle de peau YCrCb, modèle de fond, **GrabCut hybride** (défaut).
- Segmentation des zones candidates : HSV, Lab (absolu ou adaptatif), **score combiné érythème + squames + texture** (défaut), K-means.
- Contrôle qualité à trois niveaux (VALIDE / À VÉRIFIER / INVALIDE).
- Correction manuelle (ajout, retrait, suppression de composantes, annulation, import de masque).
- Historique de session et tableau de bord descriptif (en mémoire uniquement).
- Scripts d'évaluation (Dice, IoU, précision, rappel, F1, erreur de surface) et banc d'images synthétiques.

## Technologies

Python 3.11 · Streamlit · OpenCV (headless) · NumPy · SciPy · scikit-image · Pillow · Matplotlib · pandas · Pydantic · fpdf2 · pytest. Les versions exactes sont figées dans [requirements.txt](requirements.txt).

Fonctionnement **100 % local** : aucune API externe, aucun GPU requis, serveur limité à `localhost`, télémétrie Streamlit désactivée.

---

## Installation (Windows 10/11)

Prérequis : **Python 3.11** (lanceur `py` inclus), disponible sur [python.org](https://www.python.org/downloads/windows/).

```bat
cd chemin\vers\psoriasis_surface_app
scripts\install_windows.bat          :: dépendances d'exécution
scripts\install_windows.bat --dev    :: + outils de test et de développement
```

Installation manuelle équivalente :

```bat
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install -r requirements-dev.txt
```

## Lancement

```bat
scripts\run_app.bat
```

ou `.venv\Scripts\python -m streamlit run app.py`, puis ouvrir <http://localhost:8501>.

## Tests

```bat
scripts\run_tests.bat
```

## Audit du jeu de données

Le jeu Kaggle est attendu dans `..\dataset` (à côté du dossier de l'application) ou dans le chemin indiqué par la variable `ESPACE_DATASET_DIR`.

```bat
.venv\Scripts\python -I scripts\audit_dataset.py
```

Résultats : `outputs\dataset_audit\` (inventaire CSV, synthèse JSON, sous-ensemble « plaques »). Analyse et précautions de licence : [documentation/dataset_audit.md](documentation/dataset_audit.md).

---

## Structure

```
psoriasis_surface_app/
├── app.py                 Point d'entrée Streamlit
├── config.py              Constantes et chemins
├── requirements*.txt      Dépendances (versions figées)
├── pyproject.toml         Configuration pytest / ruff / coverage
├── .streamlit/            Configuration Streamlit (localhost, télémétrie off, thème)
├── src/                   Cœur métier (sans Streamlit)            [Phase C]
├── ui/                    Interface Streamlit (pages, composants) [Phase D]
├── scripts/               Installation, lancement, tests, audit, évaluation
├── assets/                Logo, styles
├── sample_images/         Images d'exemple autorisées (synthétiques)
├── tests/                 Tests pytest                            [Phase F]
├── documentation/         Phase A, documentation technique et utilisateur
├── reports/               Articles LaTeX (non publiés dans ce dépôt) [Phase G]
└── presentation/          Présentation et script de démonstration [Phase G]
```

L'architecture détaillée est décrite dans [documentation/phase_A/05_architecture.md](documentation/phase_A/05_architecture.md).

## Limites (résumé)

- Méthodes classiques fondées sur la couleur et la texture : **sensibles au phototype, à l'éclairage, aux ombres et aux reflets**.
- Pourcentage de la surface **projetée** : la courbure du membre comprime les zones situées sur les côtés.
- Aucune surface physique (cm²), aucune évaluation de sévérité, aucun score clinique (PASI, BSA).
- Les valeurs par défaut des paramètres sont **provisoires** et doivent être calibrées sur des images représentatives.

## Licence et données

Le code du projet est à usage académique. Les images des jeux de données tiers restent soumises à **leurs propres licences** et ne sont **ni versionnées ni redistribuées** avec le projet.
