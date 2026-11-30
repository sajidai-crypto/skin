# 05 — Architecture logicielle et choix technologiques

---

## 1. Principes directeurs

1. **Séparation stricte interface / métier** : `src/` contient uniquement du Python « pur » (NumPy, OpenCV, scikit-image) et **n'importe jamais Streamlit**. Le même code sert à l'interface, aux scripts d'évaluation et aux tests (ENF-19).
2. **Fonctions pures et sans état** : chaque étape reçoit une image ou des masques et des paramètres, puis renvoie un résultat. Aucun état caché. Le seul état est la session Streamlit, gérée dans `ui/state.py`.
3. **Paramètres typés et validés** : chaque étape a son modèle **Pydantic** (bornes, valeurs par défaut, description). Le même modèle alimente l'interface (bornes des curseurs), la validation, l'export JSON et l'empreinte de reproductibilité.
4. **Orchestration unique** : `src/pipeline.py` enchaîne les étapes. L'interface l'appelle étape par étape ; les scripts l'appellent de bout en bout.
5. **Conventions de données uniques** (§5) : pas de conversion BGR implicite, unités physiques pour Lab et HSV, masques booléens.
6. **Simplicité** : pas de framework supplémentaire, pas de base de données, pas de serveur séparé.

---

## 2. Arborescence proposée (amendée)

Les éléments marqués **[+]** sont des ajouts à la structure de référence ; leur justification figure au §3.

```
psoriasis_surface_app/
├── app.py                         # Point d'entrée Streamlit : configuration de page + navigation
├── config.py                      # Constantes (limites, couleurs, version) + paramètres par défaut
├── requirements.txt               # Dépendances d'exécution (versions figées en Phase B)
├── requirements-dev.txt       [+] # pytest, pytest-cov, ruff, python-pptx
├── pyproject.toml             [+] # Configuration pytest (pythonpath) et ruff
├── README.md
├── .streamlit/
│   └── config.toml            [+] # Thème, maxUploadSize, localhost, télémétrie désactivée
│
├── src/                           # CŒUR MÉTIER — aucun import de Streamlit
│   ├── __init__.py
│   ├── models.py              [+] # Modèles Pydantic : paramètres, résultats, statuts
│   ├── exceptions.py          [+] # Hiérarchie d'exceptions métier (messages en français)
│   ├── image_loader.py            # Décodage Pillow, EXIF, conversion RGB
│   ├── validation.py              # Validation fichier/image + cohérence des masques
│   ├── quality_control.py     [+] # Indicateurs de qualité image et segmentation, statuts
│   ├── color_spaces.py        [+] # Conversions RGB→Lab/HSV/YCrCb en unités physiques
│   ├── features.py            [+] # Statistiques robustes, z-scores, texture locale
│   ├── image_preprocessing.py     # Redimensionnement, débruitage, CLAHE, gray world, gamma
│   ├── body_segmentation.py       # M1 peau YCrCb, M2 modèle de fond, M3 GrabCut hybride
│   ├── lesion_segmentation.py     # A HSV, B Lab, C combinée, D K-means + registre
│   ├── mask_refinement.py         # Morphologie, composantes, filtres de faux positifs
│   ├── manual_correction.py       # Éditeur de masque (couches ajout/retrait, historique)
│   ├── area_calculation.py        # A_membre, A_zone, P, intervalle de sensibilité
│   ├── metrics.py             [+] # Dice, IoU, précision, rappel, F1, erreur de surface
│   ├── pipeline.py            [+] # Orchestration des étapes
│   ├── synthetic.py           [+] # Images synthétiques à vérité terrain exacte
│   ├── visualization.py           # Superpositions, contours, grilles, histogrammes
│   ├── export_manager.py          # PNG, CSV, JSON, ZIP
│   ├── report_pdf.py          [+] # Rapport PDF (fpdf2)
│   └── utilities.py               # Identifiants, horodatage, empreintes, chronométrage, logs
│
├── ui/                        [+] # COUCHE PRÉSENTATION (Streamlit)
│   ├── __init__.py
│   ├── state.py                   # Accès typé à st.session_state + invalidation
│   ├── components.py              # Widgets réutilisables (paramètres, grilles, badges)
│   ├── canvas_adapter.py          # Composant de dessin + solutions de repli
│   ├── texts.py                   # Textes français, avertissements, aides
│   └── pages/
│       ├── p1_accueil.py
│       ├── p2_importation.py
│       ├── p3_pretraitement.py
│       ├── p4_segmentation_membre.py
│       ├── p5_segmentation_zone.py
│       ├── p6_correction.py
│       ├── p7_resultats.py
│       ├── p8_historique.py
│       └── p9_documentation.py
│
├── scripts/                   [+]
│   ├── install_windows.bat        # Crée .venv (py -3.11) et installe les dépendances
│   ├── run_app.bat                # Active .venv puis lance streamlit run app.py
│   ├── run_tests.bat              # pytest + couverture
│   ├── audit_dataset.py           # Inventaire du jeu Kaggle (ajout Phase B)
│   ├── generate_synthetic_images.py
│   ├── evaluate_dataset.py        # Évaluation par lot contre des masques de référence
│   └── benchmark.py               # Temps par étape → CSV
│
├── assets/
│   ├── logo.png
│   └── styles.css
│
├── sample_images/
│   ├── README.md              [+] # Règles : uniquement des images dont l'usage est autorisé
│   └── synthetic/             [+] # Images synthétiques + masques de vérité terrain
│
├── tests/
│   ├── conftest.py            [+] # Fixtures générées (images et masques synthétiques)
│   ├── test_area_calculation.py
│   ├── test_mask_refinement.py
│   ├── test_validation.py
│   ├── test_image_processing.py
│   ├── test_body_segmentation.py      [+]
│   ├── test_lesion_segmentation.py    [+]
│   ├── test_manual_correction.py      [+]
│   ├── test_metrics.py                [+]
│   ├── test_export.py                 [+]
│   ├── test_pipeline_integration.py   [+]
│   ├── test_architecture.py           [+]  # src/ n'importe pas streamlit ; pas de réseau
│   └── test_ui_smoke.py               [+]  # streamlit.testing.v1.AppTest
│
├── documentation/
│   ├── phase_A/               [+] # Ce dossier
│   ├── technical_documentation.md
│   ├── user_guide.md
│   ├── installation_windows.md[+]
│   ├── methodology.md
│   ├── validation_protocol.md [+]
│   └── limitations.md
│
├── reports/
│   └── article/               [+] # (remplace le fichier unique)
│       ├── main.tex
│       ├── references.bib
│       ├── sections/              # 01_introduction.tex … 09_conclusion.tex
│       └── figures/
│
└── presentation/              [+]
    ├── presentation.pptx
    └── demo_script.md
```

---

## 3. Justification des amendements

| Ajout | Justification |
|---|---|
| `ui/` séparé de `src/` | Garantit que le cœur est testable sans interface et réutilisable par les scripts. Les 9 pages deviennent 9 fichiers courts plutôt qu'un `app.py` monolithique |
| `models.py` | Un seul endroit pour les schémas : validation des bornes, export JSON, empreinte des paramètres, génération des widgets |
| `exceptions.py` | Erreurs typées → messages utilisateur cohérents ; aucune exception générique non gérée |
| `quality_control.py` | Distingue la *validation* (entrée acceptable ou non) du *contrôle qualité* (fiabilité probable d'un résultat) |
| `color_spaces.py`, `features.py` | Évitent la duplication entre la segmentation du membre et celle de la zone ; centralisent les pièges d'unités d'OpenCV |
| `metrics.py` | L'évaluation expérimentale est distincte du calcul de surface (rôles différents, tests différents) |
| `pipeline.py` | Une seule définition de l'enchaînement, utilisée par l'interface, les scripts et les tests d'intégration |
| `synthetic.py` | Vérité terrain **exacte**, ce qui permet de tester sans données réelles et sans rien inventer |
| `report_pdf.py` | La mise en page du PDF est volumineuse ; la séparer garde `export_manager` lisible |
| `scripts/` | Installation et lancement en un double-clic sous Windows ; évaluation et benchmark reproductibles |
| `.streamlit/config.toml` | Confidentialité (localhost, pas de télémétrie), limite d'upload, thème |
| `reports/article/` multi-fichiers | Rédaction par section, budget de pages maîtrisé, compilation MiKTeX |
| `presentation/` | Livrables de la Phase G |

---

## 4. Vues d'architecture

### 4.1 Vue en couches

```
┌────────────────────────────────────────────────────────────────────────┐
│ PRÉSENTATION (Streamlit)                       app.py · ui/            │
│  navigation · 9 pages · widgets · badges d'état · cache · canevas      │
└───────────────────────────────┬────────────────────────────────────────┘
                                │ modèles Pydantic (paramètres) ↓  résultats ↑
┌───────────────────────────────▼────────────────────────────────────────┐
│ ORCHESTRATION                                  src/pipeline.py         │
└───────────────────────────────┬────────────────────────────────────────┘
┌───────────────────────────────▼────────────────────────────────────────┐
│ DOMAINE — traitement d'image (pur Python, sans interface)              │
│  image_loader · validation · quality_control · image_preprocessing     │
│  color_spaces · features · body_segmentation · lesion_segmentation     │
│  mask_refinement · manual_correction · area_calculation · metrics      │
└───────────────────────────────┬────────────────────────────────────────┘
┌───────────────────────────────▼────────────────────────────────────────┐
│ SORTIES                visualization · export_manager · report_pdf     │
└───────────────────────────────┬────────────────────────────────────────┘
┌───────────────────────────────▼────────────────────────────────────────┐
│ SOCLE        models · exceptions · utilities · config · synthetic      │
│ Bibliothèques : OpenCV · NumPy · SciPy · scikit-image · Pillow ·       │
│                 Matplotlib · pandas · Pydantic · fpdf2                 │
└────────────────────────────────────────────────────────────────────────┘
```

### 4.2 Flux de données du pipeline

```
 Fichier (octets)
   │  validation.validate_file_bytes()  →  image_loader.load_image_from_bytes()
   ▼
 LoadedImage : RGB uint8 d'origine, sans EXIF, identifiant aléatoire
   │  image_preprocessing.resize_to_max_side()      quality_control.assess_image()
   ▼
 Image de travail (côté ≤ 1024 px) ─────────────────────────────► indicateurs qualité
   │  image_preprocessing.preprocess(PreprocessingParams)
   ▼
 Image prétraitée  I
   │
   ├──► body_segmentation.segment_body(I, BodyParams)
   │        └─► mask_refinement.refine_body_mask() ─► M_auto ─► quality_control (membre)
   │                                                     │
   │                          manual_correction (option) ▼
   │                                                  M_final
   │                                                     │
   └──► lesion_segmentation.segment_lesions(I, M_final, méthode, LesionParams)
            └─► mask_refinement.refine_lesion_mask() ─► L_auto[A|B|C|D] ─► QC zone
                                                     │
                          manual_correction (option) ▼
                        L_final = ((L_auto ∪ Ajouts) \ Retraits) ∩ M_final
                                                     │
                     area_calculation.compute_area(M_final, L_final)
                                                     ▼
                     AreaResult : A_membre, A_zone, P, [P−, P+], composantes
                                                     │
                     quality_control.combine_status() ─► AnalysisResult
                                                     │
              ┌──────────────────────┬───────────────┼────────────────────┐
              ▼                      ▼               ▼                    ▼
        visualization          export_manager    report_pdf       historique (session)
```

### 4.3 Dépendances entre modules

> Diagramme Mermaid : rendu natif sur GitHub et GitLab ; dans VS Code, installer l'extension *Markdown Preview Mermaid Support*.

```mermaid
flowchart TD
    subgraph UI["ui/ (Streamlit)"]
        APP[app.py] --> PAGES[ui/pages/*]
        PAGES --> STATE[ui/state.py]
        PAGES --> COMP[ui/components.py]
        PAGES --> CANVAS[ui/canvas_adapter.py]
    end
    PAGES --> PIPE[src/pipeline.py]
    PIPE --> LOAD[image_loader] & VAL[validation] & QC[quality_control]
    PIPE --> PRE[image_preprocessing] & BODY[body_segmentation] & LES[lesion_segmentation]
    PIPE --> REF[mask_refinement] & AREA[area_calculation] & MAN[manual_correction]
    BODY --> CS[color_spaces] & FEAT[features] & REF
    LES --> CS & FEAT & REF
    PRE --> CS
    QC --> CS & FEAT
    AREA --> VAL
    PAGES --> VIS[visualization] & EXP[export_manager] & PDF[report_pdf]
    PDF --> VIS
    SCRIPTS[scripts/*] --> PIPE & MET[metrics] & SYN[synthetic]
    ALL(("tous les modules src")) -.-> MODELS[models] & EXC[exceptions] & UTIL[utilities] & CFG[config]
```

### 4.4 Maquette de l'interface (gabarit commun aux pages)

```
┌──────────────────────┬──────────────────────────────────────────────────────┐
│  [logo] Surface cut. │  Étape 5/7 — Segmentation de la zone candidate        │
│                      │  ──────────────────────────────────────────────────── │
│  ● 1 Accueil         │  ┌──────────── Paramètres ───────────┐ ┌── Aperçu ──┐ │
│  ✓ 2 Importation     │  │ Méthode : (A)(B)(●C)(D)            │ │            │ │
│  ✓ 3 Prétraitement   │  │ ▸ Érythème  k_a  [====|----] 2.0   │ │  image +   │ │
│  ⚠ 4 Membre          │  │ ▸ Squames   k_L  [===|-----] 2.0   │ │  overlay   │ │
│  ○ 5 Zone candidate  │  │ ▸ Texture   fenêtre [7]            │ │            │ │
│  ○ 6 Correction      │  │ ▸ Morphologie / taille min.        │ └────────────┘ │
│  ○ 7 Résultats       │  └────────────────────────────────────┘                │
│  ─────────────────── │  Onglets : [Masque] [Superposition] [Cartes] [Comparer]│
│  8 Historique        │  ┌──────────────────────────────────────────────────┐ │
│  9 Documentation     │  │ Méthode │  P (%)  │ Dice vs C │ Statut           │ │
│  ─────────────────── │  └──────────────────────────────────────────────────┘ │
│  ID : ANA-20261126-… │                         [◂ Précédent]  [Suivant ▸]    │
│  ⓘ Usage expérimental│                                                       │
│    — pas un diagnostic│                                                      │
│  [Nouvelle analyse]  │                                                       │
└──────────────────────┴──────────────────────────────────────────────────────┘
```

*(Le nom affiché de l'application reste à choisir ; « Surface cutanée » est un libellé provisoire.)*

---

## 5. Conventions de données (contrat entre modules)

| Objet | Convention |
|---|---|
| Image | `np.ndarray` **RGB** `uint8`, forme (H, W, 3), C-contiguë. Chargement par **Pillow** (donc RGB natif) ; aucune image BGR ne circule entre modules |
| Masque | `np.ndarray` **`bool`**, forme (H, W). Conversion 0/255 uniquement aux frontières (affichage, export, appels OpenCV) |
| Lab | `float32`, **L\* ∈ [0, 100]**, a\* et b\* signés ≈ [−128, 127], calculé par `cv2.cvtColor` sur RGB float32 / 255 |
| HSV | `float32`, **H en degrés ∈ [0, 360)**, S et V ∈ [0, 1] ; plages de teinte « circulaires » (p. ex. 330° → 20°) gérées explicitement |
| YCrCb | `uint8` (convention de la règle de Chai & Ngan) |
| Résolution | Tous les masques sont à la **résolution de travail**. Le facteur d'échelle vers l'original est conservé |
| Coordonnées | (x, y) = (colonne, ligne), origine en haut à gauche |
| Paramètres | Modèles Pydantic immuables (`frozen=True`) → hachables et utilisables comme clés de cache |

### 5.1 Principaux modèles (`src/models.py`)

```
ImageLimits             max_upload_mb, min_side, max_pixels, max_aspect_ratio
PreprocessingParams     max_side, denoise_method, median_ksize, gaussian_sigma,
                        bilateral_d/σc/σs, clahe_enabled, clahe_clip, clahe_tiles,
                        gray_world_enabled, gamma
BodySegmentationParams  method (M1|M2|M3), ycrcb ranges, border_ratio, n_bg_clusters,
                        delta_e_min, grabcut_iter, grabcut_max_side, roi?,
                        refine: BodyRefinementParams
LesionSegmentationParams method (A|B|C|D), hsv: HsvParams, lab: LabParams,
                        combined: CombinedParams, kmeans: KMeansParams,
                        refine: LesionRefinementParams
QualityIssue            code, severity (info|warning|blocking), message_fr, value, threshold
QualityStatus           enum : VALIDE | A_VERIFIER | INVALIDE
AreaResult              body_px, lesion_px, percent, percent_low, percent_high,
                        n_components, mean_component_px, max_component_px, removed_outside_px
AnalysisResult          analysis_id, timestamp, app_version, library_versions,
                        all params, body_method, lesion_method, area: AreaResult,
                        status, issues[], manual_correction: bool,
                        manual_changed_fraction, params_hash, disclaimer
```

---

## 6. Correction manuelle : stratégie technique

**Contrainte** : Streamlit n'offre pas de dessin natif. D'anciennes versions du composant de référence, `streamlit-drawable-canvas`, étaient **incompatibles avec les versions récentes de Streamlit** (affichage de l'image de fond).

**Vérification de la Phase B** : la version **0.13.0** encode elle-même l'image de fond et exige `streamlit ≥ 1.53`. Le test de fumée (`tests/test_ui_smoke.py`) réussit avec Streamlit 1.67.0. Le rendu interactif sera vérifié dans le navigateur en Phase E. Les solutions de repli restent prévues par sécurité.

**Architecture retenue — adaptateur avec repli** (`ui/canvas_adapter.py`) :

| Niveau | Outil | Dépendance | Fonctions |
|---|---|---|---|
| 1 (préféré) | Canevas de dessin | `streamlit-drawable-canvas` (version compatible ou figée) | Pinceau libre, rectangle, polygone ; modes Ajouter / Retirer ; taille du pinceau |
| 2 | Sélection par clic | `streamlit-image-coordinates` | Supprimer la composante cliquée ; baguette magique (EF-37) |
| 3 (toujours disponible) | Widgets Streamlit natifs | aucune | Suppression de composantes par numéro (étiquettes dessinées sur l'image) ; ajout ou retrait de formes paramétriques (cercle ou rectangle réglés par curseurs, avec aperçu en direct) ; **import d'un masque PNG** retouché dans un logiciel externe |

Le modèle métier reste identique quel que soit l'outil (`src/manual_correction.py`) :

```
MaskEditor(base_mask)                 # masque automatique, conservé intact
  ├─ add_layer    : bool H×W          # union des ajouts
  ├─ remove_layer : bool H×W          # union des retraits
  ├─ history      : pile d'opérations (annuler)
  ├─ apply(op)    : ajoute un trait, une forme, une composante, un masque importé…
  ├─ undo() / reset()
  ├─ final_mask() = ((base ∪ add) \ remove) [∩ M_final pour la zone]
  └─ changed_fraction() = |final Δ base| / |M_final|
```

Les opérations s'appliquent dans l'ordre chronologique, de sorte qu'un retrait suivi d'un ajout au même endroit donne « ajouté ». L'historique est donc une liste d'opérations rejouées, et non deux couches figées.

---

## 7. Gestion de l'état Streamlit (`ui/state.py`)

Streamlit ré-exécute la page à chaque interaction. L'état d'une analyse est donc un objet unique dans `st.session_state` :

```
AnalysisSession
  analysis_id, loaded_image (original + travail), quality_report
  preprocess  : (params, image)
  body        : (params, M_auto, qc)        + body_editor  : MaskEditor
  lesion      : {méthode → (params, L_auto, maps, qc)} + lesion_editor : MaskEditor
  selected_lesion_method
  result      : AnalysisResult | None
history : list[HistoryEntry]   (≤ 50, miniatures 256 px)
```

**Invalidation en cascade** : chaque étape mémorise l'empreinte de ses entrées (empreinte de l'étape amont + empreinte de ses paramètres). Si un paramètre amont change, toutes les étapes aval sont marquées « à recalculer » et leurs corrections manuelles sont **signalées** (l'utilisateur choisit de les conserver si les dimensions sont inchangées, ou de les réinitialiser).

**Cache** : les fonctions coûteuses sont enveloppées dans `st.cache_data` dans la couche `ui/`, avec pour clé (`analysis_id`, `params.model_dump_json()`). Les tableaux NumPy sont passés en arguments préfixés par `_`, que Streamlit ne hache pas, ce qui évite de hacher des images à chaque ré-exécution.

---

## 8. Gestion des erreurs et journalisation

```
PsoriasisAppError                (message_fr pour l'utilisateur + détail technique)
├── ImageValidationError         format, taille, corruption, vide, dimensions
├── PreprocessingError
├── SegmentationError
│   ├── BodySegmentationError
│   └── LesionSegmentationError
├── MaskConsistencyError         dimensions, type, inclusion, masque vide
├── CalculationError             dénominateur nul, résultat hors [0, 100]
└── ExportError
```

- La couche `ui/` intercepte `PsoriasisAppError` → `st.error(message_fr)`. Toute autre exception est interceptée par un garde-fou générique (« Erreur inattendue », trace dans le log local), et l'application **ne s'arrête jamais**.
- Journalisation par `logging` (niveau INFO, console uniquement), avec des durées par étape. **Jamais** de pixels, de noms de fichiers ni de chemins utilisateur.

---

## 9. Choix technologiques

| Besoin | Choix | Alternatives écartées | Justification |
|---|---|---|---|
| Langage | **Python 3.11** (`py -3.11`, déjà installé) | 3.14 (Python par défaut du poste) | Version demandée ; écosystème scientifique stable avec des wheels Windows disponibles pour toutes les dépendances |
| Interface | **Streamlit**, navigation `st.navigation` + `st.Page` | Dossier `pages/` (ancienne API), Gradio, PyQt | Imposé ; l'API `st.navigation` permet un ordre, des titres et des icônes maîtrisés ainsi qu'un verrouillage conditionnel des pages |
| Vision | **opencv-python-headless** | opencv-python | Pas besoin des fenêtres HighGUI ; évite les conflits Qt ; installation plus légère |
| Traitement scientifique | **scikit-image** + **SciPy** (`ndimage`) | Tout en OpenCV | `remove_small_objects`, `regionprops`, filtres de rang, remplissage des trous : APIs claires et testées. SciPy est déclaré explicitement car il est importé directement |
| Décodage d'image | **Pillow** | `cv2.imdecode` | Orientation EXIF, détection des bombes de décompression, modes (RGBA, P, L), erreurs explicites ; renvoie du RGB |
| Calcul | **NumPy** | — | — |
| Graphiques | **Matplotlib** | Plotly | Demandé ; figures statiques réutilisables dans le PDF et l'article |
| Tableaux / CSV | **pandas** | module `csv` | Déjà dépendance de Streamlit ; tableau de bord et CSV d'historique |
| Validation | **Pydantic v2** | dataclasses | Bornes, sérialisation JSON, schéma ; « pertinent » ici car les paramètres sont nombreux et exportés |
| PDF | **fpdf2** | reportlab, `matplotlib.backends.backend_pdf` | Pur Python, léger, images + texte multi-lignes ; police standard compatible avec les accents français (cp1252) ; plus simple que reportlab pour un rapport de 2 à 3 pages |
| Dessin | **streamlit-drawable-canvas** + repli | Composant React sur mesure | Un composant sur mesure exigerait une chaîne Node.js, ce qui est disproportionné (voir §6) |
| Clic sur image | **streamlit-image-coordinates** | — | Léger ; sert à la suppression de composantes et à la baguette magique |
| Tests | **pytest**, **pytest-cov**, `streamlit.testing.v1.AppTest` | unittest | Standard ; AppTest permet des tests de fumée de l'interface sans navigateur |
| Qualité du code | **ruff** (dev) | flake8 + black | Un seul outil rapide |
| Présentation | **python-pptx** (dev) | Rédaction manuelle | Génération scriptée, donc reproductible, du fichier `.pptx` |
| Article | **LaTeX** (`article`, une colonne, `babel` français) + **BibTeX**, compilé avec **MiKTeX** (installé, version 25.12) | Word | Demandé ; compilation locale possible |

**Versions (Phase B, 27/11/2026)** : figées dans `requirements.txt` après une installation réelle dans un environnement virtuel Python 3.11.9 neuf et le passage des tests de fumée : Streamlit 1.67.0, opencv-python-headless 5.1.0.95, NumPy 2.4.6, SciPy 1.17.1, scikit-image 0.26.0, Pillow 13.0.0, Matplotlib 3.11.2, pandas 3.1.1, Pydantic 2.14.4, fpdf2 2.9.0, streamlit-drawable-canvas 0.13.0, streamlit-image-coordinates 0.4.1. L'environnement complet (dépendances transitives incluses) est consigné dans `requirements-lock.txt`.

---

## 10. Déploiement et exécution

```
scripts\install_windows.bat   →  py -3.11 -m venv .venv
                                 .venv\Scripts\python -m pip install -r requirements.txt
scripts\run_app.bat           →  .venv\Scripts\streamlit run app.py   (http://localhost:8501)
scripts\run_tests.bat         →  .venv\Scripts\python -m pytest --cov=src
```

Aucune connexion Internet n'est requise après l'installation des dépendances.
