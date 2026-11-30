# Jeu de données SCIN — sous-ensemble d'étude

> **Date** : 27/11/2026. **Décision** : amendement 07 §10.8 (option O1).
> Données stockées hors du projet, dans `projet_conference/scin/` (non versionnées).

## 1. Source et licence

- **SCIN** (*Skin Condition Image Network*), Google Research, 2024. Images envoyées volontairement, après consentement numérique, par des internautes aux États-Unis via une application de don d'images (étude de mars à novembre 2023). Étiquettes de condition par des dermatologues, Fitzpatrick estimé par les dermatologues (eFST), teinte Monk estimée par des évaluateurs non spécialistes (eMST).
- Dépôt : <https://github.com/google-research-datasets/scin>. Données : compartiment public Google Cloud `dx-scin-public-data`.
- **Licence** : *SCIN Data Use License*, texte conservé dans `scin/metadata/LICENSE.txt` (lu le 27/11/2026) :
  - autorisé : reproduire et partager le matériel, produire et partager des **œuvres adaptées** (§2(a)(1)) ;
  - obligations lors du partage (§3(a)) : identification des auteurs et avis fournis par le concédant, **mention de la licence** (texte ou lien), **indication des modifications** ;
  - **interdit** : toute tentative de **ré-identification** ou de rapprochement des personnes (§3(b)), sous peine de résiliation immédiate des droits ;
  - le texte ne contient ni restriction non commerciale ni interdiction d'apprentissage automatique.
- Le jeu peut contenir des images sensibles ou choquantes (avertissement du dépôt). **15 images sont dupliquées** (42 occurrences) et **1 fichier manque** (anomalies connues du dépôt).

**Règles appliquées dans ce projet** :
1. aucune tentative de ré-identification ; les variables démographiques ne sont pas utilisées comme descripteurs ;
2. toute figure issue de SCIN porte la mention : *« Image from the SCIN dataset (Google Research), licensed under the SCIN Data Use License; overlay added by the authors. »* (adaptée selon la modification réellement faite) ;
3. aucune image de visage ou de zone intime dans les figures.

## 2. Règle de sélection (reproductible)

Script : `scripts/download_scin.py`. Données lues : `scin_cases.csv`, `scin_labels.csv`.

1. **Étiquette principale** d'un cas = condition de poids maximal dans `weighted_skin_condition_label` (pondération SCIN : rang inverse par dermatologue, somme, normalisation).
2. Exclusion des cas **sans étiquette** (1 972 sur 5 033, cas jugés non évaluables par les dermatologues) et des **ex æquo** au premier rang (étiquette ambiguë).
3. Classes d'étude et noms SCIN correspondants :

| Classe | Étiquettes SCIN retenues |
|---|---|
| `psoriasis` | Psoriasis, Inverse psoriasis |
| `eczema` | Eczema |
| `lichen_planus` | Lichen planus/lichenoid eruption |
| `pityriasis_rosea` | Pityriasis rosea |
| `rosacea` | Rosacea |

4. Manifeste : `scin/selection.csv` (une ligne par image : cas, fichier, type de prise de vue, classe, poids de l'étiquette, eFST, eMST).

## 3. Effectifs mesurés

| Classe | Cas | Images |
|---|---|---|
| Psoriasis | 66 | 137 |
| Eczéma | 368 | 828 |
| Lichen plan | 16 | 37 |
| Pityriasis rosé | 35 | 75 |
| Rosacée | 23 | 44 |
| **Total** | **508** | **1 121** |

Effet de l'exclusion des ex æquo : 83 cas ont le psoriasis à égalité au premier rang, dont **52 à égalité avec l'eczéma**. Cette ambiguïté entre dermatologues sur des photographies de smartphone est en soi une donnée de contexte pour l'article (plafond de performance attendu).

Sensibilité prévue : la même analyse avec un poids minimal de 0,5 pour l'étiquette principale (étiquettes plus sûres, effectifs plus faibles).

## 4. Téléchargement, audit et contrôle qualité (27/11/2026)

- **Téléchargement** : 1 120 fichiers uniques (1,3 Go), tous des PNG valides (signature vérifiée), aucun échec. Le manifeste compte 1 121 lignes : un même fichier est rattaché à **deux cas de rosacée** ; ces deux cas forment un seul groupe de validation croisée, et le fichier n'est traité qu'une fois (d'où 507 cas effectifs).
- **Audit** (`scripts/audit_dataset.py`, sorties dans `outputs/scin_audit/`) : tous les fichiers sont décodables ; dimensions de 180 à 1 080 px (médiane 810 × 1 080) ; **aucun doublon exact** (MD5). L'empreinte perceptuelle (dHash, distance de Hamming ≤ 5) signale 45 paires, mais une vérification au pixel (miniatures 64 × 64) montre que **seules 4 paires sont de vrais quasi-doublons**, toutes **à l'intérieur d'un même cas** (photo envoyée plusieurs fois) : la validation groupée par cas les couvre déjà. Les 41 autres paires sont des faux positifs de dHash sur des gros plans de peau peu texturés.
- **Extraction** (`scripts/extract_features.py`, 14 min sur 24 processus) : 1 120 images, **0 erreur**, 265 descripteurs. Statuts du contrôle qualité : 295 VALIDE, 822 À VÉRIFIER, 3 INVALIDE. Motifs les plus fréquents : image floue (565), désaccord M1/M2 (402), initialisation de repli de GrabCut (194), plusieurs régions de peau (174), membre plein cadre (154). Une zone candidate est détectée dans 1 027 images (92 %).
- **Limite constatée** : le seuil de netteté (variance du laplacien < 20, heuristique non calibrée) signale la moitié des photographies de smartphone ; il devra être recalibré ou présenté comme indicatif.

## 5. Conséquences pour le protocole

- **Unité statistique = le cas** (jusqu'à 3 images par cas : gros plan, angle, distance). Validation croisée **groupée par cas** (et par groupe de doublons) : deux images d'un même cas ne sont jamais réparties entre apprentissage et test.
- Classes déséquilibrées (1 à 23) : exactitude équilibrée, F1 macro, rappel par classe ; pas d'exactitude brute seule.
- Petites classes (16 à 35 cas) : **intervalles de confiance par bootstrap au niveau des cas**, systématiquement rapportés.
- Tâche principale : psoriasis contre les quatre autres classes ; tâche secondaire : cinq classes.
- Stratification descriptive par eFST et eMST (diversité de teintes).
