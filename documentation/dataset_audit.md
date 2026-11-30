# Audit du jeu de données Kaggle

> **Date** : 27/11/2026. **Reproductible** : `.venv\Scripts\python -I scripts\audit_dataset.py`. Sorties dans `outputs\dataset_audit\` : `inventory.csv`, `summary.json`, `subset_plaque.csv`, `subset_plaque_contact_sheet.jpg`.
> Tous les chiffres ci-dessous proviennent de l'exécution du script, sauf mention « estimation visuelle ».
> Le script lit les images **en lecture seule** : il ne modifie, ne déplace et ne copie aucun fichier.

---

## 1. Description

| Élément | Constat |
|---|---|
| Emplacement | `projet_conference\dataset\` (hors du dossier de l'application, non versionné) |
| Nature | Jeu de **classification binaire** `NORMAL` / `PSORIASIS`, partitionné en `train` / `val` |
| Volume | **4 916 fichiers**, 320 Mo ; tous décodables par Pillow |
| Masques de segmentation | **Aucun** |
| Formats | JPEG 4 838 · PNG 70 · WEBP 7 · AVIF 1 |
| Modes | RGB 4 849 · RGBA 66 · P 1 (tous les non-RGB sont dans `NORMAL`) |
| Dimensions | médiane 640 × 640 px ; de 26 × 23 à 2 688 × 2 402 px |
| Images < 128 px de côté | 273 (toutes dans `NORMAL`) → refusées par l'application (EF-04) |

| Partition / classe | Fichiers |
|---|---|
| train / NORMAL | 2 144 |
| train / PSORIASIS | 2 427 |
| val / NORMAL | 130 |
| val / PSORIASIS | 215 |

## 2. Provenance probable

- **Classe `PSORIASIS`** : les noms de fichiers (`Psoriasis-Chronic-Plaque-170.jpg`, `lichen-planus-98.jpg`…) et le **filigrane « ©Dermnet.com »**, visible au centre de la quasi-totalité des images examinées, indiquent une origine **DermNet** (atlas dermatologique en ligne). S'y ajoutent quelques images web isolées (banque d'images, capture de messagerie, sites de santé).
- **Exports Roboflow** : 2 091 fichiers portent un suffixe `_jpg.rf.<empreinte>`, signe de versions **augmentées** (rotations, recadrages…) d'images existantes.
- **Classe `NORMAL`** : provenance non identifiable par les noms. Elle contient notamment des gros plans de peau et des **visages** (données identifiantes).

## 3. Composition réelle de la classe « PSORIASIS »

L'étiquette `PSORIASIS` **ne désigne pas uniquement du psoriasis** : elle regroupe la catégorie DermNet « psoriasis, lichen plan et affections apparentées ».

| Sous-catégorie (déduite du nom de fichier) | Fichiers |
|---|---|
| Autres dermatoses (lichen plan, pityriasis rosé, lichen scléreux, dermatite séborrhéique, pityriasis rubra pilaire…) | **1 011** |
| Psoriasis en gouttes | 270 |
| **Psoriasis en plaques chroniques** | **260** (→ **130 images uniques**) |
| Psoriasis du cuir chevelu | 185 |
| Psoriasis palmo-plantaire | 179 |
| Psoriasis pustuleux | 167 |
| Psoriasis érythrodermique | 109 |
| Psoriasis inversé | 105 |
| Psoriasis des mains et des doigts | 61 |
| Psoriasis, forme non précisée (traitement, nourrisson, VIH…) | 59 |
| Psoriasis unguéal | 41 |
| **Exclu – zones intimes** | 170 |
| **Exclu – histologie** (coupes microscopiques, pas des photographies cutanées) | 25 |

## 4. Doublons et fuites entre partitions

| Indicateur | Valeur |
|---|---|
| Noms de base uniques (classe + nom sans suffixe Roboflow) | 3 256 |
| Groupes de doublons **exacts** (MD5) | 118 groupes, 239 fichiers |
| Groupes de doublons **perceptuels** (dHash identique) | 588 groupes, 1 232 fichiers |
| Noms de base présents à la fois dans `train` et `val` | 203 |
| Doublons perceptuels entre `train` et `val` | 120 |
| Doublons perceptuels entre classes (même image dans NORMAL et PSORIASIS) | 1 |

Le projet n'entraîne aucun modèle, si bien que la fuite entre `train` et `val` n'a pas d'effet direct. En revanche, les **doublons fausseraient toute évaluation** (une même image comptée plusieurs fois) : l'évaluation porte donc sur des images **dédoublonnées**.

## 5. Sous-ensemble d'étude « plaques chroniques »

`subset_plaque.csv` : **130 images uniques**. Règles : une image par nom de base, original préféré à une version Roboflow, doublons perceptuels exclus, côté ≥ 128 px. Côté minimal 462 px, largeur médiane 720 px ; 126 images en `train`, 4 en `val`.

**Estimation visuelle** sur la planche contact (approximative, à confirmer par une revue image par image) :

| Type de cadrage | Exemples (n° de planche) | Conséquence pour le pipeline |
|---|---|---|
| **Membre entier ou segment, sur fond sombre uniforme** | 2, 13, 15–27, 39–42, 71, 74, 84, 112–122 | Cas nominal : la méthode M2 (modèle de fond) devrait bien fonctionner |
| **Gros plan plein cadre** (peau ou plaque sur toute l'image) | 3, 7, 11, 49–67 | Pas de fond, d'où le motif « le membre occupe tout le cadre » ; la référence de peau saine est souvent biaisée (lésion > 50 %) |
| **Tronc, dos, fesses** (pas un membre) | 6, 10, 43–46, 75–81, 88, 91–101, 109–111 | Hors de la définition « membre » ; utilisables pour tester la robustesse, pas pour l'étude principale |
| **Images sensibles** (nudité, région du visage) | 43 (corps entier dénudé), 89–90 (oreille / visage partiel), fesses | **À exclure** de toute figure ; usage interne uniquement |

Autres constats :
- **Filigrane central « ©Dermnet.com »** sur la quasi-totalité des images : un texte blanc semi-transparent, souvent superposé à la lésion. C'est un **faux positif attendu** pour la composante « squames » (pixels clairs, peu saturés, texturés).
- **Faible diversité de teintes de peau** (majoritairement claires), ce qui limite l'analyse stratifiée par teinte prévue dans le protocole. C'est une **limite à déclarer** dans l'article.
- Quelques versions Roboflow **tournées**, avec des coins blancs de remplissage (n° 103, 104).

## 6. Licence et droits : point bloquant pour la diffusion

- Le filigrane indique que les images sont **protégées par le droit d'auteur de DermNet**. La redistribution d'un atlas sur Kaggle **ne transfère pas** ces droits.
- **À vérifier par vous** : (1) la licence affichée sur la page Kaggle du jeu (titre et URL du jeu à consigner) ; (2) les conditions d'utilisation des images DermNet.
- **Règle appliquée jusqu'à vérification** :
  - usage **interne** d'expérimentation et de développement uniquement ;
  - **aucune image du jeu** reproduite dans l'article, la présentation, le README ou la vidéo de démonstration ;
  - les figures publiées utiliseront les **images synthétiques** du projet, ou des images dont l'usage est explicitement autorisé.
- Les images de zones intimes, de nudité et de visages sont exclues **en toutes circonstances**.

## 7. Conséquences pour le projet

| # | Constat | Décision |
|---|---|---|
| 1 | Aucun masque de segmentation | L'évaluation quantitative exige une **annotation manuelle** d'un sous-ensemble. L'outil de correction manuelle de l'application servira à produire les masques de référence (2 annotateurs si possible) |
| 2 | Étiquette PSORIASIS hétérogène | Étude limitée au sous-ensemble **plaques chroniques** (130 images uniques), conformément au périmètre validé |
| 3 | Cadrages variés | Revue image par image en Phase C. Constitution d'un **sous-ensemble « membre »** (développement qualitatif) et d'un **sous-ensemble d'évaluation** (proposition : 30 à 40 images annotées, cadrages variés, sans images sensibles) |
| 4 | Filigrane central | Ajout d'une fonctionnalité de **zones d'exclusion** (voir §8). Le filigrane sera aussi signalé comme limite |
| 5 | Classe NORMAL | Utilisable, après exclusion des visages, pour mesurer les **faux positifs** sur peau sans lésion déclarée : sur ces images, on attend P ≈ 0 |
| 6 | Doublons | Évaluation sur des images dédoublonnées uniquement |
| 7 | Formats | **WEBP** ajouté aux formats acceptés (bien pris en charge par Pillow) ; AVIF non retenu (un seul fichier, prise en charge moins répandue) |

## 8. Proposition : zones d'exclusion (EF-63)

Certains pixels ne peuvent pas être évalués : filigrane, reflet saturé, pansement, bijou. Plutôt que de les compter comme sains ou comme lésés, on les **retire du numérateur et du dénominateur** :

```
P = |L ∩ M \ E| / |M \ E| × 100        où E = masque d'exclusion (tracé par l'utilisateur)
```

La proportion exclue |M ∩ E| / |M| est affichée et exportée. Au-delà de 20 %, le statut passe à « À VÉRIFIER ». Le calcul reste identique au calcul validé lorsque E est vide.
