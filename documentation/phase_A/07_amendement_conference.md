# 07 — Amendement : segmentation + classification, objectif conférence (janvier 2027)

> **Date** : 27/11/2026. **Statut** : proposition soumise à validation. **Mise à jour du 27/11 (après-midi)** : conférence identifiée (AISA'27), licence DermNet lue, constat bloquant sur les données, modules de base réalisés → **§10**.
> **Nouvel objectif exprimé** : construire un pipeline complet de **segmentation et de classification du psoriasis par méthodes traditionnelles**. Finalité : une **communication à une conférence en janvier 2027**.
> Cet amendement complète les documents 01 à 06 sans les remplacer : la segmentation et le calcul de surface restent valables ; la classification s'y ajoute.

---

## 1. Données disponibles : constats mesurés

### 1.1 Jeu DermNet fourni (`dermnet_images/dermnet_psoriasis_images`)

Audit : `.venv\Scripts\python -I scripts\audit_dataset.py --dataset ..\dermnet_images\dermnet_psoriasis_images --flat-class PSORIASIS --out outputs\dermnet_audit --compare-with outputs\dataset_audit\inventory.csv`

| Élément | Constat |
|---|---|
| Volume | **790 images**, toutes décodables (789 JPEG, 1 PNG), RGB |
| Dimensions | **640 px** de large, 432 à 480 px de haut : format homogène (source unique) |
| Doublons internes | 3 groupes exacts (6 fichiers) ; 27 groupes perceptuels (57 fichiers) |
| Recouvrement avec le jeu Kaggle | 46 quasi-doublons seulement → la bibliothèque DermNet actuelle diffère largement de celle du jeu Kaggle |
| Étiquettes | **Aucune** : noms séquentiels (`psoriasis_001.jpg`…). La légende et l'URL d'origine de chaque image n'ont pas été conservées |
| Marquage | Petit logo DermNet dans le coin inférieur gauche ; mention « Te Whatu Ora – Health New Zealand » sur une partie des images. Pas de grand filigrane central |
| Contenu (estimation visuelle sur les planches) | Toutes les localisations : tronc, membres, cuir chevelu, visage, oreilles, ongles, mains et pieds, plis. Formes en plaques, en gouttes, pustuleuses, érythrodermiques, unguéales, inversées |
| À exclure | **Images intimes** (nombreuses, p. ex. n° ≈ 106–200, 347–356), **visages identifiables** (p. ex. n° 56, 87–100, 787, 789), **non-photographies** (histologie n° 443, 444, 629–631 ; schéma n° 615) |
| Atouts | Fonds souvent uniformes (noir, champ bleu) ; **teintes de peau plus variées** que dans le jeu Kaggle ; certaines images comportent une règle graduée |

### 1.2 Biais de source dans le jeu Kaggle : résultat mesuré

Script : `scripts/analyze_metadata_shortcut.py`. Validation croisée à 5 plis **groupée par doublons** ; forêt aléatoire n'utilisant **aucun pixel**, uniquement les dimensions, le rapport d'aspect, le format, le mode et le nombre d'octets par pixel.

| Étiquetage (exclusions éthiques appliquées) | Fichiers (groupes) | Dimensions seules : exactitude équilibrée / AUC | Toutes métadonnées : exactitude équilibrée / AUC |
|---|---|---|---|
| Kaggle tel quel : NORMAL vs PSORIASIS | 4 721 (2 993) | 0,815 ± 0,004 / 0,898 ± 0,007 | **0,842 ± 0,015 / 0,932 ± 0,006** |
| NORMAL vs psoriasis seul | 3 710 (2 217) | 0,764 ± 0,002 / 0,870 ± 0,002 | **0,838 ± 0,005 / 0,930 ± 0,004** |

**Interprétation** : les classes du jeu Kaggle sont séparables **sans regarder la peau**, car elles proviennent de sources différentes (DermNet d'un côté, images web variées de l'autre). Tout classifieur « psoriasis vs normal » entraîné sur ce jeu risque de mesurer en partie la **source** plutôt que la maladie. Ce résultat est **en soi un apport** pour la communication : il quantifie un biais de raccourci dans un jeu public couramment utilisé.

### 1.3 Licence et éthique (à régler avant soumission)

> **Mise à jour** : la licence a été lue le 27/11 ; elle interdit l'entraînement et le test de modèles d'IA sur ces images. Voir **§10.2**.

- Les images sont protégées : DermNet, et Te Whatu Ora pour une partie d'entre elles. **Avant toute figure publiée**, il faut vérifier les conditions d'utilisation de DermNet (licence des images, attribution, téléchargement automatisé). En particulier, si la licence interdit les œuvres dérivées, une **superposition de masque sur une image DermNet** pourrait être considérée comme une œuvre dérivée.
- L'attribution exige en général la source de chaque image, que le script de téléchargement n'a pas conservée.
- Le script de téléchargement force l'affichage des images marquées « sensibles » par DermNet : ces images (intimes) seront **exclues** de toute analyse et de toute figure.
- **Règle par défaut** : les figures de l'article et des diapositives utilisent les images **synthétiques** du projet, ou des images DermNet dont l'usage est confirmé ; la publication de résultats chiffrés agrégés ne pose pas ce problème.

---

## 2. Conception proposée de l'étude

Quatre tâches articulées autour d'une même chaîne de traitement, toutes à base de méthodes **traditionnelles** (descripteurs construits à la main et classifieurs classiques, CPU, explicables).

```
Image ─► Prétraitement ─► ROI peau / membre ─► T1 Segmentation non supervisée (A–D)
                                     │                   │
                                     │                   ▼
                                     ├──► T2 Classification de superpixels (lésion / peau saine)
                                     │          = segmentation supervisée traditionnelle
                                     │                   │
                                     │                   ▼
                                     │        Masque lésion ─► T4 Pourcentage de surface
                                     ▼
                     T3 Classification de l'image (descripteurs globaux
                        + descripteurs calculés dans les zones segmentées)
```

| Tâche | Méthode | Données | Vérité terrain | Évaluation |
|---|---|---|---|---|
| **T1** Segmentation non supervisée | Méthodes A–D (HSV, Lab, score combiné, K-means), déjà spécifiées (doc 06) | DermNet triées | Masques manuels (≈ 60 images) | Dice, IoU, précision, rappel, erreur de surface |
| **T2** Segmentation supervisée par superpixels | SLIC → descripteurs couleur (Lab relatifs à la peau du sujet), texture (LBP, GLCM, écart-type local) → SVM, forêt aléatoire, k-NN | Mêmes images | Mêmes masques (superpixel étiqueté par vote majoritaire) | Validation croisée **par image** (aucun superpixel d'une même image dans l'entraînement et le test) ; mêmes métriques que T1 → comparaison T1 / T2 |
| **T3** Classification d'images | Descripteurs globaux (couleur, texture) et descripteurs issus de la segmentation (part de surface, nombre et forme des composantes, statistiques dans la lésion) → SVM, forêt aléatoire, régression logistique, k-NN | Voir §3 (classe négative) | Étiquettes d'image | Validation croisée stratifiée **groupée par doublons** ; exactitude équilibrée, sensibilité, spécificité, F1, AUC ROC, matrice de confusion, IC à 95 % par bootstrap ; **contrôles de raccourci** (§4) |
| **T4** Pourcentage de surface | P = \|L ∩ M \ E\| / \|M \ E\| (doc 06 + EF-63) | — | Masques manuels | Erreur absolue en points de %, Bland–Altman |

**Généralisation du « membre »** : les images DermNet couvrent toutes les localisations. La région de référence devient la **région cutanée visible** (ROI), et le membre en est un cas particulier. Le calcul ne change pas.

---

## 3. Classe négative pour la classification d'images (T3) : décision requise

Le dossier DermNet ne contient **que du psoriasis**. Pour classer, il faut une classe négative.

| Option | Description | Biais de source | Intérêt scientifique | Recommandation |
|---|---|---|---|---|
| **N1** | Images d'**autres dermatoses** (lichen plan, eczéma, pityriasis rosé, dermatite séborrhéique, mycose…) issues de la **même bibliothèque DermNet**, au même format | **Contrôlé** (même source, même format, même logo) | Élevé : distinguer le psoriasis d'affections d'aspect proche (diagnostic différentiel visuel) | ✅ **Recommandée**, sous réserve que les conditions d'utilisation de DermNet le permettent ; **conserver cette fois l'URL et la légende** de chaque image |
| **N2** | Autres dermatoses du **jeu Kaggle** (ancienne bibliothèque DermNet : 720 px, grand filigrane central) | **Présent** (ancien vs nouveau format, filigrane) | Moyen | Possible avec harmonisation (redimensionnement, masquage des zones de marquage) **et** test de raccourci obligatoire ; le résultat restera contestable |
| **N3** | Classe **NORMAL** du jeu Kaggle | **Fort** (mesuré : AUC 0,93 sans pixels) | Faible pour la classification ; **élevé pour démontrer le biais** | ❌ Pas comme résultat principal ; ✅ comme **expérience de contrôle** dans l'article |

---

## 4. Protocole de contrôle des biais (classification)

1. **Dédoublonnage** intra- et inter-jeux (MD5 + dHash), puis **validation croisée groupée** : les doublons restent dans le même pli.
2. **Jeu de test réservé** (20 % des groupes), utilisé **une seule fois** ; choix des hyperparamètres par validation croisée interne.
3. **Harmonisation** : même résolution de travail, même ré-encodage, masquage du logo et du texte (zones d'exclusion) dans **toutes** les classes.
4. **Ligne de base « métadonnées seules »** (§1.2) et ligne de base « **fond seul** » (descripteurs calculés hors ROI) : si elles approchent les performances du modèle, le résultat est invalidé.
5. **Test de permutation** des étiquettes (niveau du hasard).
6. **Ablation** : couleur seule, texture seule, couleur + texture, + descripteurs de segmentation.
7. **Analyse par sous-groupe** : localisation, teinte de peau (ITA, descriptif), forme clinique si l'étiquette est disponible.

---

## 5. Méthodes traditionnelles ajoutées (état de l'art, complément au doc 02)

| Famille | Descripteurs / méthodes | Statut |
|---|---|---|
| Superpixels | **SLIC** (`skimage.segmentation.slic`) | 🟢 T2 |
| Couleur | Moyenne, écart-type et moments en Lab et HSV ; histogrammes ; **écarts relatifs à la peau de référence** (z-scores) | 🟢 T2, T3 |
| Texture | **LBP** uniformes (histogrammes) ; **GLCM / Haralick** (contraste, homogénéité, énergie, corrélation) ; écart-type et entropie locaux ; filtres de **Gabor** (option) | 🟢 T2, T3 (GLCM et LBP passent de « étudiés » à « implémentés ») |
| Forme (T3) | Part de surface, nombre de composantes, aire moyenne, compacité, excentricité | 🟢 T3 |
| Classifieurs | **SVM** (noyau RBF), **forêt aléatoire**, **k-NN**, **régression logistique** ; standardisation ; pondération des classes | 🟢 (scikit-learn 1.9.1, BSD) |
| Apprentissage profond | — | ⚪ hors périmètre, cité en perspective |

---

## 6. Annotation : le chemin critique

| Tâche | Volume | Durée estimée | Outil |
|---|---|---|---|
| **Tri** des 790 images : garder ou exclure (intime, visage, non-photo, inexploitable), localisation (membre supérieur ou inférieur, tronc, tête, mains et pieds, ongles, plis) | 790 | ≈ 40–60 min | Page de tri dédiée (Streamlit, clavier) → CSV |
| **Masques** : ROI peau, lésion, exclusion (logo, règle, texte) | **≈ 60 images** (stratifiées par localisation et teinte) | ≈ 3–5 min par image, soit 3 à 5 h | Page d'annotation (canevas + baguette magique) → PNG |
| **Second annotateur** (accord inter-annotateurs) | ≈ 20 images | ≈ 1–1,5 h | Même outil |

**Ce sont des étiquettes descriptives** (localisation, contour des zones visibles), pas des diagnostics. Dans le jeu DermNet, l'étiquette « psoriasis » provient de la source.

---

## 7. Architecture : ajouts

```
src/
├── superpixels.py            # SLIC + agrégation des masques par superpixel
├── descriptors.py            # Descripteurs couleur / texture / forme (image, région, superpixel)
├── classification.py         # Entraînement, validation croisée groupée, prédiction, carte du modèle
└── datasets.py               # Chargement des inventaires, tri, groupes de doublons, partitions
scripts/
├── analyze_metadata_shortcut.py   # (fait) contrôle du biais de source
├── train_superpixel_classifier.py
├── train_image_classifier.py
└── run_experiments.py              # Toutes les tables et figures de l'article, reproductibles
ui/pages/
├── p0_tri.py                 # Tri des images (outil interne de constitution du jeu)
├── p0_annotation.py          # Annotation des masques de référence
└── p5b_classification.py     # Résultat de classification (probabilité + avertissement)
models/                       # Modèles entraînés (.joblib) + fiche du modèle (JSON)
```

Dépendance ajoutée : **scikit-learn 1.9.1** (BSD-3) et joblib (BSD-3). Seuls des modèles **produits par le projet** sont chargés (joblib s'appuie sur pickle).

**Avertissement de classification** affiché partout : « Classification expérimentale selon les étiquettes d'un jeu public. Ce n'est pas un diagnostic. »

---

## 8. Calendrier jusqu'à la conférence

| Semaine | Dates | Livrables |
|---|---|---|
| S1 | 27/11 – 04/12 | Modules cœur (`src/` : chargement, prétraitement, ROI, segmentation A–D, surface, métriques) + **outils de tri et d'annotation** → **début de l'annotation** |
| S2 | 05/12 – 11/12 | T1 évaluée ; T2 superpixels (descripteurs + classifieurs) ; tri terminé |
| S3 | 12/12 – 18/12 | T3 classification d'images + contrôles de biais ; intégration dans l'application |
| S4 | 19/12 – 25/12 | Exécution complète des expériences, tables et figures ; **premier jet de l'article** |
| S5 | 26/12 – 05/01 | Article finalisé ; présentation ; script de démonstration |
| Janvier | — | Répétition, ajustements, conférence |

Ce calendrier est à **recaler sur la date limite de soumission**, qui peut précéder la conférence de plusieurs semaines.

**Priorité proposée** : d'abord le pipeline et les expériences, qui fondent la communication, puis l'application Streamlit complète, qui sert de démonstration. Les exports (PDF, CSV…) restent prévus mais passent après les expériences.

---

## 9. Décisions attendues

1. **Conférence** : nom, **date limite de soumission**, format (nombre de pages, gabarit IEEE, Springer ou autre, langue), type de communication (orale, poster, article long ou court).
2. **Classe négative** pour T3 : N1 (recommandée), N2 ou N3 (contrôle uniquement).
3. **Annotation** : disponibilité pour le tri (≈ 1 h), les masques (≈ 60 images, 3 à 5 h) et, si possible, un second annotateur.
4. **Priorité** : pipeline et expériences d'abord, application ensuite. Validez-vous cet ordre ?

*Réponses reçues le 27/11 : voir §10, qui remplace ce paragraphe.*

---

## 10. Réponses du 27/11/2026 et constat bloquant sur la licence

### 10.1 Réponses reçues

| Point | Réponse | Conséquence |
|---|---|---|
| Conférence | **AISA'27**, 4ᵉ *International Conference on Artificial Intelligence and Smart Applications*, Saïdia (Maroc), **27–29 mai 2027** ; organisateurs : Université Mohammed Premier, EST Oujda, laboratoire MATSI, association AISA | Actes : Springer **LNNS** (indexation annoncée : Scopus, INSPEC, zbMATH, SCImago). Article **en anglais**, **8 pages maximum, références comprises** (page supplémentaire facturée), gabarit LNNS ; soumission sur Microsoft CMT. **Date limite : 31/01/2027** (résumé et article complet) ; notification 15/03 ; version finale 15/04. Thèmes adaptés : *Smart Healthcare & Well-Being — Intelligent Medical Imaging*, ou *AI & ML — Computer Vision & Pattern Recognition* |
| Classe négative | Ajout de 4 classes DermNet | Équivaut à l'option N1 (même source). Dossiers : psoriasis 790, eczéma 621, lichen plan 306, pityriasis 288, rosacée 157, soit **2 162 fichiers**. Points d'attention : le dossier `dermnet_Eczema _images` contient une espace finale ; chaque nouveau dossier contient un fichier `*_001.webp` à vérifier (probablement une image du site, pas une photographie) ; classes déséquilibrées (1 à 5) |
| Annotation | « selon les noms des dossiers » | Étiquette d'image = nom du dossier, **sans masque manuel** (conséquences au §10.4) |
| Modules de base | Validés | Réalisés le 27/11 (§10.5) |

Le gabarit fourni (`AISA27_Springer_Template.pdf`) est le gabarit Springer de type LNCS, utilisé pour les actes LNNS.

### 10.2 Constat bloquant : licence des images DermNet

Pages lues le 27/11/2026 : `dermnetnz.org/image-licence`, `dermnetnz.org/terms`, `dermnetnz.org/dermatology-image-dataset`.

| Clause | Contenu (résumé fidèle) |
|---|---|
| Licence des images filigranées | Creative Commons **BY-NC-ND 4.0** (la page « Terms », datée du 29/09/2023, cite encore la version 3.0) |
| **Usage pour l'IA** | Une clause intitulée *Prohibited Use of Images for AI Training* interdit d'utiliser, de télécharger ou de distribuer les images du site pour **entraîner ou tester** des modèles d'intelligence artificielle, y compris en jeux d'entraînement, de **validation et de test**. DermNet renvoie vers son **jeu de données payant** pour cet usage |
| Collecte automatisée | Les conditions d'utilisation interdisent l'emploi d'un robot pour collecter automatiquement les images du site |
| Œuvres dérivées | Une image modifiée (p. ex. avec un masque superposé) ne peut pas être distribuée ; le filigrane doit être conservé |
| Usage commercial | Interdit ; une publication imprimée à plus de 500 exemplaires est considérée comme commerciale |
| Attribution | « Image sourced from DermNet » avec un lien vers la page d'origine de l'image |

**Conséquences** :

1. Un SVM, une forêt aléatoire ou un k-NN sont des modèles d'apprentissage automatique. Entraîner **ou évaluer** la classification (T3) ou la segmentation supervisée (T2) sur ces images n'est **pas autorisé par la licence telle qu'elle est rédigée**, et la même réserve s'applique, par prudence, à toute évaluation chiffrée du pipeline sur ces images. Un article Springer qui décrirait cet usage s'exposerait à un refus ou à un retrait.
2. Les dossiers ont été constitués par téléchargement automatisé, ce que les conditions d'utilisation interdisent également.
3. Le **jeu Kaggle** audité en Phase B est lui-même composé d'images DermNet (ancienne version du site, filigrane central) : il est soumis aux mêmes droits. L'analyse du biais de source (§1.2) n'utilise que des métadonnées de fichiers, mais elle reste un classifieur évalué sur ces images ; sa publication appelle la même prudence.
4. **Le code n'est pas concerné** : il est indépendant de la source des images.

Aucune expérience n'a été lancée sur les images DermNet en attendant la décision.

### 10.3 Options pour les données (décision requise)

| Option | Données | Licence (texte lu le 27/11) | Avantages | Limites |
|---|---|---|---|---|
| **O1 (recommandée)** | **SCIN** (Google Research, 2024) : plus de 10 000 images de smartphone (plus de 5 000 contributions), étiquettes de dermatologues, teintes Fitzpatrick et Monk estimées | *SCIN Data Use License* : reproduction, partage et **œuvres adaptées autorisés** ; attribution, mention de la licence et des modifications exigées ; **ré-identification interdite**. Le texte ne contient ni restriction non commerciale ni interdiction d'apprentissage automatique | Usage légal pour l'entraînement, l'évaluation et les figures ; conditions de prise de vue réelles et variées ; diversité de teintes | Effectifs par maladie **inconnus** à ce stade (à compter dans `scin_labels.csv`) ; étiquettes parfois multiples, avec un degré de confiance ; images hétérogènes ; téléchargement depuis un compartiment Google Cloud public (plusieurs Go), à faire par vous |
| O2 | Autorisation écrite de DermNet (prévue par ses conditions) ou achat de son jeu payant | Selon l'accord obtenu | Conserve les images déjà réunies | Délai de réponse inconnu face à la date limite du 31/01 ; le jeu payant impose une commande minimale de 1 000 images |
| O3 | Fitzpatrick17k (images issues de DermaAmin et d'Atlas Dermatológico, téléchargées par leurs URL) | CC BY-NC-SA 3.0 d'après le dépôt ; conditions des atlas sources non vérifiées | 114 maladies (psoriasis, eczéma, lichen plan et pityriasis rosé vus dans le fichier d'étiquettes), teintes annotées | Licence non commerciale avec partage à l'identique : compatibilité avec des actes Springer à vérifier ; liens partiellement rompus |
| O4 | Aucune image clinique : banc synthétique et étude méthodologique | — | Aucun problème de droits | Contribution nettement plus faible sans données cliniques réelles |

Le jeu « Fitzpatrick Thresholding » (arXiv 2510.06655, masques de psoriasis) inclut des images DermNet NZ et n'annonce aucune licence de publication : il n'est pas retenu.

### 10.4 Conséquences de l'annotation par noms de dossiers

- **T3 (classification d'images)** : directement réalisable ; étiquette = classe du dossier (ou étiquette du jeu retenu).
- **T1 et T4 (segmentation non supervisée, pourcentage de surface)** : sans masque de référence, **aucun Dice ne peut être rapporté sur des images réelles**. L'évaluation quantitative se limite au banc synthétique (vérité terrain exacte), complétée par une analyse qualitative et par des indicateurs de stabilité : accord entre méthodes, intervalle de sensibilité au contour. Si 20 à 30 masques deviennent possibles plus tard, l'outil d'annotation prévu le permettra.
- **T2 (superpixels supervisés)** : impossible sans étiquettes au pixel. Elle est **remplacée** par des descripteurs de région (couleur, texture, forme, calculés sur la zone candidate issue de T1), qui alimentent la classification T3. Ce lien entre segmentation et classification devient l'apport méthodologique.

### 10.5 Réalisé le 27/11 : modules de base (Phase C, partie 1)

Modules : `exceptions`, `models`, `color_spaces`, `features`, `validation`, `image_loader`, `image_preprocessing`, `quality_control`, `body_segmentation` (M1, M2, M3), `mask_refinement`, `lesion_segmentation` (A, B, C, D), `area_calculation` (dont EF-63), `metrics`, `synthetic`, `utilities`, `pipeline`. **194 tests** réussis, couverture de `src/` à 92 %, ruff sans erreur.

Premiers résultats du **banc synthétique**. Ils vérifient l'implémentation et ne valident pas la performance sur des images cliniques.

| Cas synthétique (640 × 480) | Membre M1 / M2 / M3 (IoU) | Zone A / B / C / D (Dice) | P vrai → P mesuré (méthode C) |
|---|---|---|---|
| Peau claire | 1,000 / 1,000 / 0,995 | 0,733 / 0,981 / 0,965 / 0,954 | 4,33 % → 4,63 % |
| Peau intermédiaire | 1,000 / 1,000 / 0,995 | 0,997 / 0,986 / 0,973 / 0,966 | 4,76 % → 5,02 % |
| Peau foncée | 1,000 / 1,000 / 0,995 | 0,988 / 0,990 / 0,974 / 0,981 | 5,24 % → 5,50 % |
| Sans plaque | 1,000 / 1,000 / 0,995 | A : 2,46 % de faux positifs ; B, C, D : 0 % | 0 % → 0 % |
| Perturbé (ombre, reflet, gradient d'éclairage, fond texturé, JPEG 80) | 0,998 / 0,999 / 0,995 | 0,868 / 0,754 / 0,918 / 0,977 | 8,59 % → 10,14 % |

Constats : le garde-fou τ_min fonctionne (aucune détection sans plaque pour B, C, D) ; la méthode A (seuils fixes) produit les faux positifs attendus sur peau claire ; la méthode C surestime légèrement P (lissage et fermeture élargissent le contour) ; l'indicateur de netteté signale à tort l'image synthétique foncée (contraste faible), un seuil à revoir sur des images réelles. Un défaut a été corrigé : lorsque la peau remplit tout le cadre, GrabCut rendait un masque vide ; le membre est désormais considéré plein cadre (règle du document 06 §3.5). Durée totale : environ 0,3 s par image sur ce poste.

### 10.6 Calendrier recalé sur la date limite (31/01/2027)

| Période | Dates | Livrables |
|---|---|---|
| S1 | 27/11 – 06/12 | Modules de base (**fait**) ; décision sur les données ; téléchargement et audit du jeu retenu |
| S2 | 07/12 – 20/12 | Descripteurs (couleur, LBP, GLCM, Gabor, forme) ; classification T3 avec contrôles de biais ; T1 appliquée aux images réelles (qualitatif) |
| S3 | 21/12 – 03/01 | Expériences complètes, tables et figures (synthétiques ou sous licence compatible) |
| S4 | 04/01 – 17/01 | Article en anglais, gabarit LNNS, 8 pages ; relecture |
| S5 | 18/01 – 31/01 | Marge de sécurité ; **soumission sur CMT avant le 31/01** |
| Après acceptation | 15/03 → 29/05 | Version finale (15/04), présentation orale, application de démonstration, conférence |

### 10.7 Décisions attendues

1. **Données** : O1 (SCIN, recommandée), O2 (autorisation DermNet), O3 (Fitzpatrick17k) ou O4 (synthétique seul).
2. **Article** : l'article de conférence devient l'article en anglais au gabarit LNNS (8 pages). Le rapport LaTeX en français prévu par le cahier des charges initial reste-t-il demandé ?
3. **Masques** : confirmez-vous l'absence totale de masques manuels (segmentation évaluée sur le banc synthétique seulement) ?

### 10.8 Décisions du 27/11/2026 (soir)

| Point | Décision | Conséquence |
|---|---|---|
| Données | **O1 — SCIN** | Les images DermNet et Kaggle ne servent plus à aucune expérience. Sous-ensemble SCIN décrit dans [scin_dataset.md](../scin_dataset.md) |
| Article | **Anglais** | Article AISA'27 en anglais, gabarit LNNS, 8 pages ; le rapport LaTeX en français du cahier des charges initial est **abandonné**. Présentation orale et script de démonstration en anglais (langue de la conférence). L'application et sa documentation restent en français |
| Masques | **Aucun masque manuel** (confirmé) | Segmentation évaluée quantitativement sur le banc synthétique ; sur images réelles : qualitatif et indicateurs de stabilité. T2 remplacée par des descripteurs de région alimentant T3 (§10.4) |

**Classes d'étude** (alignées sur les dossiers constitués par l'utilisateur) : psoriasis, eczéma, lichen plan, pityriasis rosé, rosacée. Effectifs SCIN après exclusion des cas sans étiquette et des ex æquo : 66, 368, 16, 35 et 23 cas (508 cas, 1 121 images). Les petites classes (16 à 35 cas) imposent des intervalles de confiance larges ; la tâche principale sera **psoriasis contre les quatre autres classes réunies**, la tâche à cinq classes étant secondaire.
