# 06 — Stratégie algorithmique

> Toutes les valeurs numériques ci-dessous sont des **valeurs par défaut provisoires**, issues des conventions usuelles ou choisies pour leur interprétabilité. **Aucune n'a encore été calibrée sur des images réelles.** Elles sont toutes exposées dans l'interface et devront être évaluées sur des images représentatives (protocole au §8).

---

## 0. Notations

| Symbole | Signification |
|---|---|
| I | Image RGB de travail (prétraitée), H × W |
| L\*, a\*, b\*, C\* | Composantes Lab (unités CIE) ; C\* = √(a\*² + b\*²) (chroma) |
| H, S, V | Teinte (°), saturation, valeur ∈ [0, 1] |
| M | Masque du membre ; ∂M sa frontière |
| Ω | Domaine de référence = érosion de M par un disque de rayon r_ref (exclut la frontière, où les pixels sont mélangés) |
| L | Masque de la zone candidate |
| med, MAD | Médiane, écart absolu médian ; σ̂ = 1,4826 · MAD (estimateur robuste de l'écart-type) |
| z_X(p) | (X(p) − med_Ω(X)) / σ̂_Ω(X) : écart robuste du pixel p à la peau de référence pour la grandeur X |

---

## 1. Étape 0 — Chargement et validation

1. Vérification de la taille en octets ≤ `max_upload_mb`.
2. `PIL.Image.open` → `verify()` (détecte la corruption), puis réouverture et `load()` (détecte la troncature).
3. `Image.MAX_IMAGE_PIXELS = max_pixels`, avec interception de `DecompressionBombError` et de `DecompressionBombWarning`.
4. `ImageOps.exif_transpose`, puis conversion en RGB (RGBA → composition sur un gris neutre et avertissement ; L → RGB et avertissement). **Les métadonnées sont abandonnées.**
5. Contrôles : côté minimal, rapport d'aspect, image uniforme (écart-type des niveaux de gris < 2).

| Paramètre | Défaut | Nature |
|---|---|---|
| `max_upload_mb` | 25 | limite technique |
| `min_side` | 128 px | limite technique |
| `max_pixels` | 50 × 10⁶ | protection mémoire |
| `max_aspect_ratio` | 6 | avertissement |
| `uniform_std_max` | 2,0 (niveaux de gris 0–255) | rejet |

### 1.1 Indicateurs de qualité de l'image (heuristiques, configurables)

| Indicateur | Calcul | À VÉRIFIER si | INVALIDE si |
|---|---|---|---|
| Luminosité moyenne | moyenne de L\* | < 30 ou > 85 | < 15 |
| Sous-exposition | part des pixels de V < 0,08 | > 25 % | > 60 % |
| Surexposition | part des pixels de max(R, G, B) ≥ 250 | > 15 % | > 50 % |
| Netteté | variance du laplacien (niveaux de gris, résolution de travail) | < 20 | — |

Ces indicateurs sont recalculés **à l'intérieur de M** une fois le membre segmenté, car c'est l'exposition de la peau qui compte, et non celle du fond.

---

## 2. Étape 1 — Prétraitement

| Opération | Défaut | Justification |
|---|---|---|
| Redimensionnement (`INTER_AREA`, sans agrandissement) | côté max. **1024 px** | Rend les tailles de noyau (en px) comparables d'une image à l'autre ; borne le temps de calcul. P étant un **rapport**, il est peu sensible à la résolution |
| Débruitage | **médian, k = 3** | Atténue le bruit et les blocs JPEG en préservant les bords |
| Gaussien (option) | σ = 1,0 | — |
| Bilatéral (option) | d = 7, σ_couleur = 40, σ_espace = 7 | Lissage préservant les bords |
| CLAHE sur L\* (option) | **désactivé** ; clip 2,0, tuiles 8 × 8 | Modifie la distribution de L\*, donc la composante « squames » |
| Gray world (option) | **désactivé** | Hypothèse « scène grise en moyenne » fausse sur un gros plan de peau |
| Gamma (option) | 1,0 (neutre) | — |

**Règle de conception** : les options qui modifient les couleurs sont désactivées par défaut et signalées. La segmentation colorimétrique exploite précisément les couleurs d'origine.

---

## 3. Étape 2 — Segmentation du membre

**Objectif** : obtenir M = région anatomique de référence, **lésions comprises**.

### 3.1 M1 — Règle de peau YCrCb
- Pixel « peau » si **Cr ∈ [133, 173]** et **Cb ∈ [77, 127]** (plages de Chai & Ngan, 1999). Option : intersection avec une règle HSV (H ∈ [0°, 50°] ∪ [340°, 360°], S ∈ [0,10 ; 0,70]).
- Limites connues : biais selon le phototype et l'éclairage ; les squames blanches et les plaques très rouges peuvent sortir des plages. M1 n'est donc **qu'un indice**.

### 3.2 M2 — Modèle de fond estimé sur la bordure
1. Bande de bordure de largeur `border_ratio` = 4 % du plus petit côté.
2. K-means (k_bg = 2, graine fixe) sur les couleurs Lab de cette bande → centres de fond c₁, c₂. Cela tolère un fond bicolore ou une ombre portée.
3. Carte de distance : d(p) = minᵢ ΔE₇₆(Lab(p), cᵢ).
4. Seuil τ = max(Otsu(d), **ΔE_min = 10**). Le plancher évite de « découper » une image entièrement couverte de peau.
5. Avantage : **indépendant de la couleur de peau** dès lors que le fond est raisonnablement uniforme et différent de la peau.
- Limite : un membre qui entre par le bord de l'image contamine le modèle de fond. Une bande dont la couleur est proche de M1 est donc exclue de l'estimation du fond.

### 3.3 M3 — GrabCut hybride (défaut)
1. Calcul de M1 et M2 → union U = M1 ∪ M2, accord A = M1 ∩ M2.
2. Initialisation du masque GrabCut :
   - **premier plan certain** = érosion de la plus grande composante de A (rayon 2 % de la diagonale) ;
   - **premier plan probable** = U ;
   - **fond certain** = pixels de la bande de bordure **hors de U** (un membre qui touche le bord n'est donc pas forcé en fond) ;
   - **fond probable** = le reste.
3. Si le premier plan certain est vide : repli sur une initialisation par rectangle (marge de 5 %), ou sur le rectangle d'intérêt fourni par l'utilisateur.
4. `cv2.grabCut` en mode `GC_INIT_WITH_MASK`, **5 itérations**, sur l'image réduite à **512 px** (temps maîtrisé) ; le masque est ensuite agrandi au plus proche voisin puis lissé. Graine fixe (`cv2.setRNGSeed(0)`).

### 3.4 Post-traitement du membre (`mask_refinement.refine_body_mask`)

| Opération | Défaut |
|---|---|
| Fermeture (élément elliptique) | 15 px |
| Ouverture | 7 px |
| Région principale | plus grande composante ; option « multi-régions » : composantes ≥ 30 % de la plus grande |
| **Remplissage des trous** | **activé, sans limite de taille** — indispensable pour inclure les plaques et squames que M1 ou M2 auraient exclues |
| Lissage du contour | médian sur le masque, k = 5 |

### 3.5 Contrôle qualité du membre

| Contrôle | À VÉRIFIER | INVALIDE |
|---|---|---|
| Aire du membre / aire de l'image | < 5 % ou > 98 % (« le membre occupe tout le cadre : la référence est l'image entière ») | **< 2 %** ou masque vide |
| Nombre de composantes significatives (avant sélection) | > 1 | — |
| Solidité (aire / aire de l'enveloppe convexe) | < 0,6 | — |
| Accord entre méthodes IoU(M1, M2) | < 0,5 | — |
| L\* moyen dans M | < 30 | < 15 |
| Surexposition dans M | > 15 % | > 50 % |

---

## 4. Étape 3 — Segmentation de la zone candidate

### 4.1 Peau de référence (commune aux méthodes B, C et D)
1. Ω = érosion de M (r_ref = 5 px).
2. **Estimation robuste en deux passes** : (i) médiane et σ̂ de a\*, L\* et C\* sur Ω ; (ii) exclusion des pixels où z_a > 2 ou z_L > 2 (probablement lésionnels), puis nouvelle estimation sur les pixels restants.
3. Exclusion préalable des **reflets spéculaires** : V > 0,97, S < 0,08 et écart-type local de L\* faible.
4. **Limite documentée** : si la zone candidate couvre plus d'environ 50 % du membre, la référence est biaisée vers la lésion. Le contrôle qualité le signale (§4.7).

### 4.2 Méthode A — Seuillage HSV fixe (référence de base)
- Candidat si **H ∈ [330°, 360°) ∪ [0°, 20°]** (plage circulaire), **S ∈ [0,15 ; 1,0]** et **V ∈ [0,25 ; 1,0]**.
- Rôle : méthode pédagogique, transparente, et **témoin** de la dépendance aux seuils absolus. On s'attend à ce qu'elle soit la plus sensible au phototype.

### 4.3 Méthode B — Lab
- **Mode adaptatif (défaut)** : candidat si **z_a ≥ k_a = 2,0**. Option « squames » : ajout des pixels tels que z_L ≥ k_L = 2,0 **et** C\* ≤ med_Ω(C\*).
- **Mode absolu** : candidat si **a\* ≥ a_min = 20** et L\* ∈ [L_min = 20, L_max = 95].

### 4.4 Méthode C — Score combiné (défaut)
1. Cartes élémentaires, chacune ramenée à [0, z_max = 6] :
   - érythème : e = clip(z_a, 0, z_max) ;
   - squames : s = clip(z_L, 0, z_max) si C\* ≤ med_Ω(C\*), sinon 0 (pixel plus clair **et** plus pâle que la peau de référence) ;
   - texture : t = clip(z_σ, 0, z_max), où σ est l'écart-type local de L\* (fenêtre 7 × 7). Options : entropie locale, magnitude de Sobel.
2. Score : **S = (w_e·e + w_s·s + w_t·t) / (w_e + w_s + w_t)**, avec w_e = 0,6, w_s = 0,25, w_t = 0,15, puis lissage gaussien (σ = 1,5 px).
3. Seuil : **τ = max(Otsu_M(S), τ_min = 1,5)**. Le plancher τ_min joue le rôle de **garde-fou contre les images sans lésion** : un pixel n'est retenu que s'il s'écarte nettement de la peau de référence.
4. Séparabilité : η = σ²_inter / σ²_totale de la partition d'Otsu. Si η < 0,5, le motif « séparation peu nette » est signalé.

*Pourquoi cette méthode par défaut ?* Elle combine les deux signes visuels distincts du psoriasis en plaques (érythème et desquamation), reste relative au sujet et donne une carte de score **interprétable**, affichable dans l'interface.

### 4.5 Méthode D — K-means dans Lab
1. Caractéristiques par pixel de M : (z_L, z_a, z_b), c'est-à-dire normalisées par la peau de référence.
2. K-means, **k = 3** (réglable de 2 à 5), initialisation k-means++, 3 essais, graine fixe.
3. Un cluster est candidat si sa moyenne vérifie **z̄_a ≥ k_a**, ou **z̄_L ≥ k_L avec un chroma moyen inférieur à celui de la référence**.
4. Garde-fou : si aucun cluster ne satisfait ces critères, P = 0 (même logique que τ_min).

### 4.6 Post-traitement de la zone (`mask_refinement.refine_lesion_mask`)

| Opération | Défaut | Rôle |
|---|---|---|
| Restriction | L ← L ∩ M | Inclusion garantie |
| Ouverture | 3 px | Suppression du bruit ponctuel |
| Fermeture | 5 px | Fusion des fragments d'une même plaque |
| Remplissage des petits trous | aire ≤ 200 px | Squames internes non détectées |
| Taille minimale de composante | 100 px | Faux positifs ponctuels |
| Filtre **ombre** | composante dont L\* moyen < med_Ω(L\*) − 2σ̂ **et** z̄_a < k_a | Zone sombre sans rougeur |
| Filtre **reflet** | > 50 % de pixels spéculaires | Reflet pris pour une squame |
| Filtre **filiforme** | excentricité > 0,98 **et** petit axe < 4 px | Plis, poils, bord du membre |
| Filtre **bord** | composante entièrement dans la bande ∂M (distance < 5 px) **et** z̄_a < k_a | Ombre au bord du membre |

Chaque composante supprimée est journalisée avec son **motif** et affichée (EF-26).

### 4.7 Contrôle qualité de la zone

| Contrôle | Seuil (À VÉRIFIER) | Motif affiché |
|---|---|---|
| P > 50 % | — | Référence de peau saine possiblement biaisée |
| Plus de 200 composantes | — | Masque fragmenté (bruit, texture) |
| η (Otsu) < 0,5 | méthode C | Séparation peu nette entre zone et peau |
| Dice(B, C) < 0,3 | si les deux sont calculées | Forte instabilité selon la méthode |
| P = 0 | — | *Information* : « Aucune zone candidate détectée avec ces paramètres » (ce n'est **pas** « absence de lésion ») |

### 4.8 Faux positifs et faux négatifs

| Faux positifs | Mécanisme | Stratégie |
|---|---|---|
| Ombres | L\* bas, souvent sans augmentation de a\* | Filtre « ombre » ; L\* exclu du critère d'érythème |
| Reflets | V saturé, S faible : ressemble à une squame | Masque spéculaire exclu avant le score ; filtre par composante |
| Rougeurs non spécifiques (frottement, chaleur, vasodilatation) | a\* élevé | **Non distinguables par la couleur seule** → limite documentée ; correction manuelle |
| Pigmentation naturelle (grains de beauté, taches) | Écart en L\* ou b\* | Le critère porte sur a\* et sur les squames (pâles), pas sur l'assombrissement |
| Texture de peau, poils | Composante texture | Poids faible (w_t) ; filtre filiforme ; taille minimale |
| Éclairage non uniforme | z-scores biaisés localement | Indicateurs d'exposition ; option CLAHE ; limite documentée |
| Artefacts (pansement, encre, bijou) | Couleurs atypiques | Hypothèse H5 ; correction manuelle |
| Fond | Fuite du masque du membre | Restriction à M ; contrôle qualité du membre |

| Faux négatifs | Mécanisme | Limite ou stratégie |
|---|---|---|
| Lésions peu contrastées, peau foncée | z_a faible | Seuils relatifs (atténuation partielle) ; **analyse stratifiée par teinte** dans la validation |
| Couleur proche de la peau saine | Score sous τ_min | Abaisser k_a et τ_min (au prix de plus de faux positifs) ; correction manuelle |
| Lésion étendue (> 50 % du membre) | Référence biaisée | Contrôle qualité ; correction manuelle |
| Lésion au bord ou partiellement visible | Exclue de Ω ou coupée par M | Ω ne sert qu'à la référence ; la détection porte sur tout M |
| Faible texture (plaques sans squames) | e seul | e porte le poids principal (0,6) |
| Variations de luminosité | z_L faussé | Signalé par les indicateurs d'exposition |

---

## 5. Étape 4 — Correction manuelle

- Deux éditeurs indépendants : **membre** (M) et **zone** (L), chacun conservant son masque automatique intact.
- L_final = ((L_auto ∪ ajouts) \ retraits) ∩ M_final, avec des opérations rejouées dans l'ordre (voir doc 05 §6).
- Si M_final change, L_final est **automatiquement** ré-intersecté avec le nouveau membre.
- Traçabilité : `manual_correction = True`, `manual_changed_fraction = |L_final Δ L_auto| / |M_final|`, et nombre d'opérations.
- Baguette magique (optionnelle) : remplissage par diffusion depuis un clic, limité à M, critère ΔE₇₆ ≤ tolérance (défaut 8).

---

## 6. Étape 5 — Calcul de surface

### 6.1 Formule et contrôles

```
A_membre = Σ M(p)                      (pixels)
A_zone   = Σ (L ∧ M)(p)                (pixels)
P        = 100 · A_zone / A_membre     (%)
```

**Zones d'exclusion (EF-63, ajout de la Phase B)** : si un masque d'exclusion E est fourni, M et L sont remplacés par M \ E et L \ E avant le calcul. Le rapport |M ∩ E| / |M| est exporté (statut « À VÉRIFIER » au-delà de 20 %). Avec E vide, le calcul est inchangé.

Contrôles bloquants (`MaskConsistencyError` ou `CalculationError`) : dimensions identiques ; type booléen (ou binaire strict {0, 1} / {0, 255}, converti) ; A_membre > 0 ; résultat dans [0, 100]. Les pixels de L hors de M ne sont pas une erreur : ils sont **retirés et comptés** (`removed_outside_px`).

### 6.2 Intervalle de sensibilité au contour

```
P− = 100 · |érosion₁(L) ∧ M| / A_membre        P+ = 100 · |dilatation₁(L) ∧ M| / A_membre
```

Cet intervalle traduit la sensibilité de P à **un pixel d'incertitude sur le contour**. C'est une **analyse de sensibilité, pas un intervalle de confiance statistique**, et il est présenté comme tel. Il est large lorsque la zone est fragmentée (beaucoup de contour par rapport à l'aire), ce qui est précisément l'information utile.

### 6.3 Pourquoi pas de cm² : étude du repère physique

Un repère de dimensions connues (règle, carte de calibration, marqueur imprimé, p. ex. ArUco) donne une échelle s (cm/px) **dans son propre plan**. On aurait alors A_cm² = N_px · s². Cette conversion n'est valide que si :
1. la surface mesurée est **plane** ;
2. elle est **parallèle** au capteur ;
3. elle se trouve **à la même distance** que le repère ;
4. la **distorsion de l'objectif** est négligeable ou corrigée.

Aucune de ces conditions n'est satisfaite pour un membre :

- **Courbure** : un membre est approximativement cylindrique. Vu de face, un cylindre de rayon r et de longueur h présente une demi-surface visible réelle de **π·r·h**, mais une aire projetée de **2·r·h**. La projection sous-estime donc la surface visible d'un facteur **2/π ≈ 0,64**, soit **jusqu'à environ 36 %**. Ce résultat est purement géométrique.
- **Biais de position** : un élément de surface faisant un angle θ avec la direction de visée est comprimé d'un facteur **cos θ**. Une lésion au centre du membre (θ ≈ 0°) est peu déformée ; la même lésion près de la silhouette (θ = 60°) apparaît **deux fois plus petite**. **P lui-même dépend donc de la position des lésions** par rapport à la caméra : c'est une limite fondamentale de toute mesure 2D, à documenter dans l'article.
- **Perspective et distance** : l'échelle varie avec la profondeur ; un repère posé à côté du membre n'est pas à la même distance que toute la surface.
- **Orientation** : une inclinaison du membre comprime l'image dans une direction.

**Décision** : V1 = **pixels + pourcentage de la surface visible projetée** uniquement. Le pourcentage, en tant que rapport, n'a pas besoin d'échelle, mais il reste soumis au biais de projection. Perspectives : mesure de cm² sur des zones quasi planes avec repère coplanaire ; prises de vue multiples ; reconstruction 3D.

---

## 7. Statut global

```
statut_global = pire( statut_image, statut_membre, statut_zone )
                avec INVALIDE > À VÉRIFIER > VALIDE
```

- INVALIDE : P n'est pas affiché comme résultat ; les exports portent « NA » et le statut.
- Une correction manuelle du membre **lève** les motifs bloquants liés à la segmentation automatique du membre (le membre est alors défini par l'utilisateur), mais pas ceux liés à l'image (p. ex. trop sombre) → statut maximal « À VÉRIFIER (corrigé manuellement) ».

---

## 8. Évaluation : métriques et données

### 8.1 Métriques (module `metrics.py`)

Pour un masque prédit P̂ et une référence R (à l'intérieur du membre de référence pour la zone) :

| Métrique | Formule | Remarque |
|---|---|---|
| Dice | 2·\|P̂ ∩ R\| / (\|P̂\| + \|R\|) | Pour des masques binaires, **identique au F1 pixel à pixel** ; les deux sont rapportés car le cahier des charges les demande, avec cette équivalence explicitée |
| IoU (Jaccard) | \|P̂ ∩ R\| / \|P̂ ∪ R\| | IoU = Dice / (2 − Dice) |
| Précision | VP / (VP + FP) | Proportion des pixels détectés qui sont corrects |
| Rappel | VP / (VP + FN) | Proportion de la référence retrouvée |
| Erreur absolue de surface | P_auto − P_ref (points de %) | Signée ; **métrique principale pour l'objectif « pourcentage »** |
| Erreur relative de surface | (P_auto − P_ref) / P_ref | Non définie si P_ref = 0 → « NA » |
| Accord P_auto / P_ref | Bland–Altman : biais moyen, limites d'accord ± 1,96 σ | Sur un jeu d'images |

**Conventions pour les masques vides** (documentées et testées) : si les deux masques sont vides, Dice = IoU = 1 ; si un seul est vide, Dice = IoU = 0 ; une précision ou un rappel non défini vaut « NA », jamais 0 implicite.

Le membre et la zone sont évalués **séparément** : une erreur sur M fausse le dénominateur de P même si L est parfait.

### 8.2 Banc d'essai synthétique (`synthetic.py`)
- Fond (uni, dégradé, texturé) ; membre = forme allongée lisse (capsule ou ellipse déformée) ; teinte de peau échantillonnée sur une **plage de valeurs Lab allant de clair à foncé** ; texture de peau = bruit filtré ; plaques = taches à bords lisses avec un décalage Δa\* réglable et des mouchetures claires (squames) ; perturbations optionnelles : gradient d'éclairage, ombre portée, reflet, bruit JPEG.
- Les masques sont connus **exactement**, donc P_vrai l'est aussi.
- **Portée** : ce banc vérifie l'**implémentation** et mesure la **robustesse à des perturbations contrôlées** (contraste, teinte, éclairage). **Il ne valide en aucun cas la performance sur de vraies images cliniques**, et les résultats seront présentés sous ce titre.

### 8.3 Données réelles (protocole détaillé en Phase F/G : `validation_protocol.md`)
- Images utilisables uniquement avec une autorisation (consentement, licence compatible).
- Sources publiques à **étudier**, sans téléchargement à ce stade : p. ex. Fitzpatrick 17k (images cliniques annotées par teinte de peau, **sans masques de segmentation** ; images issues d'atlas en ligne, licences à vérifier image par image), ISIC Archive (essentiellement de la **dermoscopie** de lésions pigmentées, peu pertinent ici), atlas dermatologiques (droits souvent **restrictifs**). → Une annotation manuelle sera nécessaire dans tous les cas.
- Référence manuelle : annotation de M et de L par **au moins 2 annotateurs** indépendants (outil externe ou correction manuelle de l'application puis export du masque) ; accord inter-annotateurs mesuré par Dice ; fusion par vote majoritaire ou STAPLE ; documentation des désaccords. **L'accord inter-annotateurs constitue le plafond de performance attendu.**
- Stratification : éclairage, arrière-plan, région anatomique, teinte de peau (ITA calculé sur la peau de référence, à titre descriptif).
- **Aucun résultat ne sera rapporté sans avoir été effectivement mesuré.**
