# 02 — État de l'art synthétique

> Objet : passer en revue les méthodes **classiques** de segmentation applicables aux images dermatologiques et indiquer, pour chacune, si elle est **implémentée**, **implémentée en option**, **étudiée seulement** ou **hors périmètre (perspective)**.
> Les références (§5) sont des travaux fondateurs ou largement cités. **Avant toute intégration dans l'article, vérifier le DOI et la pagination de chacune.** Aucune donnée chiffrée n'est tirée de ces travaux dans ce document.

Légende des statuts : 🟢 Implémenté · 🟡 Implémenté en option · 🔵 Étudié seulement · ⚪ Perspective

---

## 1. Espaces colorimétriques

| Espace | Principe | Avantages | Limites | Usage dans le projet | Statut |
|---|---|---|---|---|---|
| **RGB** | Canaux rouge, vert, bleu du capteur | Natif, aucune conversion | Luminance et chrominance fortement corrélées : un changement d'éclairage modifie les trois canaux | Détection de la saturation (surexposition, reflets) | 🔵 comme espace de segmentation · 🟢 pour le contrôle qualité |
| **HSV** | Teinte (H), saturation (S), valeur (V) | Intuitif ; la teinte « rouge » se règle directement | H **circulaire** (le rouge est à cheval sur 0°/360°) ; H instable quand S est faible ; V n'est pas perceptuel | Méthode A (zone candidate) ; détection spéculaire | 🟢 |
| **CIE L\*a\*b\*** | L\* = clarté, a\* = axe vert→rouge, b\* = axe bleu→jaune | Approximativement **perceptuellement uniforme** ; L\* sépare la luminance ; **a\* est un bon indicateur de rougeur (érythème)** ; distances ΔE interprétables | Dépend de l'illuminant supposé (D65) ; balance des blancs de l'appareil inconnue | Méthodes B, C, D ; modèle de fond du membre ; statistiques de peau de référence | 🟢 |
| **YCrCb** | Luminance Y + différences de chrominance Cr, Cb | Modèle classique de détection de peau (règle de Chai & Ngan) ; peu coûteux | Plages fixes biaisées selon le phototype et l'éclairage | Méthode M1 (membre), comme indice parmi d'autres | 🟢 |

**Point technique important** — Avec des images 8 bits, OpenCV code Lab et HSV dans des échelles non standard (H ∈ [0, 179], L ∈ [0, 255], a et b décalés de +128). Le projet convertit à partir d'images **float32 normalisées** afin de travailler en **unités physiques** : L\* ∈ [0, 100], a\* et b\* signés, H en degrés ∈ [0, 360), S et V ∈ [0, 1]. Les seuils affichés dans l'interface sont ainsi interprétables et comparables à la littérature.

---

## 2. Méthodes de segmentation

### 2.1 Seuillage colorimétrique fixe (HSV, Lab, YCrCb)
- **Principe** : un pixel appartient à la classe si chaque composante se trouve dans un intervalle [min, max].
- **Avantages** : simple, rapide, explicable, pédagogique.
- **Limites** : très sensible au phototype, à l'éclairage, à la balance des blancs et à l'appareil. Aucun jeu de seuils ne convient à toutes les images.
- **Conditions d'utilisation** : prises de vue standardisées (même appareil, même éclairage, même fond).
- **Statut** : 🟢 méthode A (HSV) et mode « absolu » de la méthode B (Lab) — conservés comme **références de base** pour la comparaison.

### 2.2 Seuillage adaptatif relatif au sujet (statistiques robustes)
- **Principe** : on estime les statistiques de la **peau du sujet** dans le membre (médiane, MAD : écart absolu médian) et l'on retient les pixels qui s'en écartent fortement : z = (x − médiane) / (1,4826 · MAD).
- **Avantages** : s'adapte au phototype et au niveau d'éclairage global ; seuil exprimé en « nombre d'écarts » plutôt qu'en valeur absolue.
- **Limites** : si la zone candidate couvre plus d'environ la moitié du membre, la référence « peau saine » est biaisée. Les variations d'éclairage **locales** (gradient, ombre) ne sont pas corrigées.
- **Statut** : 🟢 mode « adaptatif » de la méthode B et base de la méthode C. C'est le **cœur méthodologique** du projet.

### 2.3 Otsu
- **Principe** : choisit le seuil qui maximise la variance inter-classes d'un histogramme bimodal (Otsu, 1979).
- **Avantages** : automatique, sans paramètre, fournit une mesure de séparabilité (rapport η = σ²_inter / σ²_totale).
- **Limites** : suppose deux classes. Sur une image **sans lésion**, Otsu sépare quand même l'histogramme en deux et produit des faux positifs.
- **Statut** : 🟢 seuillage de la carte de distance au fond (membre, M2) et de la carte de score (zone, méthode C), **toujours combiné à un seuil plancher** (z_min) et à un contrôle de séparabilité.

### 2.4 Seuillage adaptatif local (moyenne ou gaussienne de voisinage)
- **Principe** : le seuil varie selon la moyenne locale (`cv2.adaptiveThreshold`).
- **Avantages** : robuste aux gradients d'éclairage, utile pour des structures claires et fines (squames).
- **Limites** : défini sur une image en niveaux de gris ; réagit à toute texture (pores, poils) ; produit des masques fragmentés.
- **Statut** : 🟡 option de la composante « squames » de la méthode C (sur le canal L\*).

### 2.5 Détection de contours (Canny, Sobel)
- **Principe** : Sobel estime le gradient ; Canny ajoute la suppression des non-maxima et un seuillage par hystérésis (Canny, 1986).
- **Avantages** : localisation précise des transitions.
- **Limites** : contours **ouverts** et fragmentés ; le grain de peau, les poils et les squames génèrent de nombreux contours parasites. Ces contours ne délimitent pas directement une région.
- **Statut** : 🟢 Canny pour la **visualisation** (pages Prétraitement et Membre) ; 🟡 magnitude de Sobel comme variante de la composante texture. 🔵 Comme méthode de segmentation autonome, **non retenue**, pour les raisons ci-dessus.

### 2.6 Texture
| Descripteur | Principe | Coût | Statut |
|---|---|---|---|
| **Écart-type local** de L\* | Dispersion dans une fenêtre glissante | Très faible (filtres de boîte) | 🟢 composante texture par défaut (méthode C) |
| **Entropie locale** | Désordre de l'histogramme local (`skimage.filters.rank.entropy`) | Modéré | 🟡 option |
| **Magnitude du gradient** (Sobel) | Intensité locale des transitions | Faible | 🟡 option |
| **GLCM / Haralick** | Statistiques de co-occurrence des niveaux de gris (Haralick, 1973) | Élevé si calculé pixel par pixel | 🔵 étudié — coût disproportionné pour un gain incertain sans données d'apprentissage |
| **LBP** | Motifs binaires locaux (Ojala, 2002) | Modéré | 🔵 étudié — plus utile en classification supervisée |

**Justification** : les squames rendent la surface des plaques plus irrégulière que la peau saine environnante. Un descripteur simple suffit à exploiter cet indice, sans multiplier les paramètres.

### 2.7 Filtrage spatial
| Filtre | Intérêt | Risque | Statut |
|---|---|---|---|
| **Médian** | Bruit impulsionnel et artefacts JPEG ; préserve les bords | Efface les petites structures si le noyau est grand | 🟢 par défaut (noyau 3) |
| **Gaussien** | Lissage général | Floute les bords des lésions | 🟢 option |
| **Bilatéral** | Lissage préservant les contours (Tomasi & Manduchi, 1998) | Plus lent ; paramètres sensibles | 🟢 option |
| **CLAHE** sur L\* | Rehaussement local du contraste (Zuiderveld, 1994) | **Modifie les statistiques de couleur** utilisées par la segmentation | 🟡 option désactivée par défaut |
| **Balance des blancs « gray world »** | Correction de dominante (Buchsbaum, 1980) | Hypothèse fausse si la scène est dominée par la peau | 🟡 option expérimentale désactivée par défaut |

### 2.8 Morphologie mathématique
- **Opérations** : érosion, dilatation, ouverture (supprime les petits objets et les excroissances), fermeture (bouche les petits trous et les fissures), remplissage des trous, élément structurant elliptique (Serra, 1982 ; Soille, 2003).
- **Avantages** : nettoyage explicable des masques, contrôle géométrique direct.
- **Limites** : les tailles de noyau dépendent de la résolution, d'où une **résolution de travail fixe** ; une ouverture trop forte efface les petites lésions.
- **Statut** : 🟢 module `mask_refinement`.

### 2.9 Analyse des composantes connexes
- **Principe** : étiquetage des régions, puis mesures par région (aire, excentricité, solidité, intensité moyenne).
- **Usage** : conservation de la région principale du membre ; filtrage des faux positifs par taille, forme, luminance et rougeur ; suppression de composantes en correction manuelle.
- **Statut** : 🟢.

### 2.10 Ligne de partage des eaux (watershed)
- **Principe** : immersion d'une carte de gradient depuis des marqueurs (Vincent & Soille, 1991).
- **Avantages** : sépare des objets qui se touchent.
- **Limites** : sur-segmentation sans marqueurs fiables ; sensible au bruit.
- **Statut** : 🔵 **étudié, non implémenté**. Le calcul de surface n'exige pas de séparer les lésions entre elles (seule l'union compte). Le watershed n'apporterait de valeur qu'au **comptage** des lésions, hors périmètre. Il est présenté comme perspective.

### 2.11 Partitionnement non supervisé (K-means)
- **Principe** : regroupe les pixels du membre en *k* classes dans l'espace (L\*, a\*, b\*) normalisé (Lloyd, 1982 ; initialisation k-means++, Arthur & Vassilvitskii, 2007).
- **Avantages** : ne nécessite aucune plage de couleur ; s'adapte à l'image.
- **Limites** : produit **toujours** *k* classes, y compris sans lésion ; le choix de *k* est arbitraire ; il faut une règle pour désigner la ou les classes « candidates ».
- **Statut** : 🟢 méthode D (zone candidate), avec une règle de désignation fondée sur l'écart à la peau de référence et un garde-fou z_min.

### 2.12 Graph-cut / GrabCut
- **Principe** : modélisation des couleurs du premier plan et du fond par des mélanges de gaussiennes, puis coupe minimale d'un graphe combinant un terme de couleur et un terme de régularité spatiale (Boykov & Jolly, 2001 ; Rother et al., 2004). L'algorithme est disponible dans OpenCV (`cv2.grabCut`).
- **Avantages** : très efficace pour extraire un objet principal du fond ; accepte une initialisation par masque ou par rectangle ; régularité spatiale intégrée.
- **Limites** : coût de calcul (quelques secondes en haute résolution) ; dépend de la qualité de l'initialisation ; difficultés quand le fond a la même couleur que la peau.
- **Statut** : 🟢 méthode M3 « hybride » (membre, **par défaut**), initialisée automatiquement par M1 et M2, avec un rectangle d'intérêt optionnel.

### 2.13 Segmentation semi-automatique
- **Croissance de région / baguette magique** : à partir d'un pixel cliqué, propagation aux voisins de couleur proche (ΔE < tolérance). 🟡 outil optionnel de correction manuelle (priorité « souhaitable »).
- **Rectangle d'intérêt** pour GrabCut : 🟢.
- **Correction manuelle** (ajout et retrait) : 🟢 (voir spécifications EF-30 à EF-37).

### 2.14 Approches par apprentissage
| Approche | Remarque | Statut |
|---|---|---|
| Classifieurs pixel par pixel (SVM, forêts aléatoires) sur des descripteurs couleur et texture | Nécessitent des masques annotés en quantité suffisante | ⚪ perspective — l'application pourra produire ces annotations grâce à la correction manuelle |
| Réseaux convolutifs de segmentation (famille U-Net, Ronneberger et al., 2015) | État de l'art en segmentation médicale ; exigent des données annotées, sont moins explicables et sortent du cadre « classique, CPU, local » | ⚪ perspective |

---

## 3. Spécificités du psoriasis

- La segmentation automatique des **squames** a fait l'objet de travaux dédiés (p. ex. Lu et al., 2013), qui confirment que l'érythème et la desquamation sont deux phénomènes visuels distincts, à traiter séparément puis à combiner. C'est la logique de la **méthode C** (score érythème + squames + texture).
- Les bords bien délimités des plaques favorisent les méthodes de seuillage suivies de morphologie, mais les **squames blanches** peuvent être exclues à la fois du masque « peau » et du masque « rougeur ». Conséquence de conception : **le masque du membre doit être rempli** (remplissage des trous), sinon les lésions sortent du dénominateur.
- La dépendance au **phototype** est la limite principale des approches colorimétriques. Elle justifie les seuils relatifs et l'analyse stratifiée prévue dans le protocole de validation. L'angle typologique individuel ITA (Chardon et al., 1991), calculable à partir de L\* et b\*, peut servir de **descripteur colorimétrique** de la teinte pour stratifier l'analyse. Ce n'est pas une classification médicale.

---

## 4. Synthèse : méthodes retenues

| Étape | Méthode | Statut | Rôle |
|---|---|---|---|
| Prétraitement | Redimensionnement, médian, gaussien, bilatéral | 🟢 | Débruitage, résolution maîtrisée |
| Prétraitement | CLAHE (L\*), gray world, gamma | 🟡 | Expérimental, désactivé par défaut |
| Membre | M1 — peau YCrCb (+ HSV) | 🟢 | Indice couleur peau |
| Membre | M2 — modèle de fond de bordure (Lab, ΔE, Otsu) | 🟢 | Indépendant du phototype si le fond est simple |
| Membre | **M3 — GrabCut hybride (M1 + M2)** | 🟢 **défaut** | Robustesse sur fonds variés |
| Zone | A — HSV fixe | 🟢 | Référence de base pédagogique |
| Zone | B — Lab (absolu / **adaptatif**) | 🟢 | Rougeur relative à la peau du sujet |
| Zone | **C — Score combiné (érythème + squames + texture) + Otsu avec plancher** | 🟢 **défaut** | Méthode principale |
| Zone | D — K-means Lab | 🟢 | Alternative non supervisée |
| Nettoyage | Morphologie, composantes connexes, filtres de faux positifs | 🟢 | Commun à toutes les méthodes |
| Visualisation | Canny, Sobel | 🟢 / 🟡 | Contours, carte de gradient |
| — | Watershed, GLCM, LBP | 🔵 | Étudiés, non retenus (justifiés) |
| — | Apprentissage supervisé / profond | ⚪ | Perspectives |

---

## 5. Références (à vérifier avant intégration au rapport)

1. Otsu, N. (1979). A threshold selection method from gray-level histograms. *IEEE Transactions on Systems, Man, and Cybernetics*, 9(1), 62–66.
2. Canny, J. (1986). A computational approach to edge detection. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 8(6), 679–698.
3. Rother, C., Kolmogorov, V., & Blake, A. (2004). "GrabCut": interactive foreground extraction using iterated graph cuts. *ACM Transactions on Graphics*, 23(3), 309–314.
4. Boykov, Y., & Jolly, M.-P. (2001). Interactive graph cuts for optimal boundary & region segmentation of objects in N-D images. *Proc. IEEE ICCV*.
5. Zuiderveld, K. (1994). Contrast limited adaptive histogram equalization. In *Graphics Gems IV*, Academic Press, 474–485.
6. Serra, J. (1982). *Image Analysis and Mathematical Morphology*. Academic Press.
7. Soille, P. (2003). *Morphological Image Analysis: Principles and Applications* (2nd ed.). Springer.
8. Vincent, L., & Soille, P. (1991). Watersheds in digital spaces: an efficient algorithm based on immersion simulations. *IEEE TPAMI*, 13(6), 583–598.
9. Chai, D., & Ngan, K. N. (1999). Face segmentation using skin-color map in videophone applications. *IEEE Transactions on Circuits and Systems for Video Technology*, 9(4), 551–564.
10. Kakumanu, P., Makrogiannis, S., & Bourbakis, N. (2007). A survey of skin-color modeling and detection methods. *Pattern Recognition*, 40(3), 1106–1122.
11. Haralick, R. M., Shanmugam, K., & Dinstein, I. (1973). Textural features for image classification. *IEEE Transactions on Systems, Man, and Cybernetics*, 3(6), 610–621.
12. Ojala, T., Pietikäinen, M., & Mäenpää, T. (2002). Multiresolution gray-scale and rotation invariant texture classification with local binary patterns. *IEEE TPAMI*, 24(7), 971–987.
13. Tomasi, C., & Manduchi, R. (1998). Bilateral filtering for gray and color images. *Proc. IEEE ICCV*.
14. Buchsbaum, G. (1980). A spatial processor model for object colour perception. *Journal of the Franklin Institute*, 310(1), 1–26.
15. Lloyd, S. (1982). Least squares quantization in PCM. *IEEE Transactions on Information Theory*, 28(2), 129–137.
16. Arthur, D., & Vassilvitskii, S. (2007). k-means++: the advantages of careful seeding. *Proc. ACM-SIAM SODA*.
17. Sezgin, M., & Sankur, B. (2004). Survey over image thresholding techniques and quantitative performance evaluation. *Journal of Electronic Imaging*, 13(1), 146–165.
18. Lu, J., Kazmierczak, E., Manton, J. H., & Sinclair, R. (2013). Automatic segmentation of scaling in 2-D psoriasis skin images. *IEEE Transactions on Medical Imaging*, 32(4), 719–730.
19. Griffiths, C. E. M., & Barker, J. N. W. N. (2007). Pathogenesis and clinical features of psoriasis. *The Lancet*, 370(9583), 263–271.
20. Fredriksson, T., & Pettersson, U. (1978). Severe psoriasis — oral therapy with a new retinoid. *Dermatologica*, 157(4), 238–244. *(origine du score PASI)*
21. Chardon, A., Cretois, I., & Hourseau, C. (1991). Skin colour typology and suntanning pathways. *International Journal of Cosmetic Science*, 13(4), 191–208.
22. Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: convolutional networks for biomedical image segmentation. *MICCAI*, LNCS 9351, 234–241.
23. Dice, L. R. (1945). Measures of the amount of ecologic association between species. *Ecology*, 26(3), 297–302.
24. Taha, A. A., & Hanbury, A. (2015). Metrics for evaluating 3D medical image segmentation: analysis, selection, and tool. *BMC Medical Imaging*, 15, 29.
25. Warfield, S. K., Zou, K. H., & Wells, W. M. (2004). Simultaneous truth and performance level estimation (STAPLE). *IEEE Transactions on Medical Imaging*, 23(7), 903–921.
26. Bland, J. M., & Altman, D. G. (1986). Statistical methods for assessing agreement between two methods of clinical measurement. *The Lancet*, 327(8476), 307–310.
27. Groh, M., et al. (2021). Evaluating deep neural networks trained on clinical images in dermatology with the Fitzpatrick 17k dataset. *Proc. IEEE/CVF CVPR Workshops*.
28. Bradski, G. (2000). The OpenCV Library. *Dr. Dobb's Journal of Software Tools*.
29. van der Walt, S., et al. (2014). scikit-image: image processing in Python. *PeerJ*, 2, e453.
30. Harris, C. R., et al. (2020). Array programming with NumPy. *Nature*, 585, 357–362.
