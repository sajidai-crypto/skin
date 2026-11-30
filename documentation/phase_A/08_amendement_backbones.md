# 08 — Amendement : nouveau concept, comparaison de backbones profonds sur SCIN

> **Date** : 29/11/2026. **Demande** : « changer tout le concept du projet et effectuer une comparaison entre 3 ou 4 backbones sur ce jeu de données ».
> **Portée** : cet amendement **remplace l'objectif scientifique** de l'article AISA'27, à savoir la segmentation et la classification par méthodes traditionnelles (amendement 07). Le jeu de données (SCIN, 07 §10.8 et `documentation/scin_dataset.md`), le format de l'article (anglais, LNNS, 8 pages, date limite du 31/01/2027) et les règles d'éthique restent inchangés.

---

## 1. Ce qui change

| Élément | Avant (07) | Désormais (08) |
|---|---|---|
| Question de recherche | Segmentation et classification par descripteurs faits main | **Quel backbone pré-entraîné reconnaît le mieux le psoriasis sur des photographies de smartphone, à quel coût de calcul ?** |
| Méthodes | Descripteurs (couleur, LBP, GLCM, Gabor) et classifieurs classiques | **4 backbones** pré-entraînés sur ImageNet, en deux régimes : extracteur figé (sonde linéaire) et **fine-tuning** complet |
| Rôle du travail antérieur | Méthode principale | **Référence traditionnelle** (descripteurs faits main + SVM / forêt aléatoire), sur les mêmes plis |
| Matériel | CPU, sans GPU | GPU **NVIDIA RTX 5080 Laptop (16 Go)** constaté sur le poste ; PyTorch 2.14.1 + CUDA 13.0 |
| Segmentation et surface (ESPACE) | Au cœur du projet | **Hors du périmètre de l'article** ; le code et ses tests restent disponibles |

La contrainte « sans GPU, sans apprentissage profond » du cahier des charges initial est **levée** par cette demande.

## 2. Backbones retenus (choix par défaut, modifiables)

Critère : couvrir les grandes familles d'architectures avec des modèles de référence, tous disponibles dans torchvision avec des poids ImageNet-1K.

| Backbone | Famille | Paramètres | Raison du choix |
|---|---|---|---|
| **ResNet-50** | CNN résiduel (2016) | 25,6 M | Référence classique, la plus citée |
| **DenseNet-121** | CNN à connexions denses (2017) | 8,0 M | Très utilisé en imagerie médicale et en dermatologie |
| **EfficientNet-B0** | CNN à mise à l'échelle composée (2019) | 5,3 M | Compromis précision/coût, pertinent pour un déploiement sur smartphone (thème *Smart Applications*) |
| **ViT-B/16** | Transformeur visuel (2021) | 86,6 M | Représentant des transformeurs ; teste l'hypothèse selon laquelle ils demandent plus de données |

Les valeurs de paramètres sont celles de la documentation de torchvision ; elles seront **recalculées** par le code et rapportées telles quelles.

## 3. Protocole expérimental

**Données** : sous-ensemble SCIN de 507 cas et 1 120 images, en 5 classes (psoriasis 66 cas, eczéma 368, lichen plan 16, pityriasis rosé 35, rosacée 23).

**Tâches** : (T-A) psoriasis contre les quatre autres classes, tâche principale ; (T-B) cinq classes, tâche secondaire.

**Partition** : validation croisée à 5 plis **groupée par cas** et stratifiée, avec des **plis identiques pour tous les modèles** (comparaison appariée). Dans chaque pli d'apprentissage, 15 % des cas (groupés) servent de validation pour l'arrêt précoce. Aucune image d'un cas de test n'est vue pendant l'apprentissage ni pendant la sélection.

**Régime 1 — extracteur figé (sonde linéaire)** : caractéristiques de l'avant-dernière couche (moyenne globale), puis régression logistique avec régularisation choisie par validation croisée interne groupée. Ce régime mesure la qualité des représentations ImageNet **sans adaptation**.

**Régime 2 — fine-tuning complet** :
- entrée 224 × 224, normalisation ImageNet ;
- augmentations : recadrage aléatoire (échelle 0,6–1), symétries, rotation ± 20°, variation modérée de luminosité, contraste et saturation, **sans variation de teinte**, car la couleur est diagnostique ;
- optimiseur AdamW, taux d'apprentissage de 1e-4 pour le backbone et 1e-3 pour la tête, décroissance cosinus, 30 époques au plus, arrêt précoce (patience 7) sur l'exactitude équilibrée de validation ;
- entropie croisée **pondérée par l'inverse des effectifs** (déséquilibre des classes) ;
- précision mixte ; graines fixées. **3 graines** par configuration si le temps le permet, sinon 1, et le nombre retenu sera indiqué dans l'article.

**Référence traditionnelle** : les 265 descripteurs faits main de l'amendement 07, avec SVM RBF et forêt aléatoire, sur les **mêmes plis**.

**Métriques**, toutes **au niveau du cas** (moyenne des probabilités des images d'un cas) :
- exactitude équilibrée (critère principal), F1 macro, AUC (un-contre-tous pour T-B), rappel par classe, matrice de confusion ;
- IC à 95 % par bootstrap sur les cas ;
- **différences appariées** entre backbones, par bootstrap apparié sur les cas ;
- coût : paramètres, GFLOPs, temps d'entraînement et d'inférence mesurés sur le poste.

**Analyses complémentaires** : stratification descriptive par teinte (Fitzpatrick et Monk estimés) et par type de prise de vue ; cartes Grad-CAM pour quelques images (figure de l'article, avec la mention de licence SCIN).

### 3.1 Règle de décision commune (ajout du 29/11/2026, avant les résultats définitifs)

**Constat** : un premier bilan partiel (tâche binaire : descripteurs faits main, sondes linéaires, ResNet-50 graine 0) montrait que le SVM et la forêt aléatoire faits main **ne prédisaient jamais « psoriasis »** au seuil de 0,5 (exactitude équilibrée 0,50), malgré une AUC de 0,63–0,66. Leurs probabilités sont calibrées sur la prévalence (13 %), alors que les réseaux et les sondes sont entraînés avec des poids de classe. Comparer l'exactitude équilibrée au seuil de 0,5 favorisait donc artificiellement ces derniers.

**Règle adoptée pour toutes les méthodes** : p'_c ∝ p_c / m_c, renormalisé. Ici, m_c est la probabilité moyenne que le modèle attribue à la classe c sur des **données d'apprentissage tenues à l'écart** du même pli : prédictions hors pli de la CV interne pour scikit-learn, validation d'arrêt précoce pour les réseaux. C'est la correction de prior de Saerens et al. (2002) vers des classes équiprobables, sans aucune donnée de test.

**Transparence** :
- la règle a été fixée après ce bilan partiel, avant la série définitive ;
- l'AUC n'en dépend presque pas ;
- l'exactitude équilibrée non ajustée reste enregistrée (`balanced_accuracy_unadjusted` dans `summary.json`) ;
- les probabilités brutes et les priors implicites sont conservés (`predictions_<tâche>_raw.npz`, `predictions_<tâche>_prior.npz`).

## 4. Limites attendues

- **Petits effectifs** : 66 cas de psoriasis, et 16 à 35 cas pour trois classes ; les intervalles de confiance seront larges et la tâche à cinq classes restera exploratoire.
- **Bruit d'étiquette** : les dermatologues eux-mêmes hésitent entre psoriasis et eczéma (52 cas ex æquo exclus). La performance plafonne donc probablement bien en dessous de 1.
- **Hétérogénéité de prise de vue** : gros plan, angle ou distance, et appareils variés ; c'est un cadre réaliste mais bruité.
- **Pré-entraînement ImageNet** : domaine éloigné de la dermatologie. Une comparaison avec des modèles pré-entraînés en dermatologie est une perspective (licences à vérifier).
- Aucune donnée externe de test : les résultats valent pour SCIN et ne prétendent pas à une généralisation clinique.

## 5. Dépendances et licences

- PyTorch 2.14.1 + CUDA 13.0 et torchvision (licence BSD-3). Installation : `requirements-deep.txt`.
- Les poids pré-entraînés (ImageNet-1K, torchvision) sont téléchargés **une fois** par `scripts/download_weights.py` et stockés dans `models/pretrained/` avec leur empreinte SHA-256. Le code de `src/` **ne télécharge rien** : il charge ces fichiers locaux.
- ImageNet est destiné à un usage de recherche non commercial ; c'est compatible avec une publication académique, et ce sera mentionné dans l'article.

## 6. Exécution et écarts au protocole (30/11/2026)

**Série exécutée** : `outputs/backbones/v1` ; 2 tâches × (2 modèles faits main + 4 sondes + 4 backbones fine-tunés × 3 graines), fin le 30/11 à 10 h 36. Le PC s'est mis en veille la nuit du 29 au 30/11 ; le calcul a repris sans perte. Les sorties sont résumées dans `report/report_summary.json`, `report/table_*.md`, `report/paired_*.md` et `report/strata_binary.md`.

**Écarts et précisions, tous décidés avant la rédaction des résultats** :
1. **Analyse statistique** :
   - le rapport recalcule toutes les métriques à partir des prédictions, avec **un seul jeu de 2 000 rééchantillons bootstrap partagé** par toutes les méthodes ;
   - pour le fine-tuning, l'IC porte sur la **moyenne des 3 graines**. La première version du rapport prenait l'IC de la graine 0 et comparait chaque graine séparément ; c'est corrigé ;
   - comparaisons : trois familles de contrastes définies à l'avance, **corrigées par Holm** dans chaque famille :
     - fine-tuning contre sonde linéaire, pour chaque backbone,
     - chaque modèle profond contre le meilleur modèle fait main,
     - meilleure méthode contre toutes les autres.
2. **Coûts** :
   - les temps d'inférence enregistrés à la fin de la série (`summary.json`) ont été mesurés **sur batterie** : GPU bridé, temps environ 7 fois trop longs ;
   - ils sont remplacés par `costs.json` (`scripts/measure_costs.py`, sur secteur), qui ajoute la latence pour une image sur GPU et sur CPU ;
   - les **temps d'entraînement ne sont pas rapportés** : alimentation non contrôlée et interruption par la veille. Le fichier `vit_b_16/seed0/fold1.json` indique 48 140 s.
3. **Grad-CAM** :
   - figure produite avec DenseNet-121 fine-tuné (pli 0, graine 0), le meilleur modèle fine-tuné en AUC, **réentraîné** avec la même recette (les poids des modèles évalués n'étaient pas sauvegardés) ;
   - accord avec le modèle évalué : 69 % des décisions, corrélation des probabilités 0,60. C'est une illustration qualitative, présentée comme telle dans la légende ;
   - les décisions de la figure appliquent la règle de décision commune ;
   - les 5 images retenues (membres uniquement) ont été inspectées : ni visage, ni zone intime, ni signe identifiant.
4. **Instabilité de l'arrêt précoce** : chaque validation interne ne compte que 57 ou 58 cas, dont 7 ou 8 de psoriasis. La meilleure époque varie de 1 à 21 selon le pli et la graine, ce qui est discuté dans l'article.

**Principaux résultats (tâche T-A, niveau cas)** :
- tous les modèles profonds dépassent la meilleure méthode faite main (forêt aléatoire : exactitude équilibrée 0,626, AUC 0,675) ;
- meilleure exactitude équilibrée : sonde linéaire ViT-B/16, 0,751 [0,70 ; 0,80] ;
- meilleure AUC : 0,817, pour cette même sonde et pour DenseNet-121 fine-tuné ;
- aucune différence significative entre backbones, ni entre sonde linéaire et fine-tuning, après correction ;
- EfficientNet-B0 figé (0,38 GMACs) reste à 0,023 de la meilleure exactitude équilibrée.

## 7. Calendrier (date limite : 31/01/2027)

| Période | Livrables |
|---|---|
| 29/11 – 06/12 | Installation, poids, cache d'images, code d'entraînement et tests ; sonde linéaire pour les 4 backbones ; référence traditionnelle |
| 07/12 – 20/12 | Fine-tuning des 4 backbones (T-A puis T-B, graines multiples) ; comparaisons appariées ; mesures de coût |
| 21/12 – 03/01 | Analyses par teinte et par prise de vue ; Grad-CAM ; tables et figures |
| 04/01 – 17/01 | Rédaction de l'article (anglais, LNNS, 8 pages) |
| 18/01 – 31/01 | Relecture, marge, soumission CMT |
