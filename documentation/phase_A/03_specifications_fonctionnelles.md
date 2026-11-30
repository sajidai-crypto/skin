# 03 — Cahier des spécifications fonctionnelles

> Priorités (MoSCoW) : **M** = indispensable (*Must*) · **S** = important (*Should*) · **C** = souhaitable (*Could*).
> Chaque exigence porte un identifiant **EF-xx** qui sera repris dans les tests et dans la checklist finale (Phase H).

---

## 1. Acteurs et cas d'utilisation

```
                        ┌─────────────────────────────────────────────────────┐
                        │              Application (locale)                    │
                        │                                                      │
  ┌──────────────┐      │  (UC1) Importer et valider une image                 │
  │Expérimentateur│─────┼─►(UC2) Prétraiter                                    │
  │  (principal)  │     │  (UC3) Segmenter le membre ──────┐                   │
  └──────────────┘      │  (UC4) Segmenter la zone candidate│◄── «inclut» CQ   │
         │              │  (UC5) Comparer les méthodes      │                  │
         │              │  (UC6) Corriger les masques ──────┘                  │
         │              │  (UC7) Consulter les résultats                       │
         │              │  (UC8) Exporter (PNG/CSV/JSON/PDF)                   │
         │              │  (UC9) Consulter l'historique et le tableau de bord  │
         │              │  (UC10) Lire la documentation                        │
         │              └─────────────────────────────────────────────────────┘
         │              ┌─────────────────────────────────────────────────────┐
         └─────────────►│  Scripts (ligne de commande)                         │
  ┌──────────────┐      │  (UC11) Générer le banc d'images synthétiques        │
  │  Annotateur   │────►│  (UC12) Évaluer par lot contre des masques de        │
  └──────────────┘      │         référence → CSV de métriques                 │
                        └─────────────────────────────────────────────────────┘
```

---

## 2. Exigences fonctionnelles

### 2.1 Importation et validation (page 2)

| ID | Exigence | Prio. | Critère d'acceptation |
|---|---|---|---|
| EF-01 | Importer une image JPG, JPEG, PNG ou WEBP (ajouté en Phase B) par glisser-déposer ou sélection | M | Aperçu affiché en moins d'1 s pour une image de 12 MP |
| EF-02 | Valider le format **par le contenu** (décodage Pillow), et non par la seule extension | M | Un `.txt` renommé en `.jpg` est rejeté avec un message explicite |
| EF-03 | Rejeter les fichiers dépassant la taille maximale (défaut 25 Mo, configurable) | M | Message indiquant la taille reçue et la limite |
| EF-04 | Rejeter les dimensions hors limites : côté < 128 px ou > 50 mégapixels (protection contre les « bombes de décompression ») | M | Test avec une image de 64×64 et un en-tête annonçant 20 000×20 000 |
| EF-05 | Détecter les images corrompues ou tronquées | M | Un JPEG tronqué est rejeté sans plantage |
| EF-06 | Détecter les images vides ou uniformes (écart-type des niveaux de gris inférieur au seuil) | M | Une image noire ou blanche unie est rejetée |
| EF-07 | Signaler un rapport largeur/hauteur anormal (> 6:1) | S | Avertissement non bloquant |
| EF-08 | Appliquer l'orientation EXIF, puis **supprimer toutes les métadonnées** | M | Une photo tournée s'affiche droite ; les exports n'ont aucun EXIF |
| EF-09 | Gérer les modes non RGB : RGBA (composition sur fond neutre et avertissement), niveaux de gris (conversion et avertissement : segmentation couleur non pertinente), palette | S | Tests par mode |
| EF-10 | Afficher les informations de l'image (dimensions d'origine et de travail, mode, poids) et les indicateurs de qualité initiaux (luminosité, sous- et surexposition, netteté) | M | Indicateurs affichés avec leur statut |
| EF-11 | Charger en un clic une image du **banc synthétique** fourni | S | Bouton « Utiliser une image d'exemple » |

### 2.2 Prétraitement (page 3)

| ID | Exigence | Prio. | Critère d'acceptation |
|---|---|---|---|
| EF-12 | Redimensionner de façon contrôlée vers une résolution de travail (côté max., défaut 1024 px), sans agrandissement | M | Les proportions sont conservées ; le facteur d'échelle est enregistré |
| EF-13 | Débruiter : aucun, médian, gaussien ou bilatéral, avec réglage des paramètres | M | Chaque option modifie l'image ; « aucun » renvoie une image identique |
| EF-14 | Options expérimentales (désactivées par défaut) : CLAHE sur L\*, balance des blancs gray world, gamma. Chacune est signalée « modifie les couleurs » | S | Un avertissement s'affiche quand l'option est active |
| EF-15 | Afficher la comparaison avant/après (côte à côte) et les histogrammes | S | — |
| EF-16 | Visualiser les canaux H, S, V, L\*, a\*, b\* et les contours de Canny | S | — |

### 2.3 Segmentation du membre (page 4)

| ID | Exigence | Prio. | Critère d'acceptation |
|---|---|---|---|
| EF-17 | Proposer 3 méthodes : M1 peau YCrCb, M2 modèle de fond, **M3 GrabCut hybride (défaut)** | M | Les trois produisent un masque binaire de la taille de l'image |
| EF-18 | Rendre réglables tous les paramètres (plages Cr et Cb, largeur de bordure, ΔE minimal, itérations GrabCut…) | M | Modifiables sans toucher au code |
| EF-19 | Post-traiter : fermeture, ouverture, conservation de la région principale (ou multi-régions), **remplissage des trous**, lissage | M | Le masque final est sans trou si l'option est active |
| EF-20 | Proposer un rectangle d'intérêt optionnel (semi-automatique) | S | Le rectangle contraint GrabCut |
| EF-21 | Contrôler la qualité : masque vide, trop petit ou trop grand, plusieurs régions, solidité faible, désaccord entre méthodes, membre trop sombre ou surexposé | M | Statut et liste de motifs affichés |
| EF-22 | Afficher l'image originale, l'image prétraitée, le masque, le contour et la superposition | M | — |

### 2.4 Segmentation de la zone candidate (page 5)

| ID | Exigence | Prio. | Critère d'acceptation |
|---|---|---|---|
| EF-23 | Proposer 4 méthodes : A HSV, B Lab (absolu / adaptatif), **C combinée (défaut)**, D K-means | M (A, B, C) · S (D) | Chacune produit un masque binaire |
| EF-24 | Restreindre la segmentation au masque du membre | M | Test : aucun pixel candidat hors du membre |
| EF-25 | Rendre réglables tous les paramètres (plages HSV en degrés et en %, seuils Lab, k, poids, noyaux morphologiques, taille minimale…) | M | Modifiables dans l'interface, avec bulles d'aide |
| EF-26 | Filtrer les faux positifs : taille minimale (M) ; ombres, reflets, structures filiformes (S) | M / S | Le rapport des composantes supprimées et de leur motif est affiché |
| EF-27 | Comparer les méthodes : grille des masques, tableau des P, matrice de Dice entre méthodes | M | — |
| EF-28 | Sélectionner la méthode retenue pour le calcul final | M | La méthode est enregistrée dans les exports |
| EF-29 | Afficher les cartes intermédiaires (z(a\*), score combiné, texture, statistiques de la peau de référence) | S | — |

### 2.5 Correction manuelle (page 6)

| ID | Exigence | Prio. | Critère d'acceptation |
|---|---|---|---|
| EF-30 | **Ajouter** une région au masque (dessin libre, rectangle, polygone, ou formes paramétriques en solution de repli) | M | Le masque final contient la région ajoutée |
| EF-31 | **Retirer** une région du masque | M | Le masque final ne contient plus la région |
| EF-32 | Supprimer une composante connexe en la sélectionnant (clic ou numéro affiché sur l'image) | S | — |
| EF-33 | Annuler la dernière action ; réinitialiser au masque automatique | M | — |
| EF-34 | Importer un masque PNG externe (p. ex. retouché dans GIMP ou Paint) | S | Les dimensions sont vérifiées, la binarisation est appliquée |
| EF-35 | Corriger aussi le masque du **membre** | S | — |
| EF-36 | Distinguer le masque automatique, le masque corrigé et le masque final ; indicateur « corrigé manuellement » et part des pixels modifiés | M | Visible dans les résultats et les exports |
| EF-37 | Baguette magique (croissance de région en Lab avec tolérance ΔE) | C | — |
| EF-38 | Recalculer P immédiatement après chaque correction | M | — |

### 2.6 Calcul de surface (page 7)

| ID | Exigence | Prio. | Critère d'acceptation |
|---|---|---|---|
| EF-39 | Calculer A_membre, A_zone = \|L ∩ M\| et P = A_zone / A_membre × 100 | M | Tests unitaires exacts sur des masques construits |
| EF-40 | Contrôler : membre non vide, dimensions identiques, masques binaires, inclusion de L dans M (les pixels de L hors de M sont retirés et comptés), dénominateur valide, 0 ≤ P ≤ 100 | M | Une exception métier est levée en cas d'incohérence |
| EF-41 | Calculer l'**intervalle de sensibilité au contour** [P−, P+] (érosion ou dilatation de L d'1 px) | S | Affiché à côté de P |
| EF-42 | Calculer des statistiques complémentaires : nombre de composantes, aire moyenne et maximale | S | — |
| EF-43 | **Ne pas calculer de surface en cm²** (contrainte) | M | Aucune unité physique dans l'interface ni dans les exports |

### 2.7 Résultats (page 7)

| ID | Exigence | Prio. | Critère d'acceptation |
|---|---|---|---|
| EF-44 | Afficher l'image originale, le masque du membre, le masque de la zone, la superposition finale, P, [P−, P+], A_membre, A_zone, le statut de qualité et ses motifs, la méthode et les paramètres | M | — |
| EF-45 | Si le statut est **INVALIDE**, ne pas présenter P comme un résultat : valeur masquée, explication, invitation à corriger | M | Test d'interface sur un cas invalide |
| EF-46 | Ajouter le résultat à l'historique de session (action explicite « Enregistrer dans l'historique ») | M | — |

### 2.8 Exports

| ID | Exigence | Prio. | Critère d'acceptation |
|---|---|---|---|
| EF-47 | Exporter en PNG : image originale (résolution de travail, sans EXIF), masque du membre, masque de la zone, superposition, planche de résultat | M | Fichiers décodables, dimensions cohérentes |
| EF-48 | Exporter en CSV : identifiant anonyme, date et heure, méthode, A_membre, A_zone, P, P−, P+, statut, motifs, correction manuelle, part modifiée, paramètres (JSON), version de l'application, empreinte des paramètres | M | Colonnes conformes au schéma ; UTF-8 avec BOM pour Excel |
| EF-49 | Exporter en JSON structuré (schéma Pydantic) | M | Le fichier se relit avec le modèle Pydantic |
| EF-50 | Exporter un rapport PDF expérimental : titre, identifiant, images, résultat, méthodologie, paramètres, limites, avertissement | M | Fichier PDF valide de 2 à 3 pages |
| EF-51 | Exporter une archive ZIP regroupant tous les exports d'une analyse | C | — |
| EF-52 | Avec un statut INVALIDE, laisser P vide (« NA ») dans les exports et inscrire le statut explicitement | M | — |

### 2.9 Historique et tableau de bord (page 8)

| ID | Exigence | Prio. | Critère d'acceptation |
|---|---|---|---|
| EF-53 | Conserver l'historique **en mémoire de session uniquement** (miniatures et résultats, sans image pleine résolution) | M | L'historique disparaît à la fermeture de la session |
| EF-54 | Afficher le tableau de bord : nombre d'analyses, statistiques descriptives de P (min, max, moyenne, médiane), répartition des statuts et des méthodes, graphique | S | Mention « statistiques descriptives, sans valeur diagnostique ni de suivi » |
| EF-55 | Exporter l'historique en CSV ; vider l'historique | M (vider) · S (export) | — |

### 2.10 Documentation et avertissements (pages 1 et 9)

| ID | Exigence | Prio. | Critère d'acceptation |
|---|---|---|---|
| EF-56 | Page d'accueil : nom, description, objectifs, résumé méthodologique, avertissement, bouton « Démarrer l'analyse » | M | — |
| EF-57 | Page Documentation : méthodologie, fonctionnement, limites, avertissements, guide utilisateur (rendu des fichiers Markdown du dossier `documentation/`) | M | — |
| EF-58 | Avertissement « usage expérimental — pas de diagnostic » affiché en permanence (barre latérale) | M | — |

### 2.11 Évaluation expérimentale (scripts)

| ID | Exigence | Prio. | Critère d'acceptation |
|---|---|---|---|
| EF-59 | Module de métriques : Dice, IoU, précision, rappel, F1, erreur absolue et relative de surface, avec des conventions explicites pour les masques vides | M | Tests sur des valeurs calculées à la main |
| EF-60 | Générateur d'images **synthétiques** à vérité terrain exacte (teintes de peau, éclairage, bruit, ombres et reflets paramétrables) | M | P_vrai connu exactement ; résultat reproductible avec une graine fixe |
| EF-61 | Script d'évaluation par lot : dossier d'images + masques de référence → CSV des métriques par image et résumé agrégé | S | Exécutable sur le banc synthétique |
| EF-62 | Script de mesure des temps d'exécution par étape | S | Rapport CSV |

### 2.12 Ajout de la Phase B

| ID | Exigence | Prio. | Critère d'acceptation |
|---|---|---|---|
| EF-63 | **Zones d'exclusion** : l'utilisateur trace des régions non évaluables (filigrane, reflet, pansement), retirées du numérateur **et** du dénominateur : P = \|L ∩ M \ E\| / \|M \ E\| × 100. La part exclue est affichée et exportée ; au-delà de 20 % du membre, le statut passe à « À VÉRIFIER » | S | Test : avec E vide, le résultat est identique à EF-39 ; avec E non vide, calcul exact sur des masques construits |

---

## 3. Entrées et sorties

### 3.1 Entrées

| Entrée | Type / format | Contraintes |
|---|---|---|
| Image | JPG, JPEG, PNG | ≤ 25 Mo ; côté ≥ 128 px ; ≤ 50 MP ; décodable |
| Paramètres | Widgets → modèles Pydantic | Bornes validées (`ge`/`le`) ; valeurs par défaut documentées |
| Corrections | Traits ou formes du canevas, clics, masque PNG importé | Mêmes dimensions que l'image de travail (redimensionnement par plus proche voisin sinon, avec avertissement) |
| Rectangle d'intérêt | 4 entiers (x, y, l, h) | Inclus dans l'image |
| Masques de référence (évaluation) | PNG binaire (0/255) | Même nom de base que l'image |

### 3.2 Sorties

| Sortie | Format | Contenu |
|---|---|---|
| Masque du membre | `bool` H×W → PNG 0/255 | Masque final utilisé |
| Masque de la zone | `bool` H×W → PNG 0/255 | Masque final, restreint au membre |
| Superposition | PNG RGB | Contour du membre + zone semi-transparente (palette adaptée aux daltoniens) |
| Résultat numérique | Modèle `AnalysisResult` | A_membre, A_zone, P, P−, P+, statut, motifs, méthode, paramètres, indicateurs |
| Exports | PNG, CSV, JSON, PDF (ZIP) | Voir §2.8 |
| Métriques d'évaluation | CSV | Par image et agrégées |

---

## 4. Statuts de qualité

| Statut | Signification | Affichage de P | Exemples de motifs |
|---|---|---|---|
| 🟢 **VALIDE** | Aucun contrôle en défaut | Affiché | — |
| 🟠 **À VÉRIFIER** | Résultat calculable, mais au moins un indicateur suggère une fiabilité réduite | Affiché, accompagné des motifs | Plusieurs régions ; couverture > 50 % (référence de peau possiblement biaisée) ; désaccord entre méthodes ; exposition limite ; faible séparabilité |
| 🔴 **INVALIDE** | Prérequis du calcul non satisfait | **Non affiché comme résultat** | Membre vide ou < 2 % de l'image ; image trop sombre ; masques incohérents |
| ✏️ **Corrigé manuellement** | Indicateur **complémentaire** (et non un statut) | — | Une correction manuelle du membre peut faire passer un résultat INVALIDE à « À VÉRIFIER (corrigé manuellement) » |

Les seuils de chaque contrôle sont des **heuristiques provisoires**, configurables et documentées dans `06_strategie_algorithmique.md`. Ils devront être calibrés sur des images représentatives.

---

## 5. Scénarios d'utilisation

**SC1 — Analyse nominale**
1. Accueil → « Démarrer ». 2. Import d'une photo d'avant-bras : validation OK, indicateurs verts. 3. Prétraitement par défaut (médian 3, 1024 px). 4. Membre M3 : statut VALIDE. 5. Zone : comparaison des 4 méthodes, la méthode C est retenue. 6. Pas de correction. 7. Résultats : P = x % [P−, P+], statut VALIDE → « Enregistrer dans l'historique » → export PDF et CSV.

**SC2 — Image invalide**
Import d'un fichier corrompu ou d'une image noire unie : message explicite (cause + action suggérée). Les pages suivantes restent verrouillées.

**SC3 — Membre invalide puis correction**
Fond couleur chair : M3 déborde sur le fond (masque > 98 %, motif « membre occupe tout le cadre / fuite vers le fond »). L'utilisateur trace un rectangle d'intérêt **ou** corrige le masque du membre en page 6. Le statut devient « À VÉRIFIER — corrigé manuellement » et P est recalculé.

**SC4 — Aucune zone candidate**
Peau sans anomalie visible : le score combiné ne dépasse jamais z_min, donc P = 0 %. Le message est « Aucune zone candidate détectée avec ces paramètres », **et non** « absence de lésion ».

**SC5 — Évaluation expérimentale par lot**
`python scripts/evaluate_dataset.py --images data/images --masks data/masks --method C` produit un CSV de métriques par image et un résumé (moyenne ± écart-type, médiane), stratifiés si des métadonnées sont fournies.

---

## 6. Pages de l'interface (vue fonctionnelle)

| # | Page | Contenu essentiel | Accès |
|---|---|---|---|
| 1 | Accueil | Présentation, objectifs, méthodologie résumée, avertissement, « Démarrer » | Toujours |
| 2 | Importation | Upload, aperçu, informations, contrôle qualité initial, images d'exemple | Toujours |
| 3 | Prétraitement | Paramètres, avant/après, histogrammes, canaux | Après une image valide |
| 4 | Segmentation du membre | Méthode, paramètres, masque, contour, superposition, contrôle qualité | Après le prétraitement |
| 5 | Zone candidate | Méthodes A–D, paramètres HSV et Lab, cartes intermédiaires, comparaison, sélection | Après un membre non INVALIDE (ou corrigé) |
| 6 | Correction manuelle | Choix du masque (membre ou zone), ajout, retrait, suppression de composante, annulation, réinitialisation, import | Après la page 5 |
| 7 | Résultats | Synthèse visuelle et numérique, statut, exports | Après la page 5 |
| 8 | Historique et tableau de bord | Liste des analyses, statistiques descriptives, graphiques, export CSV, vidage | Toujours |
| 9 | Documentation | Méthodologie, fonctionnement, limites, guide | Toujours |

---

## 7. Exigences de sécurité et de confidentialité (résumé)

Détaillées dans `04_specifications_non_fonctionnelles.md` (ENF-30 à ENF-41). En résumé : exécution locale uniquement, aucun appel réseau sortant, serveur lié à `localhost`, télémétrie Streamlit désactivée, aucune persistance par défaut, suppression des métadonnées EXIF, nom de fichier non conservé, identifiant d'analyse aléatoire, limites de taille et de dimensions.

---

## 8. Hors périmètre fonctionnel (rappel)

Diagnostic, sévérité, PASI/BSA, surface en cm², gestion de patients, comptes utilisateurs, stockage en base de données, comparaison longitudinale, apprentissage automatique entraîné, traitement vidéo.
