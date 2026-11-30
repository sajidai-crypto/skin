# 01 — Note de cadrage

> **Projet** : Estimation automatique du pourcentage de surface d'une zone cutanée visuellement anormale (lésion psoriasique candidate) par rapport à la surface visible d'un membre, à partir d'une photographie.
> **Nature** : projet académique, expérimental et pédagogique.
> **Statut du document** : proposition — Phase A, soumise à validation.

> ⚠️ **Avertissement** — L'application n'établit aucun diagnostic. Elle détecte des régions *visuellement candidates* selon des critères colorimétriques et texturaux expérimentaux. Ses résultats ne remplacent en aucun cas l'évaluation d'un professionnel de santé.

---

## 1. Contexte

### 1.1 Le psoriasis : caractéristiques visuelles générales

Le psoriasis est une maladie inflammatoire chronique de la peau. Sa forme la plus fréquente, le **psoriasis en plaques**, se présente classiquement sous la forme de :

| Caractéristique visuelle | Traduction possible en traitement d'image |
|---|---|
| Plaques **érythémateuses** (rouges à rosées) | Augmentation de la composante rouge-vert **a\*** (espace Lab), teinte dans la plage rouge (HSV) |
| **Squames** blanchâtres à argentées en surface | Luminance **L\*** élevée, **chroma C\*** faible, **texture** locale irrégulière |
| Bords généralement **bien délimités** | Transition nette → favorable aux méthodes de seuillage et de morphologie |
| Localisations fréquentes : coudes, genoux, cuir chevelu, région lombaire | Membres souvent photographiés en gros plan, partiellement dans le cadre |

Cette description reste volontairement générale. Plusieurs facteurs modifient fortement l'apparence des lésions :

- **Phototype** : sur les peaux foncées, l'érythème est moins visible ; les plaques peuvent paraître violacées, brunes ou grisâtres. Une hyperpigmentation post-inflammatoire est possible. Une segmentation fondée sur la seule « rougeur » est donc **biaisée selon la couleur de peau**.
- **Autres formes cliniques** (en gouttes, inversé dans les plis, pustuleux…) : leur aspect visuel est différent (lésions petites et nombreuses, peu squameuses, brillantes…). **Elles ne sont pas ciblées** par ce projet.
- **Traitements topiques, grattage, cicatrisation** : ils modifient la couleur et la texture.

Les scores cliniques de référence, comme le **PASI** (*Psoriasis Area and Severity Index*) ou la **BSA** (*Body Surface Area*), comprennent une estimation de la surface atteinte, généralement réalisée visuellement par le clinicien. Cette estimation visuelle est connue pour être subjective. C'est ce qui motive l'étude de méthodes **automatiques, reproductibles et explicables**, sans que ce projet ne prétende reproduire ni remplacer ces scores.

### 1.2 Difficultés de segmentation

| Difficulté | Effet sur la segmentation | Stratégie d'atténuation prévue |
|---|---|---|
| **Variations de couleur de peau** | Les seuils fixes (HSV, YCrCb) échouent sur certains phototypes ; le contraste lésion/peau varie | Seuils **adaptatifs relatifs à la peau du sujet** (médiane et MAD robustes dans le membre) ; méthodes non supervisées (K-means) |
| **Variations de luminosité** | Décalage global de L\* et de V ; saturation des couleurs | Travail en Lab (luminance séparée de la chrominance) ; z-scores relatifs ; indicateurs d'exposition |
| **Ombres** | Zones sombres prises pour des lésions ou exclues du membre | Filtre « sombre sans rougeur » par composante ; GrabCut pour le membre |
| **Reflets spéculaires** | Pixels blancs saturés confondus avec des squames | Détection spéculaire (V très élevé, S très faible, texture lisse), puis exclusion |
| **Arrière-plans complexes** | Fuite du masque du membre vers le fond (bois, tissus couleur chair) | Modèle de fond estimé sur la bordure, GrabCut, rectangle d'intérêt optionnel, correction manuelle |
| **Qualité d'image** (flou, bruit, compression JPEG) | Contours imprécis, faux positifs texturaux | Débruitage configurable ; indicateur de netteté ; filtrage par taille |
| **Limites des méthodes classiques** | Pas de notion sémantique de « lésion » ; aucune généralisation garantie | Plusieurs méthodes comparées, contrôle qualité, correction manuelle, validation expérimentale |

---

## 2. Problématique

> *Dans quelle mesure des méthodes classiques de traitement d'image (espaces colorimétriques, seuillage adaptatif, texture, morphologie mathématique, graph-cut), exécutées localement et sans apprentissage profond, permettent-elles d'estimer de manière reproductible et explicable le pourcentage de la surface visible d'un membre occupé par des régions cutanées visuellement candidates, et quelles en sont les limites ?*

---

## 3. Objectifs

### 3.1 Objectif général

Concevoir, développer, tester et documenter une application locale qui, à partir d'une photographie, produit :

1. un masque du membre ;
2. un masque de la zone candidate ;
3. le pourcentage **P = A_zone / A_membre × 100**, accompagné d'un statut de qualité et de la traçabilité complète des paramètres.

### 3.2 Objectifs spécifiques

| ID | Objectif spécifique | Indicateur de réussite |
|---|---|---|
| OS1 | Importer et valider des images de manière robuste | 100 % des cas invalides des tests rejetés avec un message explicite |
| OS2 | Segmenter automatiquement le membre (≥ 2 méthodes) | Masque produit et contrôlé ; Dice mesuré sur le banc synthétique |
| OS3 | Segmenter automatiquement la zone candidate (≥ 3 méthodes comparables) | Comparaison visuelle et numérique des méthodes dans l'interface |
| OS4 | Permettre la correction manuelle des masques | Ajout, retrait, annulation et réinitialisation fonctionnels ; recalcul immédiat |
| OS5 | Calculer P de manière contrôlée et traçable | Tests unitaires exacts ; intervalle de sensibilité affiché |
| OS6 | Exporter les résultats (PNG, CSV, JSON, PDF) sans donnée identifiante | Exports générés, testés, sans EXIF ni nom de fichier |
| OS7 | Fournir un protocole de validation scientifique | Protocole et scripts d'évaluation livrés ; aucun résultat inventé |
| OS8 | Documenter (README, technique, utilisateur, installation, article IMRAD, présentation) | Livrables complets et cohérents avec le code |

---

## 4. Périmètre

| Inclus ✅ | Exclu ❌ |
|---|---|
| Images 2D couleur (JPG, JPEG, PNG) | Vidéo, imagerie 3D, dermoscopie dédiée |
| Une région anatomique principale par image (membre ou segment de membre) | Corps entier, plusieurs membres à comparer dans une même image |
| Pourcentage de la **surface visible projetée** du membre | Surface corporelle totale (BSA), score PASI, sévérité (érythème, induration, desquamation) |
| Surface en **pixels** et en **pourcentage** | Surface physique en **cm²** (étudiée, non implémentée — voir doc 06 §6) |
| Méthodes classiques, explicables, sur CPU | Apprentissage profond (présenté en perspective) |
| Psoriasis en plaques comme cas d'étude | Autres dermatoses, autres formes de psoriasis, diagnostic différentiel |
| Historique de session en mémoire | Base de données patients, stockage permanent, suivi longitudinal clinique |
| Usage local (Windows 10/11) | Déploiement cloud, multi-utilisateurs, API externe |

---

## 5. Définitions

| Terme | Définition dans ce projet |
|---|---|
| **Membre** (*M*) | Région anatomique visible servant de référence au calcul. Elle peut être un membre entier ou un segment (avant-bras, genou…). Le masque inclut les zones lésées. |
| **Zone candidate** (*L*) | Ensemble des pixels du membre que l'algorithme juge visuellement anormaux selon des critères expérimentaux. **Ce n'est pas une lésion confirmée.** |
| **A_membre**, **A_zone** | Nombre de pixels de *M* et de *L ∩ M* à la résolution de travail |
| **P** | Pourcentage de surface candidate : P = A_zone / A_membre × 100 |
| **Masque automatique / corrigé / final** | Respectivement : sortie de l'algorithme, résultat après édition manuelle, masque effectivement utilisé pour le calcul |
| **Statut de qualité** | VALIDE, À VÉRIFIER ou INVALIDE, avec la liste des motifs |

---

## 6. Hypothèses de travail

- **H1** — L'image montre une région anatomique principale, nettement visible et occupant une part significative du cadre (au moins environ 5 %).
- **H2** — Les zones candidates d'intérêt sont situées sur cette région.
- **H3** — L'éclairage est raisonnablement homogène, sans flash direct dominant.
- **H4** — L'image est suffisamment nette et peu compressée.
- **H5** — Aucun pansement, maquillage, tatouage étendu ni marqueur coloré ne recouvre la peau (sinon, faux positifs attendus).
- **H6** — Le membre est approximativement vu de face. Le pourcentage porte sur la **projection 2D** et non sur la surface réelle courbe.

Chaque hypothèse non respectée est soit détectée par le contrôle qualité, soit documentée comme limite.

---

## 7. Utilisateurs et parties prenantes

| Profil | Rôle | Usage |
|---|---|---|
| **Expérimentateur** (étudiant, chercheur) | Utilisateur principal | Analyse des images, réglage des paramètres, comparaison des méthodes, export |
| **Annotateur** | Producteur de masques de référence | Annotation hors application (ou import de masques) pour la validation |
| **Enseignant / jury / relecteur** | Évaluateur | Démonstration, lecture du rapport et de la documentation |

**Non-utilisateurs explicites** : patients (auto-évaluation) et cliniciens à des fins de décision médicale.

---

## 8. Livrables et phasage

| Phase | Contenu | Livrables principaux |
|---|---|---|
| **A** | Analyse, spécifications, architecture | Ce dossier `documentation/phase_A/` |
| **B** | Initialisation | Arborescence, `requirements*.txt`, `config.py`, `.streamlit/config.toml`, scripts `.bat`, README initial, vérification des dépendances |
| **C** | Modules de traitement | `src/*` (import → calcul → visualisation) + tests associés |
| **D** | Interface | `app.py`, `ui/*` (9 pages, tableau de bord) |
| **E** | Correction et exports | Correction manuelle, PNG, CSV, JSON, PDF |
| **F** | Tests | Tests unitaires et d'intégration, banc synthétique, benchmark de performance |
| **G** | Documentation | Documentation technique, guide utilisateur, guide d'installation, article LaTeX IMRAD, présentation `.pptx`, script vidéo |
| **H** | Finalisation | Revue de cohérence, checklist de validation finale |

---

## 9. Risques et mesures

| ID | Risque | Prob. | Impact | Mesure |
|---|---|---|---|---|
| R1 | Composant de dessin Streamlit (`streamlit-drawable-canvas`) incompatible avec les versions récentes de Streamlit | ~~Élevée~~ Faible | Moyen | **Phase B** : version 0.13.0 compatible avec Streamlit 1.67 (test de fumée réussi). Solutions de repli conservées (suppression de composantes, formes paramétriques, import de masque PNG) — voir doc 05 §6 |
| R2 | Absence d'images réelles **annotées** et dont la licence est vérifiée | Élevée | Élevé (validation) | **Phase B** : le jeu Kaggle fourni est un jeu de classification **sans masques**, d'origine DermNet (filigrane, droits à vérifier) → annotation manuelle d'un sous-ensemble, banc **synthétique** pour vérifier l'implémentation, aucune image du jeu dans les livrables publiés ; **aucun résultat inventé** |
| R3 | Seuils non généralisables (phototype, éclairage) | Élevée | Élevé | Seuils adaptatifs relatifs ; plusieurs méthodes ; paramètres exposés ; limites documentées |
| R4 | Échec de la segmentation du membre sur fond complexe | Moyenne | Élevé | GrabCut hybride, rectangle d'intérêt, contrôle qualité bloquant, correction manuelle |
| R5 | Mauvaise interprétation des résultats comme diagnostic | Moyenne | Élevé | Vocabulaire contrôlé (« zone candidate »), avertissement sur chaque page et chaque export |
| R6 | Fuite de données (images de santé) | Faible | Élevé | Exécution 100 % locale, écoute sur `localhost`, télémétrie Streamlit désactivée, suppression EXIF, aucun stockage par défaut |
| R7 | Lenteur (GrabCut, filtres de texture) | Moyenne | Faible | Résolution de travail limitée, GrabCut sur image réduite, cache Streamlit |
| R8 | Dépassement de la limite de 12 pages du rapport | Moyenne | Faible | Gabarit LaTeX à budget de pages défini par section |

---

## 10. Cadre éthique et réglementaire

- **Dispositif médical** : un logiciel destiné au diagnostic ou au suivi thérapeutique peut relever de la réglementation des dispositifs médicaux (p. ex. règlement (UE) 2017/745 dans l'Union européenne). L'application est **explicitement destinée à un usage expérimental, pédagogique et de recherche**, sans finalité médicale, ce qui est rappelé dans l'interface et dans les exports.
- **Données de santé** : les photographies cutanées sont des données sensibles. Leur utilisation suppose un **consentement** et le respect de la réglementation applicable (p. ex. RGPD dans l'UE ou législation nationale équivalente). L'application n'enregistre rien de manière permanente par défaut, supprime les métadonnées EXIF (GPS, date, appareil) et **n'enregistre pas le nom du fichier d'origine**, qui peut contenir un nom de patient.
- **Jeux de données publics** : n'utiliser que des images dont la licence autorise l'usage prévu. Les conditions de chaque source (licence, citation, restrictions commerciales, interdiction de redistribution) doivent être vérifiées **avant** tout téléchargement.
- **Équité** : la dépendance des méthodes colorimétriques au phototype est un **biais connu**. Elle sera explicitement analysée (stratification par teinte de peau dans le protocole de validation) et non masquée.
