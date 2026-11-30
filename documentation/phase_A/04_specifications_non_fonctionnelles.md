# 04 — Cahier des spécifications non fonctionnelles

> Chaque exigence **ENF-xx** est associée à une **méthode de vérification**. Les valeurs de performance sont des **cibles** : elles seront mesurées par `scripts/benchmark.py` en Phase F, puis publiées telles quelles, même si elles ne sont pas atteintes.

---

## 1. Utilisabilité

| ID | Exigence | Vérification |
|---|---|---|
| ENF-01 | Avec les paramètres par défaut, aller de l'import au résultat en **≤ 6 actions** (import → suivant ×4 → résultats) | Parcours chronométré |
| ENF-02 | Interface entièrement en **français**, vocabulaire contrôlé (« zone candidate », jamais « psoriasis détecté » ni « diagnostic ») | Relecture et test de recherche de termes interdits dans `ui/` |
| ENF-03 | Messages d'erreur indiquant la **cause** et l'**action suggérée** | Revue des messages de chaque exception métier |
| ENF-04 | Bulle d'aide (`help=`) sur chaque paramètre, avec unité et effet attendu | Revue de l'interface |
| ENF-05 | Progression visible : chaque étape porte un badge (fait / à vérifier / invalide / à faire) | Revue de l'interface |
| ENF-06 | Mise en page lisible à partir de 1280 px de large, utilisable sur un écran d'ordinateur portable ; empilement des colonnes sur un écran étroit | Test manuel à 1280 px et 1920 px |

## 2. Performance

Machine de référence : ordinateur portable récent, 4 cœurs, 8 Go de RAM, **sans GPU**. Image de 12 MP ramenée à 1024 px.

| ID | Étape | Cible |
|---|---|---|
| ENF-07 | Décodage + validation + redimensionnement | < 1,0 s |
| ENF-08 | Prétraitement (médian ou bilatéral) | < 0,5 s |
| ENF-09 | Segmentation du membre M3 (GrabCut sur une image réduite à 512 px) | < 3,0 s |
| ENF-10 | Segmentation de la zone, une méthode | < 1,5 s |
| ENF-11 | Comparaison des 4 méthodes | < 5,0 s |
| ENF-12 | Recalcul après une correction manuelle | < 0,5 s |
| ENF-13 | Génération du PDF | < 3,0 s |
| ENF-14 | Pic de mémoire du processus | < 1,5 Go |
| ENF-15 | Aucun recalcul inutile : résultats mis en cache selon (identifiant d'image, empreinte des paramètres) | Test : une interaction sans changement de paramètre ne relance pas la segmentation |

## 3. Fiabilité et robustesse

| ID | Exigence | Vérification |
|---|---|---|
| ENF-16 | Aucune exception non gérée n'atteint l'utilisateur : toutes sont converties en message d'erreur affiché dans l'interface | Tests d'intégration sur des entrées invalides ; AppTest Streamlit |
| ENF-17 | Les fonctions de calcul rejettent les entrées incohérentes (dimensions, types, masques vides) par des exceptions métier typées | Tests unitaires |
| ENF-18 | L'interface reste fonctionnelle si le composant de dessin n'est pas disponible (repli automatique) | Test avec le composant désinstallé |

## 4. Maintenabilité et modularité

| ID | Exigence | Vérification |
|---|---|---|
| ENF-19 | **Le cœur métier `src/` n'importe pas Streamlit** : il reste utilisable dans les scripts et les tests | `tests/test_architecture.py` (analyse des imports) |
| ENF-20 | Code conforme à PEP 8, annotations de type sur toutes les fonctions publiques, docstrings en français | `ruff check` + revue |
| ENF-21 | Fonctions courtes et à responsabilité unique ; aucune variable globale mutable | Revue |
| ENF-22 | Paramètres centralisés (`config.py` + modèles Pydantic) ; aucune valeur magique dispersée dans le code | Revue et recherche |
| ENF-23 | Ajout d'une nouvelle méthode de segmentation = 1 fonction + 1 entrée dans le registre des méthodes + 1 modèle de paramètres | Démontré dans la documentation technique |

## 5. Reproductibilité

| ID | Exigence | Vérification |
|---|---|---|
| ENF-24 | Résultats **déterministes** à entrée et paramètres identiques : graines fixes pour K-means et GrabCut (`cv2.setRNGSeed`) | Test : 2 exécutions donnent des masques identiques bit à bit |
| ENF-25 | Versions des dépendances **figées** dans `requirements.txt` après un test d'installation réel | Installation propre dans un environnement virtuel neuf |
| ENF-26 | Chaque export contient : version de l'application, versions d'OpenCV, scikit-image et NumPy, paramètres complets (JSON) et empreinte SHA-256 des paramètres | Test d'export |
| ENF-27 | Le banc synthétique est régénérable à l'identique à partir d'une graine | Test |

## 6. Testabilité

| ID | Exigence | Vérification |
|---|---|---|
| ENF-28 | Couverture de tests ≥ **80 %** sur `src/` | `pytest --cov=src` |
| ENF-29 | Tests exécutables hors interface, sans fichier externe : les fixtures sont générées par `src/synthetic.py` | `pytest` sur une installation neuve |

## 7. Confidentialité

| ID | Exigence | Vérification |
|---|---|---|
| ENF-30 | Exécution **100 % locale** ; aucun appel réseau sortant ; aucune API externe | Revue du code : aucune bibliothèque HTTP dans `src/` ni `ui/` |
| ENF-31 | Serveur Streamlit lié à `localhost` uniquement (`server.address = "localhost"`), non exposé sur le réseau local | `.streamlit/config.toml` |
| ENF-32 | **Télémétrie Streamlit désactivée** (`browser.gatherUsageStats = false`) | `.streamlit/config.toml` |
| ENF-33 | **Aucun stockage permanent par défaut** : images, masques et historique restent en mémoire de session ; seuls les exports explicites écrivent des fichiers (téléchargement par le navigateur) | Revue : aucune écriture disque dans `ui/` hors cache Streamlit |
| ENF-34 | Suppression des **métadonnées EXIF** (GPS, date, appareil) dès le chargement ; exports sans métadonnées | Test : l'image exportée n'a pas d'EXIF |
| ENF-35 | Le **nom du fichier d'origine n'est jamais conservé** (il peut contenir un nom de patient) ; identifiant aléatoire `ANA-YYYYMMDD-xxxxxx` | Test d'export |
| ENF-36 | Les journaux (logs) ne contiennent ni pixels, ni nom de fichier, ni chemin utilisateur | Revue |

## 8. Sécurité

| ID | Exigence | Vérification |
|---|---|---|
| ENF-37 | Taille de téléversement limitée (`server.maxUploadSize`) **et** vérifiée côté application | Test |
| ENF-38 | Protection contre les bombes de décompression (`PIL.Image.MAX_IMAGE_PIXELS` ; interception de `DecompressionBombError` et de l'avertissement associé) | Test avec un en-tête annonçant des dimensions énormes |
| ENF-39 | Type de fichier déterminé par décodage, et non par l'extension | Test (EF-02) |
| ENF-40 | Masques importés validés : dimensions, binarisation, taille | Test |
| ENF-41 | Aucune exécution de code dynamique (`eval`, `pickle` de données non fiables) | Revue |

## 9. Portabilité et installation

| ID | Exigence | Vérification |
|---|---|---|
| ENF-42 | Cible **Windows 10/11, Python 3.11** (installé sur le poste et appelé via `py -3.11`) | Installation réelle en Phase B |
| ENF-43 | Chemins manipulés exclusivement avec `pathlib` ; aucun chemin absolu dans le code | Revue |
| ENF-44 | Scripts `.bat` : installation (création de l'environnement virtuel et des dépendances), lancement, tests | Exécution réelle |
| ENF-45 | `opencv-python-headless` (sans interface Qt) pour éviter les conflits d'interface graphique et alléger l'installation | `requirements.txt` |
| ENF-46 | Fonctionne aussi sous Linux et macOS (non prioritaire, non garanti) | — |

## 10. Éthique et communication des résultats

| ID | Exigence | Vérification |
|---|---|---|
| ENF-47 | Avertissement « usage expérimental, pas de diagnostic » **sur chaque page** et **dans chaque export** (PDF, CSV via une colonne `avertissement`, JSON via le champ `disclaimer`) | Tests d'export |
| ENF-48 | Pas de couleur « alarme » ni de formulation de gravité associée à P ; le tableau de bord est présenté comme purement descriptif | Revue |
| ENF-49 | Les limites sont affichées sur la page Résultats, et pas seulement dans la documentation | Revue |

## 11. Accessibilité visuelle

| ID | Exigence | Vérification |
|---|---|---|
| ENF-50 | Superpositions en **palette adaptée aux daltoniens** (inspirée d'Okabe–Ito) : contour du membre en **bleu** `#0072B2`, zone candidate en **jaune** `#F0E442` avec un contour sombre (contraste maximal sur une peau rouge ou rosée). Couleurs configurables | Revue visuelle |
| ENF-51 | Contraste du texte conforme à WCAG AA (≥ 4,5:1) | Contrôle des couleurs du thème |
| ENF-52 | L'information n'est jamais portée par la couleur seule : chaque statut a une icône **et** un libellé | Revue |

## 12. Documentation et licences

| ID | Exigence | Vérification |
|---|---|---|
| ENF-53 | README, documentation technique, guide utilisateur, guide d'installation Windows, méthodologie, limites, protocole de validation | Présence et cohérence avec le code (Phase H) |
| ENF-54 | Toutes les dépendances sont **open source et gratuites** ; leurs licences sont listées | Tableau ci-dessous |

| Dépendance | Licence (à confirmer à l'installation) |
|---|---|
| Streamlit | Apache 2.0 |
| OpenCV (opencv-python-headless) | Apache 2.0 (OpenCV ≥ 4.5) ; paquet sous licence MIT |
| NumPy, SciPy, scikit-image, pandas | BSD |
| Matplotlib | Licence de type PSF (compatible BSD) |
| Pillow | MIT-CMU (HPND) |
| Pydantic | MIT |
| fpdf2 | LGPL-3.0 (utilisée comme bibliothèque, sans modification) |
| streamlit-drawable-canvas / streamlit-image-coordinates | MIT |
| pytest, pytest-cov, ruff, python-pptx | MIT |

## 13. Volumétrie

| ID | Exigence |
|---|---|
| ENF-55 | Une image analysée à la fois ; historique limité à **50 analyses** par session (les plus anciennes sont retirées, avec un avertissement) ; miniatures de 256 px dans l'historique |
