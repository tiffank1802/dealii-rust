# Plan d’implémentation de deal.II en Rust

Pour l’analyse détaillée des 26 modules amont et leurs sous-chantiers, voir [le plan par module](docs/PLAN_MODULES_DEALII.md) et [l’inventaire des en-têtes](docs/INVENTAIRE_ENTETES_DEALII.md).

## 1. Objectif et positionnement

Construire progressivement une bibliothèque Rust de simulation par éléments finis, inspirée des concepts et des tutoriels de [deal.II](https://www.dealii.org/), avec une API idiomatique, testable et performante. **La parité avec deal.II est un objectif de long terme, pas la définition de la première version.** Une réimplémentation complète implique notamment de nombreuses familles d’éléments, la 3D, le raffinement adaptatif, les problèmes multiphysiques, les solveurs et le calcul distribué.

Le dépôt contient une crate unique (`65` fichiers `src/*.rs`, `56` exemples `examples/*.rs`, `70` suites d’intégration `tests/*.rs` au `2026-11-28` sur `feat/dealii-reimplementation`) sans dépendance Cargo externe, sous `#![forbid(unsafe_code)]`, MSRV 1.70 (edition 2018) et implémentations originales (ADR-0002). Le [README](README.md) et le [rapport d’avancement](docs/RAPPORT_AVANCEMENT.md) décrivent le périmètre réellement implémenté (**562 tests passés, 0 échec, 0 ignoré** sur **71 suites** via `cargo test --offline`) ; les étapes ci-dessous restent la feuille de route pour les volets encore ouverts (parallélisme, MPI, interopérabilité étendue). Le commit `e2e8734` avait précédemment passé la CI GitHub distante Rust stable et 1.70.

### Principes

- Livrer d’abord un **parcours complet et vérifiable**, puis étendre les abstractions à partir de cas réels.
- Séparer géométrie, topologie, discrétisation et algèbre ; préserver l’accès aux données de bas niveau.
- Viser une API Rust sûre et documentée ; n’introduire `unsafe` que si nécessaire, avec invariants et tests explicites.
- Ne pas promettre une compatibilité binaire ou une traduction classe pour classe de l’API C++.
- Évaluer les dépendances sur leurs fonctionnalités réelles, licences, maintenance et contraintes natives avant de les adopter. Les noms de crates ci-dessous sont des **candidats**, pas des choix validés.

## 2. Premier objectif livré : Poisson 2D

Résoudre sur le carré unité le problème scalaire stationnaire

```text
−Δu = f dans Ω = (0, 1)²,  u = 0 sur ∂Ω.
```

Périmètre précis du premier parcours : maillage triangulaire structuré conforme, éléments de Lagrange **P1** continus, mapping affine, quadrature sur triangle, assemblage séquentiel en COO puis CSR, conditions de Dirichlet homogènes, résolution par gradient conjugué (CG), export VTK et exemple exécutable. P1 désigne ici les polynômes affines sur triangle ; pour les quadrilatères, l’élément bilinéaire correspondant sera **Q1**, traité plus tard.

### Critères d’acceptation du MVP

1. `cargo test` et `cargo run --example poisson_2d` réussissent sur un environnement Rust stable documenté, sans dépendance native obligatoire.
2. Le programme construit son maillage, assemble le système, impose les conditions aux limites, résout et écrit un résultat visualisable ; il signale les erreurs au lieu de retourner silencieusement un résultat invalide.
3. Avec la solution manufacturée `u = sin(πx) sin(πy)` et `f = 2π²u`, les erreurs L2 et semi-norme H1 diminuent sous raffinement uniforme. Un test de convergence vérifie des pentes proches de 2 en L2 et de 1 en H1 sur une série de maillages suffisamment fins, avec des tolérances documentées et une quadrature assez précise pour l’intégration de `f` et des erreurs.
4. Les tests couvrent la géométrie, les fonctions de forme, la quadrature, les DoFs partagés, l’assemblage, les conditions aux limites et le solveur, y compris des entrées invalides.
5. La formulation, les hypothèses, les commandes, les critères d’arrêt du solveur et les limites de l’exemple sont documentés.

## 3. Architecture cible, à faire évoluer

Commencer par **une seule crate bibliothèque** organisée en modules ; extraire des crates du workspace seulement lorsque leurs frontières, besoins de versionnement et dépendances sont stabilisés. La relation entre modules n’est pas une simple chaîne : par exemple l’assemblage utilise à la fois le maillage, les DoFs, les éléments, la quadrature et l’algèbre.

| Module | Responsabilités implémentées / initiales | Extensions ultérieures |
| --- | --- | --- |
| `base` | Points/vecteurs géométriques, identifiants typés, erreurs et conventions numériques | Dimensions génériques et utilitaires supplémentaires |
| `grid` / `hex` / `spatial` | Sommets, triangles, quadrilatères, tétraèdres, hexaèdres, frontières, raffinement uniforme/local et indexation spatiale `Bvh2`/`Bvh3` + `ParticleHandler2d` | Import 3D, parallélisme distribué et équilibrage avancé |
| `quadrature` | Règles sur triangle, carré, tétraèdre et hexaèdre (Gauss-Legendre, Gauss-Lobatto, Duffy) | Règles spécialisées supplémentaires |
| `fe` / `quad` / `tetra` / `high_order` / `mapping_q*` | P1/Q1, ordre supérieur $Q_p$/$P_p$, mappings isoparamétriques courbes `MappingQ`/`MappingQ3d` (`Manifold2d`/`Manifold3d`) | Autres variétés et géométries CAO |
| `fe_system*` / `dg*` / `raviart_thomas*` / `nedelec*` | Élasticité vectorielle 2D/3D, Galerkine discontinu `FE_DGQ`/SIPG 2D/3D, $H(\mathrm{div})$ `RT0-DG0` et $H(\mathrm{curl})$ `ND0` 2D/3D (complexe de de Rham `Q1 → ND0 → RT0 → DG0`) | Ordre supérieur $H(\mathrm{div})$/$H(\mathrm{curl})$ et simplexes |
| `dofs` / `constraints` / `hp` / `hp_hex` | Numérotation globale, contraintes affines, espaces variables `hp` 2D/3D | Couplage `h + p` et `hp` sur simplexes |
| `lac` / `block_lac` / `direct_solver` / `multigrid*` / `eigensolver` / `matrix_free*` | COO/CSR, `BlockCsrMatrix`, CG/BiCGStab/GMRES/Schur, RCM + `SkylineCholesky` + `lu_solve`, multigrille géométrique 2D/3D, Lanczos/Wilkinson, opérateurs *matrix-free* 2D/3D | Parallélisme multi-thread, MPI et backends externes optionnels |
| `integrators` / `elliptic*` / `stokes*` / `algorithms` / `time_stepping` / `optimization` | Diffusion-réaction 2D/3D, Stokes Taylor–Hood `Q2-Q1` 2D/3D, Newton–Raphson + $\theta$-schémas, RK4/SDIRK2/BDF2/Newmark-beta, AD `Dual` + BFGS | Navier-Stokes complet et formulations multiphysiques |
| `numerics` / `field*` / `solution_transfer` / `estimator` | Assemblage, conditions aux limites, projection L², `SolutionTransfer` 2D/3D accéléré par BVH, estimateurs résiduels | Pilotage automatique `h` vs `p` |
| `io` (`vtk` / `vtu` / `gmsh`) | Export VTK Legacy (`.vtk`), export VTK XML `.vtu` `UnstructuredGrid` (4 familles + quadratiques) et import limité Gmsh MSH 4.1/2.2 ASCII | Gmsh 3D, binaire et autres formats |

Les contrats initiaux doivent distinguer coordonnées de référence et coordonnées physiques, et expliciter l’ordre local des sommets, l’orientation et le type de cellule. Les identifiants `CellId`, `VertexId` et `DofId` encapsulent des indices ; leur validité et leur durée de vie après modification du maillage doivent être documentées. Utiliser des itérateurs empruntés sûrs plutôt que des pointeurs internes exposés.

Ne pas figer dès le départ des traits universels `Mesh`, `Mapping` et `FiniteElement` : commencer par des types concrets, puis extraire des traits réduits lorsque deux implémentations ou un besoin d’extension les justifient. De même, commencer explicitement en 2D ; étudier ensuite `const DIM: usize`, éventuellement avec une dimension d’espace distincte, sans imposer une généralisation qui compliquerait le MVP.

### Contrats numériques importants

- Triangle de référence, orientation et convention du Jacobien fixés et testés. Rejeter les cellules dégénérées et les connectivités invalides ; définir si les triangles d’orientation inversée sont réordonnés ou rejetés, et tester ce choix.
- Transformer les gradients par `J⁻ᵀ` et les mesures par `|det J|` ; contrôler les matrices singulières ou mal conditionnées selon une politique documentée.
- Additionner les doublons COO de manière définie lors de la compression CSR ; vérifier bornes, dimensions et cohérence de la matrice.
- Pour préserver la symétrie nécessaire à CG, éliminer les Dirichlet en modifiant **à la fois lignes, colonnes et second membre** ; tester aussi des valeurs non homogènes avant de les annoncer comme prises en charge.
- CG exige une matrice symétrique définie positive : documenter cette précondition, fixer tolérance relative/absolue et nombre maximal d’itérations, et renvoyer convergence, résidu, nombre d’itérations ou une erreur explicite en cas de rupture/non-convergence.
- Les contraintes affines algébriques locales expriment `x = C y + g` et condensent `CᵀAC y = Cᵀ(b − Ag)` ; les cycles sont détectés et les dépendances développées. La détection des hanging nodes couvre désormais plusieurs niveaux pour les triangles P1 issus d’un parent conforme ; les autres types de cellules et le raffinement `hp` restent hors MVP.

## 4. Jalons et ordre de réalisation

Chaque jalon doit inclure code, documentation, tests et exemple pertinent ; il n’est terminé que lorsque ses critères sont satisfaits. Les estimations calendaires dépendront de l’équipe et des résultats des prototypes.

### J0 — Initialiser le projet

- Créer la crate Cargo, organiser les modules, définir la version minimale de Rust prise en charge (MSRV) et les commandes locales.
- Configurer CI pour `cargo fmt --check`, `cargo clippy` et `cargo test` ; ajouter rustdoc et une politique de contribution.
- Déclarer `MIT OR Apache-2.0` dans le manifeste Cargo, conformément au choix du projet ; vérifier séparément les licences des sources d’inspiration et des dépendances. Ne pas copier du code ou des tables sans vérifier les conditions applicables.
- **Terminé si** une crate minimale compile sur la MSRV choisie et Rust stable, et que les contrôles CI passent.

### J1 — Géométrie et maillage triangulaire 2D

- Définir points, identifiants et cellules ; construire un maillage structuré du carré unité par subdivision en triangles.
- Identifier les arêtes de frontière et les sommets associés. Valider indices, absence de cellules dégénérées et convention d’orientation ; fournir des erreurs utiles.
- Tester le nombre de sommets/cellules, la couverture et l’aire totale, les frontières, ainsi que des maillages invalides.
- **Terminé si** la génération et les itérateurs sont documentés et vérifiés sur plusieurs tailles, y compris les cas limites.

### J2 — Quadrature, P1 et mapping

- Définir le triangle de référence, les trois fonctions de forme P1 et leurs gradients ; implémenter le mapping affine et la transformation des gradients.
- Fournir au moins une règle de quadrature triangulaire de degré connu, puis des règles suffisamment précises pour le membre droit et le calcul d’erreurs de l’exemple.
- Tester partition de l’unité, propriété nodale, somme nulle des gradients, intégration de monômes jusqu’au degré annoncé, aire et transformation des gradients.
- **Terminé si** les résultats de référence et les cas de géométrie invalide passent les tests unitaires.

### J3 — DoFs, algèbre et assemblage

- Numéroter les DoFs P1 par sommet, exposer les indices locaux et les DoFs de frontière ; vérifier le partage entre cellules voisines.
- Implémenter ou intégrer un stockage COO → CSR et le produit matrice-vecteur ; tester doublons, lignes vides, bornes et dimensions.
- Assembler localement puis globalement la rigidité et le second membre de Poisson ; imposer Dirichlet en préservant la symétrie.
- Tester une matrice locale connue, les propriétés globales attendues et l’élimination avec valeur de frontière non nulle.
- **Terminé si** les matrices et vecteurs d’un petit maillage sont comparés à des valeurs de référence et si les invariants sont vérifiés.

### J4 — Solveur et exemple complet

- Ajouter CG et des diagnostics explicites ; tester une petite matrice SPD connue, la non-convergence, les dimensions incompatibles et les ruptures numériques.
- Ajouter `examples/poisson_2d.rs`, calcul des erreurs, export VTK et documentation des commandes.
- **Terminé si** tous les critères du MVP de la section 2 sont satisfaits en CI.

### J5 — Robustesse et interopérabilité

**Partiellement livré :** les exemples `poisson_mixed` et `poisson_neumann` sont implémentés, l’export moderne VTK XML `.vtu` (`vtu::UnstructuredGrid` pour les 4 familles et cellules quadratiques) est livré, et trois comparaisons indépendantes contre deal.II `9.9.0-pre` ont été exécutées (`dealii_q1`, `dealii_hex_q2`, `dealii_elasticity_2d`). L’extension de l’import Gmsh (3D, binaire) reste à faire.

- Ajouter Dirichlet non homogène à l’exemple et, séparément, des conditions de Neumann ; documenter les conditions de compatibilité et le noyau du cas Neumann pur.
- Import Gmsh 4.1 et 2.2 ASCII limité implémenté sans dépendance ; étudier les autres variantes et crates existantes (dont `mshio`) avant extension. Tester les allers-retours là où ils sont possibles.
- Comparer sur des cas identiques les matrices, solutions et erreurs avec un code de référence deal.II ; consigner versions, maillages, tolérances et commandes.
- **Terminé si** des exemples reproductibles et des tests de non-régression couvrent les cas annoncés.

### J6 — Maillages et éléments supplémentaires

**Livré pour le périmètre cœur 2D/3D (extensions Gmsh 3D/Navier-Stokes restantes) :** Q1 quadrilatère 2D, P1 tétraédrique 3D et Q1 hexaédrique 3D (`hex`, `elliptic_hex`), géométries courbes isoparamétriques `MappingQ`/`MappingQ3d` (`mapping_q`, `mapping_q_3d` avec `Manifold2d`/`Manifold3d`), élasticité vectorielle 2D/3D $Q_p$ (`fe_system`, `fe_system_3d`), Galerkine discontinu `FE_DGQ` + SIPG 2D/3D (`dg`, `dg_hex`), Stokes Taylor–Hood `Q2-Q1` 2D/3D (`stokes`, `stokes_3d`), Darcy/Poisson mixte $H(\mathrm{div})$ `RT0-DG0` 2D/3D (`raviart_thomas`, `raviart_thomas_3d`), Maxwell $H(\mathrm{curl})$ `ND0` 2D/3D (`nedelec`, `nedelec_3d`) complétant le complexe de de Rham `Q1 → ND0 → RT0 → DG0`, solveurs non linéaires/temporels (`algorithms`, `time_stepping` : RK4, SDIRK2, BDF2, Newmark-beta), AD `Dual` + BFGS (`optimization`) et index spatial `Bvh2`/`Bvh3` + `ParticleHandler2d` (`spatial`).

- Ajouter Q1 sur quadrilatères, puis tétraèdres P1 et hexaèdres Q1 en 3D ; traiter explicitement l’ordre local, les orientations, les faces et les mappings non affines/courbes lorsque nécessaires.
- Généraliser les interfaces seulement après identification des points communs et des différences ; conserver les tests de Poisson 2D.
- **Terminé si** chaque type de cellule possède ses tests géométriques, de quadrature et de convergence, et un exemple de bout en bout.

### J7 — Adaptativité et éléments d’ordre supérieur

**Livré pour l’adaptation `h` multi-familles, l’ordre supérieur et `hp` sur `QuadMesh`/`HexMesh` :** raffinement global conforme pour les quatre familles, marquage de Dörfler, red-green P1 triangulaire et pile de niveaux, chemin multiniveau P1 triangulaire avec déraffinement sélectif, voies additives non conformes pour quadrilatères Q1 ([RFC-0003](docs/rfcs/0003-q1-nonconforming-topology/README.md) / [ADR-0006](docs/adr/0006-q1-nonconforming-topology.md) et [RFC-0004](docs/rfcs/0004-nonconforming-error-estimator-q1/README.md) / [ADR-0007](docs/adr/0007-nonconforming-error-estimator-q1.md)), tétraèdres P1 3D ([RFC-0005](docs/rfcs/0005-tetra-nonconforming-topology/README.md) / [ADR-0008](docs/adr/0008-tetra-nonconforming-topology.md) et [RFC-0006](docs/rfcs/0006-tetra-nonconforming-error-estimator/README.md) / [ADR-0009](docs/adr/0009-tetra-nonconforming-error-estimator.md)) et hexaèdres Q1 3D ([RFC-0007](docs/rfcs/0007-hex-q1-nonconforming-topology/README.md) / [ADR-0010](docs/adr/0010-hex-q1-nonconforming-topology.md) et [RFC-0008](docs/rfcs/0008-hex-q1-nonconforming-error-estimator/README.md) / [ADR-0011](docs/adr/0011-hex-q1-nonconforming-error-estimator.md)). Les éléments d’ordre supérieur (`high_order`), `hp`/`hp_hex` et le transfert de solution `solution_transfer::SolutionTransfer` 2D/3D accéléré par BVH sont également livrés.

- **Hexaèdres Q1 3D (RFC-0007 / ADR-0010 et RFC-0008 / ADR-0011) :** la fondation conforme (plan 007), la topologie non conforme avec contraintes pendantes à deux/quatre maîtres, centre de cellule libre et résolution Poisson contrainte (plan 008), ainsi que l’estimateur résiduel hexaédrique Q1 `estimator::poisson_dirichlet_nonconforming_hex` et sa boucle adaptative ([RFC-0008](docs/rfcs/0008-hex-q1-nonconforming-error-estimator/README.md) / [ADR-0011](docs/adr/0011-hex-q1-nonconforming-error-estimator.md)) sont désormais livrés.
- Étendre l’adaptation `hp` aux simplexes (2D/3D), le pilotage automatique `h` vs `p` et le couplage `h + p` sur maillages non conformes.
- **Terminé si** des tests de convergence et de continuité sur maillages non conformes passent, et si un exemple adaptatif est reproductible. `hp` exige des critères supplémentaires propres à chaque famille d’éléments.

### J8 — Performance et distribution

**Avancée majeure séquentielle (parallélisme et distribution à faire) :** un banc séquentiel mesure les étapes Poisson ([BENCHMARK_POISSON](docs/BENCHMARK_POISSON.md)) ; la suite séquentielle inclut désormais `multigrid` (2D), `multigrid_3d` (3D sur `HexMesh`), `matrix_free` et `matrix_free_hex` (évaluation 2D/3D $Q_p$ par factorisation de somme avec gains ~9x–15x vs CSR dans `examples/benchmark_matrix_free.rs`), `block_lac` (`BlockCsrMatrix`, GMRES préconditionné à droite, préconditionneur de Schur), `direct_solver` (RCM, `SkylineCholesky`, `lu_solve`) et `eigensolver` (Wilkinson, Lanczos réorthogonalisé, solveur généralisé et shift-invert).

- Mesurer également la mémoire réelle/maximale des processus sur des cas décrits.
- Prototyper l’assemblage parallèle par contributions locales puis réduction maîtrisée ; tester absence de courses et accord numérique avec la version séquentielle. La réduction flottante n’est pas nécessairement bit à bit reproductible : documenter la politique choisie.
- Évaluer solveurs externes et MPI (partitionnement, données fantômes, communication et I/O distribuées), sans rendre ces dépendances obligatoires pour le parcours de base.
- **Terminé si** des benchmarks reproductibles démontrent les gains, et que les tests de correction séquentiels/parallèles et les limites des backends sont documentés.

## 5. Dépendances : décisions à prendre

| Besoin | Candidats / décision | Vérifications avant adoption |
| --- | --- | --- |
| Algèbre creuse | Crate Rust telle que `faer`, ou implémentation minimale pour le MVP | Formats, assemblage, solveurs effectivement disponibles, performance, MSRV et licence |
| Solveurs directs | Par exemple `russell_sparse` et ses backends natifs, en option | Disponibilité réelle des backends, installation, plateformes, licence et coûts de build |
| Parallélisme | `rayon`, après profilage | Stratégie de réduction, reproductibilité et surcoût sur petits maillages |
| I/O | `mshio`, `vtkio`, ou export limité maison | Versions et variantes des formats, maintenance, erreurs et tests d’interopérabilité |
| Références architecturales | `fenris`, deal.II et autres projets FEM Rust | API et état actuels, compatibilité des licences ; inspiration plutôt que dépendance automatique |

Ne pas ajouter toutes ces dépendances à J0 : réaliser un prototype ciblé, noter la décision et son coût, puis encapsuler les backends derrière une interface seulement lorsque cela simplifie réellement l’usage. Les solveurs natifs et MPI doivent être optionnels et documenter leurs prérequis système.

## 6. Stratégie de validation continue

- **Unitaires** : invariants de chaque couche, cas limites, erreurs de dimension, géométries dégénérées et matrices connues.
- **Intégration** : petits maillages et problèmes manufacturés, avec convergence en norme L2 et semi-norme H1 ; quadrature et tolérances adaptées à la quantité mesurée.
- **Référence croisée** : cas équivalents exécutés avec deal.II, sans exiger son installation pour les tests courants ; enregistrer la provenance des valeurs de référence.
- **Régression** : `fmt`, `clippy`, tests, exemples et documentation en CI ; élargir progressivement aux plateformes et à la MSRV annoncées.
- **Performance** : benchmarks séparés des tests de correction, avec tailles de problèmes, matériel, compilateur et critères de comparaison publiés.

## 7. Risques et décisions ouvertes

1. **Portée** : la parité deal.II est pluriannuelle et dépend des moyens. Prioriser les besoins applicatifs après le MVP plutôt que promettre toutes les fonctionnalités.
2. **Topologie et adaptativité** : orientations, voisinage, identifiants et contraintes deviennent difficiles en 3D et sur maillages non conformes. Prototyper sur des cas minimaux avant de figer l’API.
3. **Qualité numérique** : mauvais Jacobien, quadrature insuffisante ou conditions aux limites incorrectes peuvent produire une solution plausible mais fausse. Multiplier tests analytiques et comparaisons indépendantes.
4. **Dépendances natives** : elles compliquent installation et portabilité. Garder un chemin de base sans dépendance native obligatoire.
5. **Abstractions prématurées** : la généricité dimensionnelle et les traits peuvent contraindre les évolutions. Les introduire sur la base d’au moins deux cas concrets.
6. **Licence et gouvernance** : appliquer la licence choisie `MIT OR Apache-2.0`, définir les règles de contribution et vérifier les licences de deal.II, des exemples et de toutes les dépendances avant toute réutilisation.

## 8. Prochaines tâches concrètes

1. Étendre les comparaisons deal.II au-delà des 3 protocoles déjà validés (`dealii_q1`, `dealii_hex_q2`, `dealii_elasticity_2d`) vers les nouveaux modules (Stokes, `H(div)`/`H(curl)`, multigrille, *matrix-free*).
2. Étendre progressivement l’interopérabilité au-delà du sous-ensemble Gmsh actuel (3D, binaire) et poursuivre la validation `.vtu` avec des outils externes.
3. Compléter l’adaptation `hp` sur simplexes 2D/3D, le pilotage automatique `h` vs `p` et le couplage `h + p` sur maillages non conformes, maintenant que `high_order`, `hp`, `hp_hex`, `solution_transfer` et les voies non conformes P1/Q1/Tet/Hex ([RFC-0007](docs/rfcs/0007-hex-q1-nonconforming-topology/README.md) / [ADR-0010](docs/adr/0010-hex-q1-nonconforming-topology.md) et [RFC-0008](docs/rfcs/0008-hex-q1-nonconforming-error-estimator/README.md) / [ADR-0011](docs/adr/0011-hex-q1-nonconforming-error-estimator.md)) sont livrés.
4. Mesurer l’empreinte mémoire réelle/maximale et évaluer parallélisme multi-thread, MPI et backends optionnels au-delà des solveurs et préconditionneurs séquentiels déjà livrés (`multigrid`, `multigrid_3d`, `matrix_free`, `matrix_free_hex`, `block_lac`, `direct_solver`, `eigensolver`).

Voir le [rapport d’avancement](docs/RAPPORT_AVANCEMENT.md) pour le bilan et les validations de l’état courant.
