# dealii-rust

Bibliothèque d’éléments finis en Rust inspirée de deal.II (implémentations originales selon ADR-0002, sans dépendance Cargo externe, `#![forbid(unsafe_code)]`, MSRV 1.70 / edition 2018). **Le projet reste expérimental et séquentiel** : à côté des premiers parcours P1/Q1 détaillés ci-dessous, il couvre désormais l’ordre supérieur/$hp$, l’élasticité, Stokes, Darcy (`H(div)`), Maxwell (`H(curl)`), le Galerkine discontinu, le multigrille géométrique 2D/3D, les opérateurs *matrix-free* et les géométries courbes, sans viser encore la parité complète avec deal.II.

## Premier exemple

Le programme résout `−Δu = 2π² sin(πx) sin(πy)` sur le carré unité, avec `u = 0` au bord et `u = sin(πx) sin(πy)` comme solution de référence. Il utilise des triangles conformes P1, une quadrature de degré 5, une matrice creuse CSR et le gradient conjugué.

```sh
cargo test
cargo run --example poisson_2d -- 16
```

L’argument facultatif est le nombre de subdivisions par côté (16 par défaut). L’exemple écrit `poisson_2d.vtk` dans le répertoire courant, au format VTK Legacy ASCII, visualisable par exemple avec ParaView. Il affiche le nombre d’itérations, le résidu et les erreurs L2 et en semi-norme H1. Les fichiers générés ne sont pas versionnés.

`lac::conjugate_gradient` démarre à zéro et utilise par défaut `max(1e-12, 1e-10 × ||b||)` comme seuil de norme du résidu, avec 10 000 itérations au maximum. La matrice doit être symétrique définie positive ; une rupture ou une non-convergence est signalée par une erreur. Le résidu annoncé est recalculé à partir de `b − Ax`. `lac::conjugate_gradient_with_initial_guess` accepte un vecteur initial fini sans le modifier ; le seuil reste fondé sur `||b||`, et non sur le résidu initial. Une estimation déjà convergée retourne zéro itération, y compris avec un budget nul. Une bonne estimation peut réduire les itérations sans le garantir. Pour un système après élimination de Dirichlet, initialiser les entrées contraintes aux valeurs prescrites ; la fonction ne le fait pas automatiquement. Les plages numériques extrêmes peuvent entraîner une rupture due aux produits scalaires non représentables.

## Gradient conjugué préconditionné par Jacobi

```sh
cargo run --example poisson_jacobi -- 16
```

`lac::JacobiPreconditioner::new` extrait la diagonale d’une matrice CSR carrée et exige des entrées diagonales finies strictement positives. `conjugate_gradient_jacobi` résout depuis zéro ; `conjugate_gradient_jacobi_with_initial_guess` accepte aussi une estimation initiale. Le préconditionneur applique `M⁻¹r` avec `M = diag(A)`, mais le critère d’arrêt et le résidu annoncé restent basés sur la norme **non préconditionnée** `||b − Ax||` et le seuil `max(tol_abs, tol_rel × ||b||)`.

Construire Jacobi **après** l’élimination de Dirichlet, et le reconstruire si la matrice, les contraintes ou le maillage changent : il conserve une copie de l’ancienne diagonale. Une diagonale positive ne démontre pas que la matrice est symétrique définie positive, précondition requise par CG. Un produit scalaire ou un résultat de préconditionnement non représentable, une rupture ou la non-convergence produit une erreur. Aucun gain de convergence n’est garanti.

L’exemple compare les deux solveurs sur une diffusion triangulaire P1 à deux matériaux, sans solution analytique, et écrit `poisson_jacobi.vtk`. Pour `n=16`, une exécution locale a donné 325 itérations sans préconditionnement et 45 avec Jacobi, avec des solutions numériquement proches ; ces chiffres dépendent du problème et ne constituent pas un benchmark général.

## Poisson sur quadrilatères Q1

```sh
cargo run --example poisson_q1 -- 16
```

Ce second parcours résout le même problème manufacturé sur un maillage de quadrilatères Q1, et écrit `poisson_q1.vtk` (VTK Legacy ASCII, cellules de type quadrilatère). `quad::QuadMesh` et `quad::BilinearMap` sont séparés de l’API triangulaire ; les IDs de sommets et cellules ne doivent pas être échangés entre maillages. Chaque cellule est ordonnée dans le sens antihoraire selon les sommets de référence `(0,0), (1,0), (1,1), (0,1)`. Le mapping isoparamétrique est bilinéaire et le Jacobien est évalué à chaque point. Les quadrilatères non convexes, inversés ou dégénérés sont rejetés ; le déterminant aux quatre coins doit dépasser `64 ε` fois le carré de la plus grande arête. Les intersections, recouvrements et nœuds pendants entre cellules ne sont pas détectés : le maillage fourni doit être conforme.

L’assemblage et les erreurs utilisent la règle de Gauss tensorisée 3×3, exacte sur le carré de référence jusqu’au degré 5 **dans chaque coordonnée**. Pour un mapping non affine, l’intégrande de rigidité est généralement rationnel et l’intégration est approchée. Les tests comprennent un patch affine sur maillage déformé, des matrices analytiques et la convergence sur grilles régulières et déformées. Le parcours Q1 couvre Poisson avec Dirichlet, conditions mixtes ou Neumann pur ; les API triangulaires d’import Gmsh, de raffinement et d’indicateurs ne s’appliquent pas aux quadrilatères, qui disposent d’un raffinement uniforme séparé. Une voie additive distincte de raffinement local non conforme Q1 est décrite dans [RFC-0003](docs/rfcs/0003-q1-nonconforming-topology/README.md) / [ADR-0006](docs/adr/0006-q1-nonconforming-topology.md) : contraintes de nœuds pendants à deux maîtres, prolongement et assemblage Q1. Un indicateur résiduel pour ces cellules actives est désormais fourni par `estimator::poisson_dirichlet_nonconforming_q1` ([RFC-0004](docs/rfcs/0004-nonconforming-error-estimator-q1/README.md) / [ADR-0007](docs/adr/0007-nonconforming-error-estimator-q1.md)), sur vecteur reconstruit, avec diffusion scalaire unitaire et Dirichlet homogène. C’est un indicateur, non une borne garantie : pas de géométrie courbe, d’équilibrage 2:1 entre voisins, de 3D ni d’estimateur d’erreur de déraffinement. Les tétraèdres 3D disposent d’un parcours séparé, décrit ci-dessous.

### Conditions mixtes sur quadrilatères Q1

```sh
cargo run --example poisson_q1_mixed -- 16
```

L’exemple résout `−Δu = −4` avec `u = 1 + x + x² + 2y + y²`, Dirichlet sur `x = 0` et `g = ∂u/∂n` ailleurs. Il écrit `poisson_q1_mixed.vtk` ; la sélection par coordonnées est propre au carré structuré. `QuadMesh::boundary_edge_geometry` fournit les arêtes dirigées selon la cellule et leur normale sortante. `quad::interpolate_boundary` construit les contraintes nodales, et `quad::assemble_neumann` calcule `∫g φᵢ ds` à ajouter au second membre **avant** l’élimination de Dirichlet. Les arêtes Q1 bilinéaires sont droites et les traces des fonctions de forme sont linéaires ; la quadrature Gauss de degré 5 est exacte pour les flux polynomiaux de degré ≤ 4, à l’arrondi près. Les IDs invalides ou répétés et les valeurs non finies sont rejetés.

L’assemblage du flux ne résout pas à lui seul Neumann pur : la matrice a un noyau constant et requiert compatibilité et normalisation. Utiliser `neumann_quad::solve` pour ce cas ; ne pas appliquer directement CG au système singulier.

### Neumann pur sur quadrilatères Q1

```sh
cargo run --example poisson_q1_neumann -- 16
```

L’exemple utilise `−Δu = −4`, `g = 2(x nₓ + y nᵧ)` et la solution de moyenne nulle `u = x² + y² − 2/3` sur le carré unité. Il écrit `poisson_q1_neumann.vtk`. `neumann_quad::solve` vérifie, sur chaque composante du graphe des degrés de liberté, la compatibilité **assemblée** `|∑bᵢ| ≤ tol_abs + tol_rel ∑|bᵢ|` (défauts `1e-12` et `1e-10`). Il rejette les charges incompatibles sans projection ; la quadrature peut influencer ce contrôle.

Le solveur ancre temporairement un sommet par composante, résout par CG puis retranche la moyenne intégrale Q1. Les poids `∫φᵢ` sont calculés avec la quadrature 3×3 : sur un quadrilatère bilinéaire non affine, ils ne sont en général pas égaux, contrairement à une moyenne nodale. La règle intègre ces poids exactement à l’arrondi près. Le rapport indique l’aire, l’ancre, le déséquilibre et les résidus du système ancré et du système original ; ils peuvent différer si un déséquilibre est accepté dans la tolérance. Ce solveur traite uniquement le Laplacien scalaire unitaire avec Neumann sur tout le bord d’un maillage conforme, sans coefficients variables ni réaction.

### Diffusion anisotrope et réaction Q1

```sh
cargo run --example elliptic_q1_mixed -- 16
```

`elliptic_quad::assemble` assemble `∫(∇φᵢ · A∇φⱼ + c φᵢφⱼ)` et `∫f φᵢ` pour `−div(A∇u) + cu = f`, avec des fonctions de coefficient recevant l’ID de cellule et le point physique. L’exemple reprend le problème mixte anisotrope variable du parcours triangulaire et écrit `elliptic_q1_mixed.vtk`. Pour Neumann, `quad::assemble_neumann` doit recevoir le flux **conormal** `g = n · A∇u`, à ajouter au second membre avant l’élimination de Dirichlet.

Le tenseur symétrique `DiffusionTensor` doit être défini positif, `c` non négatif et la source finie aux points de quadrature 3×3 ; cela ne garantit ni ces propriétés entre les points, ni coercivité globale ou bon conditionnement. Pour un mapping non affine, le terme de diffusion est généralement rationnel et son intégration approchée. Le système n’est pas toujours défini positif : pour `c = 0` et Neumann sur tout le bord, son noyau comporte les constantes par composante. `neumann_quad::solve` reste réservé au Laplacien unitaire ; pour une diffusion anisotrope sans réaction, utiliser `neumann_quad::solve_diffusion`. Une réaction positive peut supprimer le noyau.

## Poisson P1 sur tétraèdres 3D

```sh
cargo run --example poisson_3d -- 8
```

Cet exemple résout `−Δu = 3π²u` sur le cube unité avec Dirichlet homogène et `u = sin(πx)sin(πy)sin(πz)`. `tetra::TetMesh::unit_cube` découpe chaque cube en six tétraèdres conformes ; `tetra::assemble_poisson` assemble le système P1 et `tetra::write_vtk` écrit `poisson_3d.vtk` (cellules VTK de type tétraèdre). L’API est distincte des maillages 2D ; les IDs sont propres à chaque maillage.

Les tétraèdres utilisent les sommets de référence `(0,0,0), (1,0,0), (0,1,0), (0,0,1)` et un mapping affine d’orientation positive. Un déterminant inférieur ou égal à `64 ε` fois le cube de la longueur de la plus grande arête est rejeté. Les faces partagées doivent avoir des orientations opposées ; les faces de frontière sont orientées vers l’extérieur et leurs normales et aires sont accessibles. Comme pour les maillages 2D, les intersections, recouvrements et nœuds pendants ne sont pas détectés : la conformité géométrique reste une précondition.

La source et les erreurs utilisent une quadrature Gauss-Duffy à 64 points, exacte pour les polynômes de degré total ≤ 5 sur le tétraèdre de référence, à l’arrondi près. Les tests vérifient les monômes, la matrice locale analytique, les normales, un patch affine et la convergence L2/H1. Le parcours 3D couvre Poisson, l’assemblage diffusion-réaction scalaire et le raffinement uniforme ; l’import Gmsh 3D n’est pas implémenté.

### Conditions mixtes sur tétraèdres

```sh
cargo run --example poisson_3d_mixed -- 8
```

L’exemple utilise `u = 1 + x + x² + 2y + y² + 3z + z²`, avec Dirichlet sur `x = 0` et le flux sortant `g = ∂u/∂n` sur les autres faces. La sélection par coordonnées est propre au cube structuré ; il n’y a pas encore de marqueurs Gmsh 3D. `tetra::interpolate_boundary` déduplique les sommets des faces de Dirichlet ; `tetra::assemble_neumann` intègre `∫g φᵢ dS` sur des `BoundaryFaceId` uniques, avec une quadrature triangulaire de degré 5. Le vecteur obtenu doit être ajouté à la charge volumique **avant** l’élimination de Dirichlet. Les IDs invalides ou répétés et les données non finies sont rejetés.

L’assemblage de charge seul ne résout pas le cas Neumann pur : la matrice de diffusion possède un noyau constant par composante et exige compatibilité et normalisation. Utiliser `neumann3d::solve` pour ce cas ; ne pas appliquer directement CG sur la matrice singulière.

### Diffusion anisotrope et réaction sur tétraèdres

```sh
cargo run --example elliptic_3d_mixed -- 8
```

`elliptic_tetra::assemble` assemble `−div(A∇u) + cu = f` sur des tétraèdres P1, avec des coefficients recevant l’ID de cellule propre au maillage et le point physique. Le tenseur `DiffusionTensor3` est symétrique par construction. L’exemple utilise une diffusion anisotrope variable, une réaction et des conditions mixtes ; il écrit `elliptic_3d_mixed.vtk`. Pour les faces de Neumann, fournir à `tetra::assemble_neumann` le flux **conormal** `g = n · A∇u`, à ajouter au second membre avant l’élimination de Dirichlet.

Le tenseur doit être défini positif, `c` non négatif et la source finie aux points de quadrature ; ces vérifications ne garantissent pas ces propriétés entre les points, l’ellipticité uniforme, la coercivité globale ou un bon conditionnement. Le test de positivité utilise une mise à l’échelle diagonale, mais reste sensible aux arrondis près de la singularité. La quadrature tétraédrique de degré 5 intègre exactement à l’arrondi près les coefficients polynomiaux de degré total ≤ 5 pour `A`, ≤ 3 pour `c` et ≤ 4 pour `f` dans ces formes P1.

Avec réaction nulle et Neumann partout, le noyau contient les constantes par composante : l’assemblage seul ne résout pas ce système singulier. `neumann3d::solve` reste réservé au Laplacien unitaire ; pour une diffusion anisotrope sans réaction, utiliser `neumann3d::solve_diffusion`. Une réaction positive peut supprimer le noyau, sans garantie générale de coercivité.

### Neumann pur 3D

```sh
cargo run --example poisson_3d_neumann -- 8
```

Cet exemple résout `−Δu = −6`, avec `g = 2(x nₓ + y nᵧ + z n_z)` et la solution de moyenne nulle `u = x² + y² + z² − 1`. `neumann3d::solve` vérifie la compatibilité **discrète** séparément pour chaque composante du graphe P1 : `|∑bᵢ| ≤ tol_abs + tol_rel ∑|bᵢ|`, avec les mêmes options et défauts (`1e-12`, `1e-10`) que `neumann::solve` en 2D. Il rejette une charge incompatible sans la projeter, fixe temporairement un sommet par composante, puis retire sa moyenne intégrale FEM, calculée à partir des volumes des tétraèdres. Le rapport fournit le volume, l’ancre, le déséquilibre et les résidus du système fixé et du système original. Si une incompatibilité est acceptée dans la tolérance, ces deux résidus peuvent différer. La compatibilité est évaluée après quadrature et non sur les données continues exactes.

Le solveur couvre uniquement le Laplacien scalaire avec Neumann sur tout le bord d’un maillage conforme. Les coefficients variables et les termes de réaction ne sont pas pris en charge.

## Conditions aux limites mixtes

```sh
cargo run --example poisson_mixed -- 16
```

Cet exemple résout `−Δu = −4` avec `u = 1 + x + x² + 2y + y²` sur le carré unité : Dirichlet non homogène à gauche et flux de Neumann `g = ∂u/∂n` sur les trois autres côtés. Il écrit `poisson_mixed.vtk` et affiche les erreurs intégrées. Le choix des côtés par coordonnées est propre au maillage structuré de l’exemple ; l’exemple Gmsh ci-dessous utilise plutôt des groupes physiques importés.

L’API `numerics::assemble_neumann` prend des `BoundaryEdgeId` de ce maillage et une fonction de flux recevant la position et la normale **sortante**. Elle retourne le vecteur `∫g v ds` à ajouter au second membre volumique **avant** l’élimination de Dirichlet. Des arêtes répétées ou invalides et un flux non fini sont rejetés.

### Neumann pur

```sh
cargo run --example poisson_neumann -- 16
```

Cet exemple résout `−Δu = −4` avec `∂u/∂n = 2x nₓ + 2y nᵧ`. La solution de référence, de moyenne nulle, est `u = x² + y² − 2/3`. Il écrit `poisson_neumann.vtk` et affiche les erreurs et les diagnostics du solveur.

Un problème de Neumann pur a un noyau constant et exige la compatibilité `∫Ω f + ∫∂Ω g = 0` sur chaque composante connexe. La fonction `neumann::solve` vérifie séparément chaque composante du graphe des DoFs : `|∑bᵢ| ≤ tol_abs + tol_rel ∑|bᵢ|`. Les tolérances par défaut sont `1e-12` et `1e-10`. Le test porte sur le **second membre assemblé** et inclut donc l’erreur de quadrature ; des données non compatibles sont rejetées.

Pour résoudre, on fixe temporairement un DoF par composante, puis on retire la **moyenne intégrale FEM** de chaque composante. Aucune projection du second membre n’est effectuée. Si une petite incompatibilité est admise par la tolérance, le résidu du système original peut dépasser celui du système fixé : les deux sont rapportés. Le CG ordinaire ne doit pas être appliqué directement à la matrice singulière.

## Diffusion anisotrope et réaction

```sh
cargo run --example elliptic_mixed -- 16
```

Cet exemple résout `−div(A∇u) + cu = f` sur le carré unité avec `A = [[2+x, 0,5], [0,5, 3+y]]`, `c = 1+x+y` et la solution manufacturée `u = 1+x+x²+2y+y²`. Il impose Dirichlet à gauche et un flux conormal sur les trois autres côtés, et écrit `elliptic_mixed.vtk`.

`integrators::diffusion_reaction_p1` calcule une matrice et un vecteur locaux ; `elliptic::assemble` les assemble en CSR sans imposer de conditions aux limites. Ses fonctions de coefficients reçoivent l’ID de cellule et le point physique : il est donc possible d’utiliser des matériaux constants par cellule à partir des groupes physiques Gmsh. Le tenseur `DiffusionTensor` est symétrique par construction. Il doit être défini positif, la réaction doit être non négative et la source finie ; ces propriétés sont contrôlées **uniquement aux points de quadrature**, pas entre eux. L’utilisateur doit garantir l’ellipticité uniforme et les hypothèses du problème continu. Des coefficients très mal conditionnés ou des plages numériques extrêmes peuvent rendre le système peu fiable même après ces contrôles.

La quadrature triangulaire de degré 5 intègre exactement, à l’arrondi près, un tenseur polynomial de degré ≤ 5, une réaction de degré ≤ 3 et une source de degré ≤ 4 dans ces formes P1 ; pour les autres données, elle introduit une erreur de quadrature. Ajouter `∫g v` au second membre avec `numerics::assemble_neumann`, où **`g = n · A∇u`** est le flux conormal sortant, puis imposer Dirichlet si nécessaire. L’assemblage ne garantit pas que le système soit défini positif : avec `c = 0` et Neumann partout, il existe un noyau constant par composante. `neumann::solve` reste réservé au Laplacien unitaire ; pour la diffusion anisotrope sans réaction, utiliser `neumann::solve_diffusion`. Une réaction positive peut supprimer le noyau. L’indicateur `estimator::poisson_dirichlet` reste lui aussi réservé au Laplacien unitaire sans réaction.

### Neumann pur avec diffusion anisotrope

```sh
cargo run --example elliptic_3d_neumann -- 8
```

`neumann::solve_diffusion`, `neumann_quad::solve_diffusion` et `neumann3d::solve_diffusion` résolvent `−div(A∇u) = f` avec Neumann sur tout le bord et **sans réaction**. Le tenseur et la source reçoivent l’ID de cellule et le point physique ; le flux fourni séparément est le flux **conormal sortant** `g = n · A∇u`, non la simple dérivée normale. La fonction de flux ne reçoit ni ID de face ni ID de cellule : pour des matériaux discontinus, l’appelant doit fournir le flux adéquat à partir des informations dont il dispose. Les données d’interface doivent être cohérentes avec la formulation faible ; aucun saut imposé n’est assemblé automatiquement.

Comme pour Poisson, la compatibilité est vérifiée sur le second membre assemblé pour chaque composante, sans projection, puis une ancre temporaire et la moyenne intégrale FEM fixent la constante. Les rapports incluent les résidus du système ancré et du système original. Les tenseurs sont contrôlés uniquement aux points de quadrature ; l’utilisateur garantit la conformité du maillage, l’ellipticité et un conditionnement adaptés. L’exemple 3D écrit `elliptic_3d_neumann.vtk` et utilise la solution de moyenne nulle `u = x² + y² + z² − 1`.

## Import Gmsh et résolution sur maillage étiqueté

```sh
cargo run --example poisson_gmsh
# Ou : cargo run --example poisson_gmsh -- chemin/maillage41.msh
# MSH 2.2 : cargo run --example poisson_gmsh -- --msh22 chemin/maillage22.msh
```

L’exemple lit `tests/fixtures/square41.msh` par défaut, résout un problème mixte de solution `1 + x + 2y`, et écrit `poisson_gmsh.vtk`. Il exige le groupe physique de courbe 40 pour Dirichlet et les groupes 10, 20 ou 30 pour Neumann ; toutes les arêtes extérieures doivent appartenir à exactement un type de condition.

L’API `gmsh::read`/`gmsh::parse` (MSH 4.1) ou `gmsh::read_msh22`/`gmsh::parse_msh22` (MSH 2.2) retourne un `ImportedMesh` contenant un `Mesh2` et des métadonnées séparées, consultables par `VertexId`, `CellId` et `BoundaryEdgeId` du maillage importé. Les tags de nœuds et d’éléments triangle/ligne d’origine sont conservés ; les groupes physiques peuvent être multiples par entité en MSH 4.1 ; la variante MSH 2.2 prise en charge ne conserve qu’un tag physique par élément. `cells_with_tag`, `boundary_edges_with_tag` et `boundary_vertices_with_tag` permettent de sélectionner les régions. Les noms optionnels sont indexés par dimension et tag. Une arête sans groupe peut être absente du fichier ou présente sans groupe : `boundary_element_tag` distingue les deux.

**Sous-ensemble MSH 4.1 strict :** MSH 4.1 ASCII, taille de données 8, sections `MeshFormat`, `Entities`, `Nodes`, `Elements` obligatoires, `PhysicalNames` optionnelle ; coordonnées planes `z = 0`, nœuds non paramétriques, éléments point (15), segment linéaire (1) et triangle linéaire (2) uniquement. Les triangles doivent être orientés positivement. Chaque segment doit être une arête extérieure ; les interfaces internes ne sont pas prises en charge. Les points physiques sont associés aux nœuds classés sur l’entité ponctuelle. Un maillage peut omettre des segments de bord, mais ces arêtes seront alors sans marqueurs. Les sections supplémentaires (notamment partitions, périodicité et données), le binaire, les quadrangles, les éléments d’ordre supérieur et la 3D sont rejetés. Les tags de point-élément et les identifiants géométriques ne sont pas exposés. Les contrôles géométriques restent ceux de `Mesh2` : le lecteur ne prouve pas la conformité globale ni l’absence d’intersections. Les fichiers sont lus intégralement en mémoire ; ne pas les traiter comme une interface durcie pour des entrées non fiables.

**Sous-ensemble MSH 2.2 strict :** utiliser les fonctions `_msh22`, sans détection automatique. Le format attendu est `2.2 0 8` ASCII, avec sections `MeshFormat`, `Nodes`, `Elements` obligatoires et `PhysicalNames` optionnelle. Seuls les points, lignes et triangles linéaires dans le plan `z=0` sont acceptés ; orientation des triangles et arêtes de bord suivent les mêmes règles que ci-dessus. Chaque élément a zéro, un ou deux tags : le premier est le tag physique unique (0 signifie aucun), le second l’entité géométrique non conservée. Les partitions, tags supplémentaires, autres sections, éléments, interfaces internes et fichiers binaires sont rejetés. Les éléments de point affectent leur tag physique au sommet. Les IDs de nœuds et d’éléments triangle/ligne sont conservés ; les IDs d’éléments point et les entités géométriques ne sont pas exposés. Comme pour 4.1, aucune preuve de conformité globale n’est fournie et le fichier est entièrement lu en mémoire.

Un fichier 2.2 produit par `meshio` 5.3.5 est testé dans `tests/fixtures/meshio_square22.msh` ; `scripts/make_meshio_gmsh22_fixture.py` permet de le régénérer avec les dépendances Python optionnelles.

## Interpolation, projection et évaluation P1

```sh
cargo run --example field_tools
```

Le module `field` travaille sur des champs scalaires P1 continus : `interpolate` échantillonne une fonction aux sommets ; `interpolate_boundary` produit les contraintes de Dirichlet sur des arêtes sélectionnées en dédupliquant les sommets communs. `mass_matrix` assemble la matrice de masse consistante et `projection_system` le système `M u = b`, avec `Mᵢⱼ = ∫φᵢφⱼ` et `bᵢ = ∫fφᵢ`. `project_l2` résout ce système par CG **sans condition de bord** ; pour une projection contrainte, appliquer `with_dirichlet` au système avant résolution. La quadrature du second membre est de degré 5 : elle intègre exactement `fφᵢ` lorsque `f` est polynomiale de degré ≤ 4, à l’arrondi près. Pour d’autres fonctions, la projection est approximée par cette quadrature. Les tolérances CG, en particulier la tolérance absolue, doivent être adaptées à l’échelle des données ; la non-convergence est signalée.

`locate` et `evaluate` recherchent un point par parcours linéaire des cellules. Une tolérance barycentrique explicite, sans dimension, autorise de petits dépassements ; un point réellement contenu numériquement est préféré à un point accepté par tolérance. Sinon la première cellule compatible est choisie. Les poids ne sont pas bornés : une correspondance par tolérance **extrapole** légèrement, elle ne projette pas sur le bord. Un point hors domaine retourne `None` ; les données non finies et débordements détectés retournent une erreur. La classification des points de bord dépend des arrondis et de la qualité géométrique ; l’API suppose un maillage conforme sans recouvrement, comme le reste de `Mesh2`. Elle ne fournit ni index spatial ni évaluation de gradient sur les interfaces.

### Interpolation, projection L² et évaluation Q1

```sh
cargo run --example quad_field_tools -- 8
```

`quad_field::interpolate` échantillonne un champ aux sommets de `QuadMesh` ; `quad_field::mass_matrix` assemble la matrice de masse consistante `Mᵢⱼ = ∫φᵢφⱼ`. `projection_system` construit `M u = b`, avec `bᵢ = ∫fφᵢ`, et `project_l2` résout ce système par CG sans contrainte de bord. Pour une projection contrainte, obtenir le système, utiliser `quad::interpolate_boundary` puis `with_dirichlet` avant la résolution. L’exemple compare interpolation et projection d’un champ quadratique, évalue le champ, démontre la prolongation Q1 et écrit `quad_field_projection.vtk`.

La quadrature Gauss 3×3 intègre les entrées de masse Q1 sur un mapping bilinéaire exactement à l’arrondi près. Pour la charge, elle est exacte pour une fonction polynomiale physique de degré total ≤ 3 sur un quadrilatère bilinéaire, ou ≤ 4 si le mapping est affine ; sinon la projection utilise une quadrature approchée. La matrice est définie positive en arithmétique exacte pour un maillage conforme non recouvrant dont tous les sommets sont utilisés, mais le conditionnement numérique n’est pas garanti. Adapter les tolérances CG à l’échelle du champ. `quad_field::locate` et `quad_field::evaluate` recherchent un point physique par parcours linéaire des quadrilatères ; le mapping bilinéaire est inversé par dichotomie bornée. La tolérance est sans dimension et multipliée par la longueur de la plus grande arête de chaque cellule. La première cellule contenant numériquement le point est préférée à toute correspondance par tolérance. Pour un point extérieur accepté par tolérance, l’évaluation se fait sur le point le plus proche de la frontière de la première cellule admissible : elle **projette**, contrairement à `field::locate` P1 qui peut extrapoler. La cellule choisie n’est pas nécessairement la plus proche parmi toutes les cellules admissibles. Un point hors domaine retourne `None` ; les données non finies et les débordements détectés retournent une erreur. La classification au bord et la précision sur les cellules très minces ou fortement translatées restent sensibles aux arrondis ; aucun index spatial ni calcul de gradient à l’interface n’est fourni.

### Interpolation, projection L² et évaluation P1 tétraédrique

```sh
cargo run --example tetra_field_tools -- 4
```

`tetra_field::interpolate` échantillonne un champ scalaire aux sommets de `TetMesh`. `tetra_field::mass_matrix` assemble la masse consistante P1 (pour un tétraèdre de volume `V`, `V/10` sur la diagonale et `V/20` ailleurs). `projection_system` assemble `M u = b` et `project_l2` le résout par CG sans contrainte. Pour imposer des valeurs, construire le système et appliquer `tetra::interpolate_boundary` puis `with_dirichlet`. Les IDs sont propres au maillage. L’exemple compare interpolation et projection d’un champ quadratique, l’évalue en un point, démontre la prolongation du résultat et écrit `tetra_field_projection.vtk` ; la prolongation n’est pas une nouvelle projection.

La quadrature tétraédrique de degré 5 intègre le second membre exactement à l’arrondi près lorsque la fonction physique est un polynôme de degré total ≤ 4 ; sinon la projection est approchée. La masse est définie positive en arithmétique exacte pour un maillage conforme sans recouvrement et sans sommet inutilisé, mais son conditionnement numérique n’est pas garanti. Adapter les tolérances CG à l’échelle des données. Les données non finies et débordements détectés sont rejetés. `tetra_field::locate` et `evaluate` recherchent un point physique par parcours linéaire des cellules. La tolérance sans dimension s’applique à chaque poids barycentrique ; une cellule contenant numériquement le point est préférée à une correspondance par tolérance. Sinon la première cellule admissible est retenue. Les poids ne sont pas bornés : une correspondance par tolérance **extrapole**, comme pour les triangles P1 et contrairement à la projection sur le bord Q1. Un point hors domaine retourne `None`. La classification près des faces et la précision sur des cellules très minces ou fortement translatées restent sensibles aux arrondis. Aucun index spatial ni calcul de gradient à l’interface n’est fourni.

## Raffinement et indicateur résiduel

```sh
cargo run --example poisson_refinement
```

L’exemple résout successivement le problème Poisson homogène sur quatre niveaux uniformes, utilise le champ prolongé comme estimation initiale après chaque raffinement, puis affiche l’erreur H1 et l’indicateur. `grid::UniformRefinement::new` partage les milieux des arêtes et remplace chaque triangle par quatre triangles conformes. Le nouvel objet expose les relations parent/enfants pour les cellules, ainsi que le parent de chaque arête de frontière. Les anciens sommets conservent leurs indices, mais les IDs de cellules et d’arêtes appartiennent à leur maillage respectif. `prolongate_p1` interpole le champ nodal aux milieux et préserve la fonction P1 par morceaux. Les métadonnées Gmsh ne sont **pas** transférées automatiquement ; les relations parentales permettent de les recopier explicitement.

### Raffinement local conforme P1 triangulaire

```sh
cargo run --example poisson_local_refinement
```

`grid::LocalRefinement::new` raffine les triangles marqués en quatre sous-triangles et subdivise leurs voisins selon les arêtes partagées (red-green), de manière à éviter les nœuds pendants. Les cellules éloignées restent inchangées. `children`, `parent_cell`, `parent_boundary_edge` et `prolongate_p1` fournissent la généalogie d’un niveau et le transfert P1 ; même pour une cellule inchangée, ses IDs appartiennent au nouveau maillage. Les marqueurs ne sont pas propagés automatiquement. Le maillage initial doit être conforme et sans recouvrement ; les raffinements répétés ne garantissent pas une qualité géométrique uniforme. `grid::RefinementHistory` conserve les maillages et transitions successifs ; `coarsen_last` retire **tout le dernier niveau**, pas une sélection de cellules. `restrict_injection` récupère les valeurs sur les sommets du parent et perd les détails aux sommets ajoutés : ce n’est pas une projection L². Chaque niveau reste stocké en mémoire : le coût augmente avec l’historique. Le stockage des champs et des marqueurs reste à la charge de l’appelant ; cette hiérarchie ne construit pas automatiquement les contraintes ni les nœuds pendants.

L’exemple utilise `estimator::mark_bulk` (marquage de Dörfler sur les indicateurs au carré, `θ=0,5`), résout et prolonge la solution, puis illustre le retour d’un niveau avec injection nodale. La diminution observée de l’erreur n’est pas une garantie générale d’adaptativité optimale. Il écrit `poisson_local_refinement.vtk` avec la solution par sommet et l’indicateur par cellule ; `vtk::write_scalar_with_cell_scalar` exporte des scalaires double, pas des métadonnées Gmsh ni des IDs entiers arbitrairement grands. Avec `meshio` et `numpy` optionnels, `python scripts/check_vtk_meshio.py poisson_local_refinement.vtk` vérifie les associations et valeurs finies.

### Multi-level non-conforming refinement with P1 hanging nodes

```sh
cargo run --example poisson_hanging -- 4
```

`grid::NonconformingRefinement::new` subdivise uniquement les triangles marqués d’un **parent triangulaire conforme**. Les arêtes entre cellule marquée et voisine non marquée sont repérées à partir de la connectivité parentale ; leur milieu est un nœud pendant, dont la valeur P1 doit être la moyenne des valeurs aux extrémités. `hanging_nodes` expose ces relations et `hanging_constraints` construit les contraintes affines correspondantes. Les arêtes et sommets extérieurs sont déterminés depuis la frontière du parent : les interfaces grossière/fine ne sont pas traitées comme des frontières.

`assemble_poisson` assemble les termes volumiques P1 de `−Δu=f` sur ce maillage ; ajouter explicitement les valeurs de Dirichlet issues de `interpolate_boundary`, fermer les contraintes, condenser, résoudre puis reconstruire. Les parents des cellules et des arêtes de bord ainsi que la prolongation P1 d’un champ parent sont exposés, sans transfert automatique de marqueurs. Si tous les degrés de liberté sont contraints, reconstruire directement avec un vecteur réduit vide. L’exemple utilise un marquage fixe, pas un indicateur adaptatif, et résout une solution quadratique à Dirichlet non homogène.

Ce type est distinct de `Mesh2` : **ne pas reconstruire un `Mesh2` avec sa connectivité non conforme**, car son algorithme de frontière interpréterait les interfaces comme des arêtes extérieures. Le maillage parent doit être conforme et sans recouvrement, ce qui n’est pas entièrement vérifié. Multi-level refinement and selective coarsening are described below; this one-level example uses fixed marking. Point location, Neumann integration, general elliptic assembly and geometric detection of arbitrary hanging nodes remain out of scope. For the residual indicator on active nonconforming cells, see `estimator::poisson_dirichlet_nonconforming` below ([RFC-0002](docs/rfcs/0002-nonconforming-error-estimator/README.md), [ADR-0005](docs/adr/0005-nonconforming-error-estimator.md)).

### Adaptive multi-level non-conforming Poisson

```sh
cargo run --example poisson_nonconforming_adaptive -- 4
```

`grid::NonconformingMesh` is the additive mesh view for active (leaf) cells,
parent provenance, split edges, hanging nodes and exterior boundary data.
`NonconformingRefinement::refine` refines an already non-conforming mesh and
reuses midpoints from earlier levels; `coarsen` selectively restores the parent
of a fully marked sibling group, one level per call. All typed IDs are
invalidated by coarsening, as documented on the method.
`grid::NonconformingRefinementHistory` retains every level with `refine`,
`coarsen_last`, `level`, `mesh` and `mesh_at`. Multi-level hanging-node rules are
assembled by `hanging_constraints` and composed through `AffineConstraints::close`
before `condense` and reconstruction.

The example marks a deterministic patch from the conforming parent, refines one
isolated cell a second time, solves `−Δu = −4` with `u = x² + y²` Dirichlet data,
checks that every hanging-node value is the mean of its masters, and coarsens the
second-level cell back to its parent. It also runs a separate estimator loop
(RFC-0002 §6): solve, reconstruct, estimate with
`estimator::poisson_dirichlet_nonconforming`, mark with
`estimator::mark_bulk`, then `refine` and re-solve within a cycle budget. Only
refinement is indicator-driven; the deterministic coarsening demonstration stays
separate, and marked `CellId`s are discarded after each structural change.
Unbalanced level differences are allowed; they can be ill-conditioned. The
extension is additive: the existing `new` constructor and the P0-P2 examples and
tests are unchanged.

### Raffinement uniforme Q1

```sh
cargo run --example poisson_q1_refinement
```

`quad::UniformRefinement` partage les milieux des arêtes entre cellules et découpe chaque quadrilatère en quatre autour du centre de sa cellule de référence. Il expose `children`, `parent_cell` et `parent_boundary_edge`, ainsi que `prolongate_q1` pour transférer un champ nodal scalaire. En arithmétique exacte, chaque mapping fils est la restriction du mapping bilinéaire parent et la prolongation préserve la fonction Q1 par morceaux, même pour une cellule non affine. Les sommets d’origine conservent leurs indices ; les IDs de cellules et d’arêtes restent propres à chaque maillage.

L’exemple raffine quatre niveaux d’un problème mixte et transmet explicitement la classification Dirichlet/Neumann par les parents d’arêtes ; il écrit le dernier niveau dans `poisson_q1_refinement.vtk`. Les marqueurs ne sont pas copiés automatiquement. Le champ prolongé initialise CG au niveau suivant, après réimposition des valeurs de Dirichlet sur les nouveaux sommets de bord. Le raffinement exige un maillage conforme, est uniforme et décrit un seul niveau à la fois ; il ne fournit ni adaptation locale, ni hiérarchie persistante, ni indicateur Q1. Une géométrie fille non représentable ou dégénérée est rejetée.

### Raffinement uniforme tétraédrique P1

```sh
cargo run --example poisson_3d_refinement
```

`tetra::UniformRefinement` partage les milieux des arêtes entre cellules et découpe chaque tétraèdre en huit : quatre tétraèdres aux sommets et quatre dans l’octaèdre central. La plus courte des trois diagonales de l’octaèdre est choisie ; en cas d’égalité, l’ordre local départage. Ce choix ne garantit pas la qualité du maillage. Les faces partagées sont toujours divisées en quatre triangles de manière conforme, et les enfants sont vérifiés et orientés positivement. Une géométrie fille dégénérée ou non représentable est rejetée.

`children`, `parent_cell` et `parent_boundary_face` exposent les relations d’un niveau ; `prolongate_p1` préserve le champ affine par morceaux en interpolant aux milieux des arêtes. Les indices des anciens sommets restent les mêmes, mais les IDs de cellules et faces appartiennent à leurs maillages respectifs. Les marqueurs ne sont pas transférés automatiquement ; l’exemple recopie explicitement la classification des faces de Dirichlet et Neumann depuis leurs parents, résout à chaque niveau et écrit `poisson_3d_refinement.vtk`. Le champ prolongé initialise CG au niveau suivant, après réimposition des valeurs de Dirichlet sur les nouveaux sommets de bord. Le maillage fourni doit être conforme et sans recouvrement ; `UniformRefinement` ne fournit ni raffinement local ni hiérarchie persistante. Le raffinement local non conforme des tétraèdres P1 est décrit dans [RFC-0005](docs/rfcs/0005-tetra-nonconforming-topology/README.md) / [ADR-0008](docs/adr/0008-tetra-nonconforming-topology.md) : géométrie affine, pas de nœud au centre de face à trois maîtres, pas d’équilibrage 2:1 ni de géométrie courbe ; un indicateur résiduel tétraédrique est désormais fourni par `estimator::poisson_dirichlet_nonconforming_tetra` ([RFC-0006](docs/rfcs/0006-tetra-nonconforming-error-estimator/README.md) / [ADR-0009](docs/adr/0009-tetra-nonconforming-error-estimator.md)) et utilisé par l’exemple `poisson_tetra_nonconforming_adaptive_estimator`, qui applique `edge_closed_marks` après `mark_bulk` : les marques de bord ne sont admises que si l’ensemble raffiné est fermé par les arêtes de bord, de sorte qu’aucun sommet de bord n’est un nœud pendant. Le garde-fou strict ADR-0007 D3 reste inchangé ; `filter_interior` est conservé uniquement pour le test de décision sur les sommets de bord esclaves. Un raffinement de cellule de bord peut rendre un sommet de bord esclave pendant ; l’exemple de résolution rejette ce cas par le garde-fou de l’appelant décrit dans [ADR-0007](docs/adr/0007-nonconforming-error-estimator-q1.md) D3.

`estimator::poisson_dirichlet` fournit des indicateurs par cellule et leur norme globale pour `−Δu = f`, diffusion constante unitaire, P1 triangulaire et Dirichlet homogène sur tout le bord, supposé imposé par l’appelant. Il calcule

```text
η_K² = h_K² ∫_K f² + ½ Σ_(e intérieur de K) h_e ∫_e [∂u_h/∂n]².
```

`h_K` est la longueur de la plus grande arête, `h_e` celle de l’arête ; la quadrature triangulaire de degré 5 approxime l’intégrale de `f²`. La contribution de saut de gradient est constante sur chaque arête P1 et répartie à parts égales entre les deux cellules. C’est un **indicateur**, non une borne garantie ni une reproduction de l’estimateur deal.II. Il ne traite pas les résidus de bord Neumann, les coefficients variables ou les maillages non conformes. La décroissance observée sur l’exemple manufacturé ne prouve pas sa fiabilité générale. Le marquage et le raffinement local sont limités aux triangles P1 ; le retour en arrière ne concerne que des niveaux complets. Cette fonction reste réservée à `Mesh2` ; le paragraphe suivant couvre le maillage non conforme.

`estimator::poisson_dirichlet_nonconforming(mesh, solution, source)` provides the
corresponding indicator for the active cells of `NonconformingMesh`, with the
same P1-triangle, homogeneous-Dirichlet and unit-diffusion assumptions. Ordinary
interior edges keep the conforming jump term; a split edge with one incident
active cell is a coarse/fine interface root whose `edge_splits` leaves are
charged to the coarse cell (`0.5·L_master·l_leaf·jump²`) and the fine cell
(`0.5·l_leaf²·jump²`). A missing or duplicated fine owner is an `Err`, never a
skipped jump. The caller must supply the reconstructed solution (each
`mesh.hanging` rule satisfied to `1e-12·(1+|u|)`) and the source closure again;
`estimator::mark_bulk` then selects cells for `refine`. Like the conforming
function, this is only an indicator, not a guaranteed bound. It indexes
`mesh.vertices` directly and needs no `DofHandler`:
`DofHandler::from_vertex_count` is count-only, without `cell_dofs` or
`boundary_dofs`, and nonconforming DoFs come from the mesh. See
[RFC-0002](docs/rfcs/0002-nonconforming-error-estimator/README.md) and
[ADR-0005](docs/adr/0005-nonconforming-error-estimator.md).

## Contraintes affines algébriques

```sh
cargo run --example affine_constraints
```

`constraints::AffineConstraints` permet de définir `xᵢ = gᵢ + Σⱼ aᵢⱼ xⱼ`, avec dépendances entre degrés de liberté contraints. `close` développe ces dépendances sans récursion, détecte les cycles et fixe l’ordre croissant des degrés de liberté libres. `ClosedConstraints::condense` construit `Cᵀ A C` et `Cᵀ(b − A g)` pour `x = C y + g`, puis `reconstruct` retrouve `x`. Les contraintes de Dirichlet sont des relations sans maître. Si tous les degrés de liberté sont contraints, le système réduit est 0×0 : reconstruire avec `[]` sans appeler le solveur.

L’exemple assemble **explicitement**, cellule par cellule, un petit patch avec un nœud pendant ; les valeurs de bord et la relation du milieu sont fournies manuellement. Il vérifie la continuité de la trace pour une solution affine. Le module est purement algébrique : les API `Mesh2` existantes supposent un maillage conforme. `NonconformingRefinement::hanging_constraints` builds midpoint rules from a conforming parent or from any level reached by `refine`; `AffineConstraints::close` composes rules across levels. It does not provide general interface discovery on an arbitrary mesh. Un système SPD donne une réduction SPD en arithmétique exacte, mais ni SPD ni conditionnement ne sont vérifiés. Le développement des contraintes et le produit creux peuvent entraîner du remplissage et un coût mémoire important ; les débordements détectés sont signalés.

## Modules et parcours étendus (état au 2026-11-28)

En complément des parcours P1/Q1 initiaux documentés ci-dessus (conservés inchangés), la crate sur la branche `feat/dealii-reimplementation` regroupe **65 fichiers `src/*.rs`**, **56 exemples `examples/*.rs`** et **70 suites d’intégration `tests/*.rs`** couvrant notamment :

- **Maillages hexaédriques 3D, ordre supérieur et `hp`-FEM** : `hex` et `elliptic_hex` (Q1 3D, raffinement conforme/non conforme [RFC-0007](docs/rfcs/0007-hex-q1-nonconforming-topology/README.md) / [ADR-0010](docs/adr/0010-hex-q1-nonconforming-topology.md) et estimateur [RFC-0008](docs/rfcs/0008-hex-q1-nonconforming-error-estimator/README.md) / [ADR-0011](docs/adr/0011-hex-q1-nonconforming-error-estimator.md)), `high_order` ($Q_p$ et simplexes $P_p$), `hp` (`examples/poisson_hp_2d.rs`) et `hp_hex` (`examples/poisson_hp_3d.rs`).
- **Élasticité vectorielle et Galerkine discontinu** : `fe_system` (`examples/elasticity_2d.rs`) et `fe_system_3d` (`examples/elasticity_3d.rs`) pour l’élasticité linéaire $Q_p$ 2D/3D ; `dg` (`examples/poisson_dg_2d.rs`) et `dg_hex` (`examples/poisson_dg_3d.rs`) pour `FE_DGQ` + SIPG 2D/3D.
- **Écoulements de Stokes et algèbre par blocs** : `stokes` (`examples/stokes_2d.rs`) et `stokes_3d` (`examples/stokes_3d.rs`) en Taylor–Hood `Q2-Q1` 2D/3D avec BiCGStab, GMRES et préconditionneur de Schur par blocs via `block_lac` (`BlockCsrMatrix`, GMRES préconditionné à droite, préconditionneur de Schur).
- **Espaces $H(\mathrm{div})$, $H(\mathrm{curl})$ et complexe de de Rham** : `raviart_thomas` (`examples/mixed_poisson_rt0_2d.rs`) et `raviart_thomas_3d` (`examples/mixed_poisson_rt0_3d.rs`) en `RT0-DG0` pour Darcy/Poisson mixte (conservation de masse cellulaire `~1e-16`) ; `nedelec` (`examples/maxwell_2d.rs`) et `nedelec_3d` (`examples/maxwell_3d.rs`) en Nédélec `ND0` 2D/3D, complétant le complexe de de Rham discret `Q1 → ND0 → RT0 → DG0`.
- **Géométries courbes isoparamétriques** : `mapping_q` (`examples/poisson_curved_disk_2d.rs`) et `mapping_q_3d` (`examples/poisson_curved_shell_3d.rs`) avec `Manifold2d`/`Manifold3d` et `MappingQ`/`MappingQ3d`.
- **Solveurs avancés, multigrille et *matrix-free*** : `multigrid` (`examples/poisson_multigrid_2d.rs`) et `multigrid_3d` (`examples/poisson_multigrid_3d.rs`, multigrille géométrique 3D sur `HexMesh`, MG-PCG en 4 itérations vs 15 CG à `n=8`) ; `direct_solver` (renumérotation Reverse Cuthill–McKee, `SkylineCholesky` SPD, `lu_solve` bande/dense pivoté) ; `eigensolver` (`examples/laplacian_eigenmodes_2d.rs`, QR tridiagonal de Wilkinson, Lanczos réorthogonalisé, solveur généralisé `A u = λ M u` et shift-invert) ; `matrix_free` et `matrix_free_hex` (`examples/benchmark_matrix_free.rs`, évaluation 2D/3D $Q_p$ par factorisation de somme, gains ~9x–15x vs CSR).
- **Problèmes non linéaires, temporels et optimisation** : `algorithms` (`examples/nonlinear_and_heat_2d.rs`, Newton–Raphson et $\theta$-schémas chaleur), `time_stepping` (`examples/wave_newmark_2d.rs`, RK4 `O(dt^4)`, SDIRK2 L-stable, BDF2 A-stable, Newmark-beta conservatif en énergie à `7.4e-14`) et `optimization` (différentiation automatique directe `Dual` + optimiseur quasi-Newton BFGS).
- **Indexation spatiale, transfert de solution et export `.vtu`** : `spatial` (`Bvh2`/`Bvh3` + `ParticleHandler2d`), `solution_transfer` (`SolutionTransfer` 2D/3D accéléré par BVH + matrices de prolongation creuses) et `vtu` (export moderne VTK XML `.vtu` `UnstructuredGrid` pour les 4 familles et cellules quadratiques).

## Comparaison et mesures exploratoires

Trois comparaisons indépendantes ont été exécutées et validées contre deal.II `9.9.0-pre` (`1d230ad0`) : [Q1 2D](comparison/dealii_q1/README.md), [Hex Q2 3D](comparison/dealii_hex_q2/README.md) et [Élasticité linéaire 2D Q2](comparison/dealii_elasticity_2d/README.md). Le [banc Poisson séquentiel](docs/BENCHMARK_POISSON.md) et `examples/benchmark_matrix_free.rs` fournissent commandes, hypothèses et mesures locales.

## Périmètre et validation

- **Implémentés (au 2026-11-28, branche `feat/dealii-reimplementation`)** : géométries 2D/3D (triangles/tétraèdres $P_p$, quadrilatères/hexaèdres $Q_p$, géométries courbes `MappingQ`/`MappingQ3d`), éléments continus/discontinus (`FE_DGQ` SIPG), espaces vectoriels (élasticité 2D/3D, Stokes Taylor–Hood `Q2-Q1` 2D/3D), $H(\mathrm{div})$ `RT0-DG0` et $H(\mathrm{curl})$ `ND0` 2D/3D, `hp`-FEM 2D/3D, adaptativité locale (P1, Q1, tétraèdres, hexaèdres), algèbre creuse et par blocs (`BlockCsrMatrix`), solveurs directs (`SkylineCholesky`, `lu_solve`, RCM), itératifs (CG, Jacobi, BiCGStab, GMRES, Schur), multigrille géométrique 2D/3D, solveurs aux valeurs propres, *matrix-free* 2D/3D, schémas temporels/non linéaires, AD `Dual` + BFGS, BVH/particules/`SolutionTransfer`, import Gmsh 4.1/2.2 ASCII limité et exports VTK Legacy (`.vtk`) et VTK XML (`.vtu`).
- **Hors périmètre actuel** : calcul parallèle multi-thread (`rayon`), calcul distribué (MPI, PETSc, Trilinos), import Gmsh 3D ou binaire complet, Navier-Stokes complet. La validation de `Mesh2::new` ne détecte pas les intersections géométriques ni tous les cas non conformes : le maillage de base fourni doit être conforme.
- **Invariants techniques** : **0 dépendance Cargo externe**, `#![forbid(unsafe_code)]`, **MSRV 1.70 (edition 2018)**, implémentations originales ADR-0002.
- **Validation locale (`2026-11-28`)** : `cargo test --offline` a réussi avec **562 tests passés, 0 échec, 0 ignoré** sur **71 suites**. (La CI GitHub distante avait précédemment validé le commit `e2e8734` ; le bilan local courant couvre l’état complet au `2026-11-28`.)

## Documentation et plans

- [Rapport d’avancement](docs/RAPPORT_AVANCEMENT.md) et [mesures exploratoires](docs/BENCHMARK_POISSON.md).
- [Feuille de route initiale](PLAN_IMPLEMENTATION.md) : objectif Poisson 2D et critères de validation.
- [Plan des modules deal.II](docs/PLAN_MODULES_DEALII.md) et [fiches détaillées](docs/modules/README.md).
- [Dépendances de deal.II et stratégie Rust](docs/DEPENDANCES_DEALII.md) : Trilinos, PETSc, MPI et autres intégrations.
- [Crates candidates et stratégie de test](docs/modules/DEPENDANCES_ET_TESTS.md) et [inventaire des en-têtes amont](docs/INVENTAIRE_ENTETES_DEALII.md).

Le clone deal.II de référence, non versionné et potentiellement temporaire, se trouve dans `.cache/dealii`. La procédure pour le recréer est indiquée dans le plan détaillé.

## Licence

Le code original du projet est proposé au choix sous [MIT](LICENSE-MIT) ou [Apache-2.0](LICENSE-APACHE). Les dépendances et les éléments éventuellement repris de tiers conservent leurs propres licences.
