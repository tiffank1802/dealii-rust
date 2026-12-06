# Comparaison ciblée avec deal.II : élasticité linéaire 2D Q2

**État : comparaison deal.II exécutée et validée.** deal.II (commit `1d230ad0be5ab2a3913cf4de8187301430721ed5`, 9.9.0-pre), AppleClang 21.0.0.21000101, rustc 1.97.1. Écarts maximaux absolus : `n_dofs=0`, `trace=9.095e-13`, `frobenius=9.095e-13`, `rhs_norm=2.132e-14`, `L2_error=1.127e-15`, `H1_error=8.590e-15`, `ux_center=9.637e-14`, `uy_center=1.318e-16` — tous très inférieurs au seuil `1e-10`. Le comparateur Rust lit un fichier texte produit par l’exécutable C++ `elasticity_2d_reference` et vérifie la concordance de chaque grandeur à la tolérance `1e-10`.

Le cas compare sur `[0,1]²` avec un maillage uniforme `4 × 4` de quadrilatères (`QuadMesh::unit_square(4)` côté Rust, `GridGenerator::subdivided_hyper_cube(mesh, 4, 0.0, 1.0)` côté deal.II) et un espace vectoriel `Q2` à deux composantes (`FESystem<2>(FE_Q<2>(2), 2)` / `VectorQuadDofHandler::new(&mesh, 2, 2)`) :

- paramètres de Lamé issus de `E = 10.0` et `ν = 0.3` (`λ = Eν / ((1+ν)(1−2ν))`, `μ = E / (2(1+ν))`) ;
- solution manufacturée identique à `examples/elasticity_2d.rs` : `u_x = sin(πx)sin(πy)`, `u_y = sin(πx)cos(πy)`, force volumique exacte `−div(σ(u))`, et condition de Dirichlet `u = u_exact` sur `∂Ω` ;
- assemblage avec quadrature Gauss-Legendre `3 × 3` (`QGauss<2>(3)`), résolution par gradient conjugué (`SolverCG` / `conjugate_gradient`), et évaluation des erreurs avec quadrature `4 × 4` (`QGauss<2>(4)`).

La sortie comporte 8 nombres finis sur 4 lignes (format `std::setprecision(17)`) :

1. `n_dofs` (nombre total de degrés de liberté vectoriels, `162`) ;
2. `stiffness_trace stiffness_frobenius rhs_l2_norm` calculés sur la matrice de rigidité et le second membre **avant** élimination de Dirichlet (invariants par permutation de numérotation des DDL) ;
3. `l2_error h1_seminorm_error` ;
4. `ux_center uy_center` (déplacement calculé au point `(0.5, 0.5)`).

Le comparateur vérifie un écart absolu maximal de `1e-10` pour chacune des huit grandeurs et échoue avec un code de retour non nul en cas de dépassement.

## Exécution sur une machine disposant de deal.II ≥ 9.4 et CMake

Depuis la racine du dépôt :

```sh
cmake -S comparison/dealii_elasticity_2d -B comparison/dealii_elasticity_2d/build -DDEAL_II_DIR=/chemin/vers/deal.II
cmake --build comparison/dealii_elasticity_2d/build --config Release
mkdir -p .cache
comparison/dealii_elasticity_2d/build/elasticity_2d_reference > .cache/dealii_elasticity_2d_reference.txt
cargo run --release --offline --example compare_elasticity_2d_reference -- .cache/dealii_elasticity_2d_reference.txt
```

Enregistrer les versions exactes de deal.II, CMake, compilateur C++, Rust et système, la commande et la sortie pour rendre la comparaison traçable. En cas de différences, vérifier d’abord les paramètres de Lamé, la formulation de la force volumique, les conditions aux limites, la quadrature et les options de compilation ; ne pas modifier les résultats pour masquer un écart.
