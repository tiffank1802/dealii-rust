# Comparaison ciblée avec deal.II : Q2 hexaédrique 3D (Poisson)

**État : comparaison deal.II exécutée et validée.** deal.II (commit `1d230ad0be5ab2a3913cf4de8187301430721ed5`, 9.9.0-pre), AppleClang 21.0.0.21000101, rustc 1.97.1. Écarts maximaux absolus : `n_dofs=0`, `n_boundary_dofs=0`, `stiffness_trace=2.842e-14`, `stiffness_frobenius=2.665e-14`, `rhs_l2_norm=8.882e-16`, `L2_error=7.459e-17`, `H1_seminorm=1.943e-16`, `u_center=2.220e-16` — tous très inférieurs au seuil `1e-10`. Sortie de référence locale : `.cache/dealii_hex_q2_reference.txt`.

Ce cas compare sur `[0,1]³` avec un maillage uniforme `2×2×2` d'hexaèdres (`GridGenerator::subdivided_hyper_cube(mesh, 2, 0.0, 1.0)` dans deal.II, `HexMesh::unit_cube(2)` en Rust) et l'élément scalaire `Q2` (`FE_Q<3>(2)` dans deal.II, `HexDofHandler::new(&mesh, 2)` en Rust, nœuds de support Gauss-Lobatto `[0, 0.5, 1]`) le problème de Poisson homogène :

- EDP : `-Δu = 3π² sin(πx) sin(πy) sin(πz)` dans `[0,1]³`, avec `u = 0` sur `∂[0,1]³` ;
- solution exacte : `u(x,y,z) = sin(πx) sin(πy) sin(πz)` ;
- quadratures : Gauss-Legendre `3×3×3` (`QGauss<3>(3)`) pour l'assemblage et `4×4×4` (`QGauss<3>(4)`) pour l'évaluation des erreurs ;
- résolution : élimination symétrique des conditions de Dirichlet (`MatrixTools::apply_boundary_values` en C++, `with_dirichlet` en Rust) et gradient conjugué sans préconditionneur (`SolverCG` / `conjugate_gradient`).

Le fichier de référence attendu comporte huit nombres finis sur quatre lignes, séparés par des espaces (précision `17` chiffres significatifs) :

1. `n_dofs n_boundary_dofs` ;
2. `stiffness_trace stiffness_frobenius rhs_l2_norm` (calculés sur la matrice de rigidité `A` et le second membre `b` **avant** élimination de Dirichlet) ;
3. `l2_error h1_seminorm_error` ;
4. `u_center` (valeur de la solution au point de support central `(0.5, 0.5, 0.5)`).

Le comparateur Rust vérifie un écart absolu maximal de `1e-10` pour chacune de ces huit grandeurs et quitte avec un code non nul en cas de dépassement.

## Exécution sur une machine disposant de deal.II ≥ 9.4 et CMake

Depuis la racine du dépôt :

```sh
cmake -S comparison/dealii_hex_q2 -B comparison/dealii_hex_q2/build -DDEAL_II_DIR=/chemin/vers/deal.II
cmake --build comparison/dealii_hex_q2/build --config Release
mkdir -p .cache
comparison/dealii_hex_q2/build/hex_q2_reference > .cache/dealii_hex_q2_reference.txt
cargo run --release --example compare_hex_q2_reference -- .cache/dealii_hex_q2_reference.txt
```

Enregistrer les versions exactes de deal.II, CMake, compilateur C++, Rust et système, la commande et la sortie pour rendre la comparaison traçable. En cas de différences, vérifier d'abord les nœuds de support, la quadrature, les conditions aux limites et les options de compilation ; ne pas modifier les résultats pour masquer un écart.
