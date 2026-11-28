# fe — Éléments finis, mappings et évaluations

[Index des fiches](README.md) · [Plan global](../PLAN_MODULES_DEALII.md) · [En-têtes amont](https://github.com/dealii/dealii/tree/1d230ad0be5ab2a3913cf4de8187301430721ed5/include/deal.II/fe)

**Statut :** implémentation expérimentale et séquentielle couvrant P1/Q1, ordre supérieur scalaire (`high_order`), champs vectoriels $Q_p$ (`fe_system`), DG `FE_DGQ` 2D (`dg`) et ordre variable `hp`/`hp_hex` ; voir le [README](../../README.md) et le [rapport d’avancement](../RAPPORT_AVANCEMENT.md) pour le périmètre et la validation. Les extensions non encore livrées ci-dessous restent des propositions.

## Relations et contrats

- **Prérequis :** base : quadrature ; grid : cellules et sommets.
- **Consommateurs :** dofs, integrators, numerics, hp, matrix_free.
- **Interface et invariants :** Types concrets P1 et mapping affine ; `shape(i, ξ)`, `grad_ref(i, ξ)` puis évaluation physique ; définir l’ordre local et les erreurs.
- **Dépendances externes :** P0 : standard. `nalgebra` éventuellement pour petits systèmes ; aucune hypothèse de support FE fournie par la crate. Voir la [politique des crates](DEPENDANCES_ET_TESTS.md).

## Sous-modules et tâches

Les fichiers amont cités sont des repères fonctionnels représentatifs, pas un engagement de traduction fichier par fichier. Les priorités P0–P4 et X suivent le plan global.

| Priorité | Référence amont | Travail et contrat Rust | Validation / définition de terminé |
| --- | --- | --- | --- |
| P0 | `fe_simplex_p.h, mapping_p1.h` | Fonctions nodales P1 et mapping triangle, avec gradient physique J⁻ᵀ et mesure `abs(det J)` ; rejeter Jacobien invalide. | Valeurs nodales, somme des formes=1 et gradients=0 ; triangle transformé et Jacobien singulier. |
| P0 | `fe_values.h, fe_update_flags.h` | Évaluation aux points de quadrature : valeurs, gradients et poids physiques ; données immuables par cellule. | Intégrales et matrice locale analytique ; nombre et ordre de points cohérents. |
| P1 | `fe_q.h, fe_system.h, mapping_q1.h` | Q1 quadrilatère, P1 tétraèdre et champs vectoriels ; mapping Q1 calculé au point de quadrature. | Nodalité, patch test et pentes de convergence indépendantes pour chaque cellule et dimension. |
| P2 | `fe_dg*.h, fe_interface_values.h` | Éléments DG, évaluations de faces, normales, sauts et sous-faces ; fixer l’orientation. | Sauts de fonctions constantes, conservation des flux et permutations des faces. |
| P4 | `fe_raviart_thomas.h, fe_nedelec.h, fe_bdm.h` | Familles H(div)/H(curl) et autres familles, une à la fois ; transformations de Piola et orientations. | Continuité normale/tangentielle, moments nodaux et convergence par famille. |

## Exécution et validation

- Réaliser les tâches dans l’ordre des priorités et des prérequis indiqués ; chaque ligne constitue au minimum un ticket indépendant avec code, documentation et tests.
- Pour chaque capacité livrée, préciser dimensions, cellules, scalaires, erreurs et backends réellement pris en charge ; ajouter des tests négatifs et conserver le cas de non-régression.
- Appliquer les [contrats transverses, matrices de test et politique de dépendances](DEPENDANCES_ET_TESTS.md). Les intégrations natives et capacités non encore validées ne doivent pas devenir obligatoires pour P0.

## Détail d’implémentation P0

- `reference::TriangleP1` : `φ₀=1−ξ−η`, `φ₁=ξ`, `φ₂=η`. Gradients de référence constants `(-1,-1)`, `(1,0)`, `(0,1)` et ordre aligné sur `grid`.
- `mapping::AffineTriangle` : `x=x₀+Jξ`, colonnes de `J` égales à `x₁−x₀` et `x₂−x₀`. Pour chaque point, calculer `J⁻ᵀ∇φ` et `JxW=|det J|w`; refuser Jacobien non valide selon la politique de `grid`.
- `values` : pré-calculer points physiques, valeurs, gradients et `JxW` sans supposer que les gradients seront constants pour tous les futurs mappings. Vérifier tailles entre règle et résultats ; borner les indices.
- **Tests ciblés :** identité et triangle transformé, partition de l’unité, gradients physiques exacts et intégrale de 1 égale à l’aire ; quadrature plus précise pour le membre droit non polynomial et les erreurs.

**État Q1 partiel :** `quad` fournit formes, gradients, mapping bilinéaire au point et assemblage Poisson avec quadrature 3×3. Patch affine et convergence sur maillages déformés sont testés. Les conditions mixtes, Neumann pur, l’assemblage diffusion-réaction, la prolongation sur raffinement uniforme, l’interpolation, la projection L² et l’évaluation ponctuelle Q1 sont disponibles ; pour les champs vectoriels $Q_p$ 2D, voir `fe_system` ci-dessous (les champs vectoriels 3D ou simpliciaux et les familles H(div)/H(curl) restent à faire).

**État tétraèdre P1 :** `tetra` propose un mapping affine 3D avec orientation positive, des gradients constants et Poisson-Dirichlet avec quadrature de degré 5. Les conditions mixtes, Neumann pur, l’assemblage diffusion-réaction à coefficients variables et le transfert P1 sur raffinement uniforme sont disponibles.

**État ordre supérieur (`high_order`) :** `FeQ2d` ($Q_p$ 2D) et `FeQ3d` ($Q_p$ 3D) de degré arbitraire sur nœuds de Gauss-Lobatto, `FeSimplexP2d`/`FeSimplexP3d` ($P_1, P_2, P_3$), quadratures `gauss_legendre_1d` / `gauss_lobatto_1d` dérivées de zéro, numérotation globale (`QuadDofHandler`, `HexDofHandler`, `TriangleDofHandler`, `TetDofHandler`) et assemblage Poisson sont livrés ([RFC-0009](../rfcs/0009-higher-order-lagrange-elements/README.md) / [ADR-0012](../adr/0012-higher-order-lagrange-elements.md)).

**Champs P1 tétraédriques :** interpolation nodale, projection L² et recherche/évaluation en un point physique sont disponibles dans `tetra_field`.

**État champs vectoriels (`fe_system`) :** `VectorQuadDofHandler` attribue $n$ composantes entrelacées par DoF scalaire $Q_p$ ($p \ge 1$) sur `QuadMesh` ; `LameParameters`, `assemble_elasticity_2d` et `elasticity_2d_errors` fournissent l’élasticité linéaire isotrope 2D (`examples/elasticity_2d.rs`, `tests/fe_system.rs`). Les systèmes vectoriels 3D ou simpliciaux restent à faire.

**État Galerkine discontinu (`dg`) :** `DgQuadDofHandler` alloue des DoFs scalaires $Q_p$ ($p \ge 1$) discontinus par cellule sur `QuadMesh`, avec assemblage Poisson SIPG (*Symmetric Interior Penalty Galerkin*) et condition de Dirichlet faible de Nitsche via `assemble_poisson_dg_quad` et erreurs $L^2$ / $H^1$ brisée via `dg_quad_errors` (`examples/poisson_dg_2d.rs`, `tests/dg_quad.rs`). Les éléments DG 3D, simpliciaux et sur maillages non conformes restent à faire.

**État ordre variable (`hp` / `hp_hex`) :** `hp::HpQuadDofHandler` en 2D sur `QuadMesh` (`assemble_poisson_hp_quad`, `hp_quad_errors`, contraintes $C^0$ d’arêtes via `AffineConstraints`, `examples/poisson_hp_2d.rs`, `tests/hp_quad.rs`, [RFC-0010](../rfcs/0010-hp-finite-elements-q/README.md) / [ADR-0013](../adr/0013-hp-finite-elements-q.md)) et `hp_hex::HpHexDofHandler` en 3D sur hexaèdres `HexMesh` (`assemble_poisson_hp_hex`, `hp_hex_errors`, contraintes $C^0$ d’arêtes et de faces avec alignement diédral via `AffineConstraints`, `examples/poisson_hp_3d.rs`, `tests/hp_hex.rs`) sont livrés. Le couplage `h + p` sur maillages non conformes et l’adaptation `hp` sur simplexes restent à faire.
