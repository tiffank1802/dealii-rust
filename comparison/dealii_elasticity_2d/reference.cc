// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Independent deal.II 2D Q2 vector linear elasticity reference for comparison
// with dealii-rust (`dealii_rust::fe_system` / `examples/elasticity_2d.rs`).
//
// Provenance (ADR-0002): independently authored against the public deal.II API
// without copying deal.II source code.
#include <deal.II/base/function.h>
#include <deal.II/base/point.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/symmetric_tensor.h>
#include <deal.II/base/tensor.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/fe_values_extractors.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/precondition.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/solver_control.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/sparsity_pattern.h>
#include <deal.II/lac/vector.h>
#include <deal.II/numerics/matrix_tools.h>
#include <deal.II/numerics/vector_tools.h>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <vector>

namespace
{
  constexpr double kPi     = 3.14159265358979323846264338327950288;
  constexpr double kYoung  = 10.0;
  constexpr double kNu     = 0.3;
  constexpr double kMu     = kYoung / (2.0 * (1.0 + kNu));
  constexpr double kLambda = kYoung * kNu / ((1.0 + kNu) * (1.0 - 2.0 * kNu));

  class ExactDisplacement : public dealii::Function<2>
  {
  public:
    ExactDisplacement()
      : dealii::Function<2>(2)
    {}

    double
    value(const dealii::Point<2> &p,
          const unsigned int      component = 0) const override
    {
      if (component == 0)
        return std::sin(kPi * p[0]) * std::sin(kPi * p[1]);
      if (component == 1)
        return std::sin(kPi * p[0]) * std::cos(kPi * p[1]);
      throw std::out_of_range("component index out of range");
    }

    void
    vector_value(const dealii::Point<2> &p,
                 dealii::Vector<double> &values) const override
    {
      if (values.size() != 2)
        throw std::invalid_argument("expected 2 components");
      values(0) = std::sin(kPi * p[0]) * std::sin(kPi * p[1]);
      values(1) = std::sin(kPi * p[0]) * std::cos(kPi * p[1]);
    }

    dealii::Tensor<1, 2>
    gradient(const dealii::Point<2> &p,
             const unsigned int      component = 0) const override
    {
      const double sx = std::sin(kPi * p[0]);
      const double cx = std::cos(kPi * p[0]);
      const double sy = std::sin(kPi * p[1]);
      const double cy = std::cos(kPi * p[1]);

      dealii::Tensor<1, 2> grad;
      if (component == 0)
        {
          grad[0] = kPi * cx * sy;
          grad[1] = kPi * sx * cy;
          return grad;
        }
      if (component == 1)
        {
          grad[0] = kPi * cx * cy;
          grad[1] = -kPi * sx * sy;
          return grad;
        }
      throw std::out_of_range("component index out of range");
    }

    void
    vector_gradient(
      const dealii::Point<2>            &p,
      std::vector<dealii::Tensor<1, 2>> &gradients) const override
    {
      if (gradients.size() != 2)
        throw std::invalid_argument("expected 2 components");
      gradients[0] = gradient(p, 0);
      gradients[1] = gradient(p, 1);
    }
  };

  dealii::Tensor<1, 2>
  body_force(const dealii::Point<2> &p)
  {
    const double pi2 = kPi * kPi;
    const double sx  = std::sin(kPi * p[0]);
    const double cx  = std::cos(kPi * p[0]);
    const double sy  = std::sin(kPi * p[1]);
    const double cy  = std::cos(kPi * p[1]);
    const double a   = kLambda + 3.0 * kMu;
    const double b   = kLambda + kMu;

    dealii::Tensor<1, 2> f;
    f[0] = pi2 * sy * (a * sx + b * cx);
    f[1] = pi2 * cy * (a * sx - b * cx);
    return f;
  }
} // namespace

int
main()
{
  using namespace dealii;

  Triangulation<2> mesh;
  GridGenerator::subdivided_hyper_cube(mesh, 4, 0.0, 1.0);

  const FESystem<2> fe(FE_Q<2>(2), 2);
  DoFHandler<2>     dof_handler(mesh);
  dof_handler.distribute_dofs(fe);

  const unsigned int n_dofs = dof_handler.n_dofs();

  DynamicSparsityPattern dsp(n_dofs, n_dofs);
  DoFTools::make_sparsity_pattern(dof_handler, dsp);
  SparsityPattern sparsity_pattern;
  sparsity_pattern.copy_from(dsp);

  SparseMatrix<double> system_matrix(sparsity_pattern);
  Vector<double>       system_rhs(n_dofs);
  Vector<double>       solution(n_dofs);

  const QGauss<2>                  quadrature(3);
  FEValues<2>                      fe_values(fe,
                        quadrature,
                        update_values | update_gradients |
                          update_quadrature_points | update_JxW_values);
  const FEValuesExtractors::Vector displacements(0);

  const unsigned int dofs_per_cell = fe.n_dofs_per_cell();
  const unsigned int n_q_points    = quadrature.size();

  FullMatrix<double>                   cell_matrix(dofs_per_cell, dofs_per_cell);
  Vector<double>                       cell_rhs(dofs_per_cell);
  std::vector<types::global_dof_index> local_dof_indices(dofs_per_cell);

  for (const auto &cell : dof_handler.active_cell_iterators())
    {
      fe_values.reinit(cell);
      cell_matrix = 0.0;
      cell_rhs    = 0.0;

      for (unsigned int q = 0; q < n_q_points; ++q)
        {
          const Point<2>     &p   = fe_values.quadrature_point(q);
          const double        jxw = fe_values.JxW(q);
          const Tensor<1, 2>  f   = body_force(p);

          for (unsigned int i = 0; i < dofs_per_cell; ++i)
            {
              const SymmetricTensor<2, 2> sym_grad_i =
                fe_values[displacements].symmetric_gradient(i, q);
              const double div_i = fe_values[displacements].divergence(i, q);
              const Tensor<1, 2> phi_i = fe_values[displacements].value(i, q);

              cell_rhs(i) += (f * phi_i) * jxw;

              for (unsigned int j = 0; j < dofs_per_cell; ++j)
                {
                  const SymmetricTensor<2, 2> sym_grad_j =
                    fe_values[displacements].symmetric_gradient(j, q);
                  const double div_j =
                    fe_values[displacements].divergence(j, q);

                  cell_matrix(i, j) +=
                    (2.0 * kMu * (sym_grad_i * sym_grad_j) +
                     kLambda * div_i * div_j) *
                    jxw;
                }
            }
        }

      cell->get_dof_indices(local_dof_indices);
      for (unsigned int i = 0; i < dofs_per_cell; ++i)
        {
          system_rhs(local_dof_indices[i]) += cell_rhs(i);
          for (unsigned int j = 0; j < dofs_per_cell; ++j)
            system_matrix.add(local_dof_indices[i],
                              local_dof_indices[j],
                              cell_matrix(i, j));
        }
    }

  // Diagnostics on the unmodified assembled matrix A and RHS b before Dirichlet
  // elimination.
  double stiffness_trace = 0.0;
  for (unsigned int i = 0; i < n_dofs; ++i)
    stiffness_trace += system_matrix.diag_element(i);
  const double stiffness_frobenius = system_matrix.frobenius_norm();
  const double rhs_l2_norm         = system_rhs.l2_norm();

  // Apply Dirichlet boundary conditions matching examples/elasticity_2d.rs.
  const ExactDisplacement                   exact_solution;
  std::map<types::global_dof_index, double> boundary_values;
  VectorTools::interpolate_boundary_values(
    dof_handler, 0, exact_solution, boundary_values);
  MatrixTools::apply_boundary_values(
    boundary_values, system_matrix, solution, system_rhs, true);

  SolverControl solver_control(
    10000, std::max(1e-15, 1e-14 * system_rhs.l2_norm()));
  SolverCG<Vector<double>> solver(solver_control);
  solver.solve(system_matrix, solution, system_rhs, PreconditionIdentity());

  const QGauss<2> error_quadrature(4);
  Vector<double>  cell_l2(mesh.n_active_cells());
  VectorTools::integrate_difference(dof_handler,
                                    solution,
                                    exact_solution,
                                    cell_l2,
                                    error_quadrature,
                                    VectorTools::L2_norm);
  const double l2_error = VectorTools::compute_global_error(
    mesh, cell_l2, VectorTools::L2_norm);

  Vector<double> cell_h1(mesh.n_active_cells());
  VectorTools::integrate_difference(dof_handler,
                                    solution,
                                    exact_solution,
                                    cell_h1,
                                    error_quadrature,
                                    VectorTools::H1_seminorm);
  const double h1_seminorm_error = VectorTools::compute_global_error(
    mesh, cell_h1, VectorTools::H1_seminorm);

  Vector<double> center_value(2);
  VectorTools::point_value(
    dof_handler, solution, Point<2>(0.5, 0.5), center_value);

  std::cout << std::setprecision(17);
  std::cout << n_dofs << '\n';
  std::cout << stiffness_trace << ' ' << stiffness_frobenius << ' '
            << rhs_l2_norm << '\n';
  std::cout << l2_error << ' ' << h1_seminorm_error << '\n';
  std::cout << center_value(0) << ' ' << center_value(1) << '\n';

  return 0;
}
