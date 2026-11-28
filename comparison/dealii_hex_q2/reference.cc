// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Independent deal.II 3D hexahedral Q2 Poisson reference for comparison with
// dealii-rust. Uses standard deal.II APIs on a 2x2x2 subdivided unit cube
// with FE_Q<3>(2), QGauss<3>(3) assembly, QGauss<3>(4) error evaluation,
// homogeneous Dirichlet boundary conditions, and SolverCG.
#include <deal.II/base/function.h>
#include <deal.II/base/numbers.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_values.h>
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

#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <vector>

namespace
{
  using namespace dealii;

  class ExactSolution : public Function<3>
  {
  public:
    double
    value(const Point<3> &p, const unsigned int /*component*/ = 0) const override
    {
      return std::sin(numbers::PI * p[0]) * std::sin(numbers::PI * p[1]) *
             std::sin(numbers::PI * p[2]);
    }

    Tensor<1, 3>
    gradient(const Point<3> &p,
             const unsigned int /*component*/ = 0) const override
    {
      Tensor<1, 3> grad;
      grad[0] = numbers::PI * std::cos(numbers::PI * p[0]) *
                std::sin(numbers::PI * p[1]) * std::sin(numbers::PI * p[2]);
      grad[1] = numbers::PI * std::sin(numbers::PI * p[0]) *
                std::cos(numbers::PI * p[1]) * std::sin(numbers::PI * p[2]);
      grad[2] = numbers::PI * std::sin(numbers::PI * p[0]) *
                std::sin(numbers::PI * p[1]) * std::cos(numbers::PI * p[2]);
      return grad;
    }
  };
} // namespace

int
main()
{
  using namespace dealii;

  Triangulation<3> mesh;
  GridGenerator::subdivided_hyper_cube(mesh, 2, 0.0, 1.0);

  const FE_Q<3> fe(2);
  DoFHandler<3> dof_handler(mesh);
  dof_handler.distribute_dofs(fe);

  const types::global_dof_index n_dofs = dof_handler.n_dofs();

  DynamicSparsityPattern dsp(n_dofs);
  DoFTools::make_sparsity_pattern(dof_handler, dsp);
  SparsityPattern sparsity_pattern;
  sparsity_pattern.copy_from(dsp);

  SparseMatrix<double> system_matrix;
  system_matrix.reinit(sparsity_pattern);
  Vector<double> solution(n_dofs);
  Vector<double> system_rhs(n_dofs);

  QGauss<3> quadrature(3);
  FEValues<3> fe_values(fe,
                        quadrature,
                        update_values | update_gradients |
                          update_quadrature_points | update_JxW_values);

  const unsigned int                   dofs_per_cell = fe.n_dofs_per_cell();
  FullMatrix<double>                   cell_matrix(dofs_per_cell, dofs_per_cell);
  Vector<double>                       cell_rhs(dofs_per_cell);
  std::vector<types::global_dof_index> local_dof_indices(dofs_per_cell);
  const ExactSolution                  exact_solution;

  for (const auto &cell : dof_handler.active_cell_iterators())
    {
      fe_values.reinit(cell);
      cell_matrix = 0.0;
      cell_rhs    = 0.0;

      for (unsigned int q = 0; q < quadrature.size(); ++q)
        {
          const auto  &p       = fe_values.quadrature_point(q);
          const double rhs_val = 3.0 * numbers::PI * numbers::PI *
                                 exact_solution.value(p);
          const double jxw     = fe_values.JxW(q);

          for (unsigned int i = 0; i < dofs_per_cell; ++i)
            {
              cell_rhs(i) += rhs_val * fe_values.shape_value(i, q) * jxw;
              for (unsigned int j = 0; j < dofs_per_cell; ++j)
                cell_matrix(i, j) +=
                  (fe_values.shape_grad(i, q) * fe_values.shape_grad(j, q)) *
                  jxw;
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

  double stiffness_trace = 0.0;
  for (types::global_dof_index i = 0; i < n_dofs; ++i)
    stiffness_trace += system_matrix.diag_element(i);
  const double stiffness_frobenius = system_matrix.frobenius_norm();
  const double rhs_l2_norm         = system_rhs.l2_norm();

  std::map<types::global_dof_index, double> boundary_values;
  VectorTools::interpolate_boundary_values(dof_handler,
                                           0,
                                           Functions::ZeroFunction<3>(),
                                           boundary_values);
  const std::size_t n_boundary_dofs = boundary_values.size();

  MatrixTools::apply_boundary_values(boundary_values,
                                     system_matrix,
                                     solution,
                                     system_rhs);

  SolverControl            solver_control(10000, 1e-14);
  SolverCG<Vector<double>> solver(solver_control);
  solver.solve(system_matrix, solution, system_rhs, PreconditionIdentity());

  Vector<double> cellwise_l2(mesh.n_active_cells());
  VectorTools::integrate_difference(dof_handler,
                                    solution,
                                    exact_solution,
                                    cellwise_l2,
                                    QGauss<3>(4),
                                    VectorTools::L2_norm);
  const double l2_error =
    VectorTools::compute_global_error(mesh, cellwise_l2, VectorTools::L2_norm);

  Vector<double> cellwise_h1(mesh.n_active_cells());
  VectorTools::integrate_difference(dof_handler,
                                    solution,
                                    exact_solution,
                                    cellwise_h1,
                                    QGauss<3>(4),
                                    VectorTools::H1_seminorm);
  const double h1_seminorm_error =
    VectorTools::compute_global_error(mesh,
                                      cellwise_h1,
                                      VectorTools::H1_seminorm);

  const Point<3> center(0.5, 0.5, 0.5);
  double         u_center     = 0.0;
  bool           found_center = false;
  for (const auto &cell : dof_handler.active_cell_iterators())
    {
      for (unsigned int v = 0; v < cell->n_vertices(); ++v)
        {
          if (cell->vertex(v).distance(center) < 1e-12)
            {
              u_center     = solution(cell->vertex_dof_index(v, 0));
              found_center = true;
              break;
            }
        }
      if (found_center)
        break;
    }
  if (!found_center)
    throw std::runtime_error("center DoF (0.5, 0.5, 0.5) not found");

  if (!std::isfinite(stiffness_trace) || !std::isfinite(stiffness_frobenius) ||
      !std::isfinite(rhs_l2_norm) || !std::isfinite(l2_error) ||
      !std::isfinite(h1_seminorm_error) || !std::isfinite(u_center))
    throw std::runtime_error("non-finite quantity in deal.II reference output");

  std::cout << std::setprecision(17) << n_dofs << ' ' << n_boundary_dofs << '\n'
            << stiffness_trace << ' ' << stiffness_frobenius << ' '
            << rhs_l2_norm << '\n'
            << l2_error << ' ' << h1_seminorm_error << '\n'
            << u_center << '\n';

  return 0;
}
