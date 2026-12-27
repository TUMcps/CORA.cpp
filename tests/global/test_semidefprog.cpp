// test_semidefprog - semidefinite programs with a known solution, and those without one
//
// Closed solutions: the largest eigenvalue, the relaxation of the largest cut of the triangle and
// of the 5-cycle, the Lovasz number of the 5-cycle, the least ellipsoid around a simplex and a
// cube, a linear program, equalities. Infeasible and unbounded programs give a certificate, which
// is checked here in the data of the program. Wrong shapes are refused.

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp: coracpp/global/semidefprog

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/semidefprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

using cora::block_matrix;
using cora::ChecksScope;
using cora::Error;
using cora::SemidefBlock;
using cora::SemidefProg;
using cora::semidefprog;
using cora::SemidefProgResult;
using cora::SemidefVariables;
using cora::Tensor;
using test::check;
using test::close;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Status = SemidefProgResult::Status;
using Edges = std::vector<std::pair<int, int>>;

const Edges kCycle5 = {{0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 0}};

/// Whether the program is solved with the value, both values within 1e-7 of it.
void check_value(const SemidefProgResult &r, double value, const std::string &what) {
    check(r.status == Status::optimal, what + ": solved");
    check(std::abs(r.fval - value) < 1e-7 && std::abs(r.dual - value) < 1e-7,
          what + ": the value " + std::to_string(r.fval));
}

/// The symmetric matrix with ones at the edge (i, j).
Tensor edge(int64_t n, int i, int j) {
    std::vector<double> data(std::size_t(n * n), 0.0);
    data[std::size_t(i * n + j)] = data[std::size_t(j * n + i)] = 1.0;
    return Tensor::from_data(data, {n, n});
}


// Closed solutions --------------------------------------------------------------------------------

/// min t with t I - A psd is the largest eigenvalue of A.
void largest_eigenvalue() {
    const Tensor A({{2.0, 1.0, 0.0}, {1.0, 2.0, 1.0}, {0.0, 1.0, 2.0}});
    SemidefVariables v(A, 1);
    const Tensor t = v.scalar();
    const SemidefProgResult r =
        semidefprog(v.minimize(t, {{t.multiply(Tensor::eye(3)) - v.constant(A)}}));
    check_value(r, 2.0 + std::sqrt(2.0), "largest eigenvalue");
    check(close(SemidefVariables::value(t, r), Tensor({{r.fval}}), 1e-12), "value: t");
    check(r.violation == 0.0 && r.dual_blocks.size() == 1 && r.dual_blocks[0].size() == 9,
          "largest eigenvalue: feasible, one multiplier");
}

/// The relaxation of the largest cut, min sum_i y_i / 4 with diag(y) - L psd, L the Laplacian: 9/4
/// for the triangle, (25 + 5 sqrt(5)) / 8 for the 5-cycle.
void largest_cut() {
    const auto cut = [](int64_t n, const Edges &edges) {
        std::vector<double> L(std::size_t(n * n), 0.0);
        for (const auto &[i, j] : edges) {
            L[std::size_t(i * n + i)] += 1.0;
            L[std::size_t(j * n + j)] += 1.0;
            L[std::size_t(i * n + j)] -= 1.0;
            L[std::size_t(j * n + i)] -= 1.0;
        }
        SemidefVariables v(Tensor::zeros({1}), n);
        const Tensor y = v.matrix(n, 1);
        const Tensor D = y.multiply(Tensor::eye(n));
        return semidefprog(
            v.minimize(y.sum(1, true) * 0.25, {{D - v.constant(Tensor::from_data(L, {n, n}))}}));
    };
    check_value(cut(3, {{0, 1}, {1, 2}, {2, 0}}), 2.25, "largest cut of the triangle");
    check_value(cut(5, kCycle5), (25.0 + 5.0 * std::sqrt(5.0)) / 8.0, "largest cut of the cycle");
}

/// The Lovasz number of the 5-cycle, min t with t I - J + sum_e y_e E_e psd, is sqrt(5).
void lovasz_number() {
    SemidefVariables v(Tensor::zeros({1}), 6);
    const Tensor t = v.scalar();
    Tensor F = t.multiply(Tensor::eye(5)) - v.constant(Tensor::ones({5, 5}));
    for (const auto &[i, j] : kCycle5) {
        F = F + v.scalar().multiply(edge(5, i, j));
    }
    check_value(semidefprog(v.minimize(t, {{F}})), std::sqrt(5.0), "Lovasz number");
}

/// The least ellipsoid |A p + b| <= 1 around points: around the cube of dimension 3 the ball of
/// radius sqrt(3), around a regular simplex with corners at distance 1 the unit ball.
void least_ellipsoid() {
    const auto around = [](const Tensor &points) {
        const int64_t n = points.shape()[1], p = points.shape()[0];
        SemidefVariables v(points, n * (n + 1) / 2 + n);
        const Tensor A = v.symmetric(n), b = v.matrix(n, 1);
        std::vector<SemidefBlock> blocks = {{A, 1.0}};
        for (int64_t i = 0; i < p; ++i) {
            const Tensor r = A.matmul(points.slice(0, i, i + 1).matrix_transpose()) + b;
            blocks.push_back({block_matrix({{v.constant(Tensor::eye(n)), r},
                                            {r.matrix_transpose(), v.constant(Tensor({{1.0}}))}})});
        }
        const SemidefProgResult r = semidefprog(v.minimize({}, blocks));
        check(close(SemidefVariables::value(b, r), Tensor::zeros({n, 1}), 1e-6), "center 0");
        return std::make_pair(r, SemidefVariables::value(A, r));
    };
    // the cube
    std::vector<double> corners;
    for (int i = 0; i < 8; ++i) {
        for (int k = 0; k < 3; ++k) {
            corners.push_back((i >> k) & 1 ? 1.0 : -1.0);
        }
    }
    const auto [cube, A] = around(Tensor::from_data(corners, {8, 3}));
    check_value(cube, 1.5 * std::log(3.0), "ellipsoid of the cube");
    check(close(A, Tensor::eye(3) * (1.0 / std::sqrt(3.0)), 1e-6), "ellipsoid of the cube: A");
    // the simplex
    const double s = 1.0 / std::sqrt(3.0);
    const auto [simplex, B] = around(Tensor({{s, s, s}, {s, -s, -s}, {-s, s, -s}, {-s, -s, s}}));
    check_value(simplex, 0.0, "ellipsoid of the simplex");
    check(close(B, Tensor::eye(3), 1e-6), "ellipsoid of the simplex: A");
}

/// A linear program with an inequality and an equality: min x + 2 y, x + y = 1, x <= 0.25, y >= 0.
void linear_rows() {
    SemidefProg p;
    p.n = 2;
    p.c = Tensor({1.0, 2.0});
    p.Aineq = Tensor({{1.0, 0.0}, {0.0, -1.0}});
    p.bineq = Tensor({0.25, 0.0});
    p.Aeq = Tensor({{1.0, 1.0}});
    p.beq = Tensor({1.0});
    const SemidefProgResult r = semidefprog(p);
    check_value(r, 1.75, "linear program");
    check(std::abs(r.dual_ineq[0] - 1.0) < 1e-6 && std::abs(r.dual_ineq[1]) < 1e-6 &&
              std::abs(r.dual_eq[0] + 2.0) < 1e-6,
          "linear program: the multipliers");
}


// No solution -------------------------------------------------------------------------------------

/// Infeasible: [x, 1; 1, -x] is never psd; contradicting rows; contradicting equalities. The
/// multipliers of value 1 annihilate every variable.
void infeasible() {
    SemidefVariables v(Tensor::zeros({1}), 1);
    const Tensor x = v.scalar(), one = v.constant(Tensor({{1.0}}));
    const SemidefProgResult r =
        semidefprog(v.minimize(x, {{block_matrix({{x, one}, {one, x * -1.0}})}}));
    check(r.status == Status::infeasible, "infeasible: a block");
    const std::vector<double> &Z = r.dual_blocks[0];
    check(std::abs(Z[0] - Z[3]) < 1e-6 && std::abs(-2.0 * Z[1] - 1.0) < 1e-6,
          "infeasible: the certificate");

    // x <= 0 and x >= 1
    SemidefProg rows;
    rows.n = 1;
    rows.Aineq = Tensor({{1.0}, {-1.0}});
    rows.bineq = Tensor({0.0, -1.0});
    check(semidefprog(rows).status == Status::infeasible, "infeasible: rows");

    // x = 1 and 2 x = 1
    SemidefProg equal;
    equal.n = 1;
    equal.Aeq = Tensor({{1.0}, {2.0}});
    equal.beq = Tensor({1.0, 1.0});
    const SemidefProgResult q = semidefprog(equal);
    check(q.status == Status::infeasible && std::abs(q.dual_eq[0] + 2.0 * q.dual_eq[1]) < 1e-10 &&
              std::abs(q.dual_eq[0] + q.dual_eq[1] + 1.0) < 1e-10,
          "infeasible: equalities");
}

/// Unbounded: the cost falls along x, along a variable in no constraint, or by a growing
/// determinant.
void unbounded() {
    SemidefVariables v(Tensor::zeros({1}), 2);
    const Tensor x = v.scalar(), y = v.scalar();
    const SemidefProgResult r = semidefprog(v.minimize(x * -1.0, {{x}, {y}}));
    check(r.status == Status::unbounded && r.x[0] > 0.0 && r.x[1] > -1e-6, "unbounded: a ray");
    const SemidefProgResult s = semidefprog(v.minimize(x + y, {{x}}));
    check(s.status == Status::unbounded && s.x[1] < 0.0, "unbounded: a free variable");
    check(semidefprog(v.minimize({}, {{x, 1.0}, {y}})).status == Status::unbounded,
          "unbounded: a determinant");
}

/// Wrong shapes and weights, too many variables; with the checks off a program still solves.
void refused() {
    SemidefVariables v(Tensor::zeros({1}), 1);
    const Tensor x = v.scalar();
    check(raises([&] { v.scalar(); }, Error::wrong_value), "refused: a variable too many");
    SemidefProg p = v.minimize(x, {{x}});
    check(raises(
              [&] {
                  SemidefProg q = p;
                  q.n = 2;
                  semidefprog(q);
              },
              Error::dimension_mismatch),
          "refused: the number of variables");
    // a weight and rows that do not fit
    check(raises([&] { semidefprog(v.minimize(x, {{x, -1.0}})); }, Error::wrong_value),
          "refused: a negative weight");
    check(raises(
              [&] {
                  SemidefProg q = p;
                  q.Aeq = Tensor({{1.0}});
                  semidefprog(q);
              },
              Error::dimension_mismatch),
          "refused: rows without right-hand sides");
    const ChecksScope off(false);
    check_value(semidefprog(p), 0.0, "checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    largest_eigenvalue();
    largest_cut();
    lovasz_number();
    least_ellipsoid();
    linear_rows();
    infeasible();
    unbounded();
    refused();
    return test::finish("semidefprog");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
