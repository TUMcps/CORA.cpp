// semidefprog - semidefinite programs with log det terms: the problem, the solver, the variables
//
// Solves  min c'x - sum_j w_j log det F_j(x)  s.t.  F_j(x) = F_j0 + sum_i x_i F_ji psd,
// Aineq x <= bineq,  Aeq x = beq  for the small dense programs of set computations (about 100
// variables, blocks up to size 50). An affine matrix F(x) (r, s) is one tensor (n + 1, r, s): the
// constant first, then the coefficient of every variable. So sums, transposes, concatenations and
// products with constant matrices of affine matrices are those of the tensors.
//
// Syntax:
//           SemidefVariables v(like, 4);
//           Tensor P = v.symmetric(2), t = v.scalar();
//           SemidefProg p = v.minimize(t, {{P - v.constant(Q)}, {t.multiply(I) - P}});
//           SemidefProgResult r = semidefprog(p);
//           Tensor P_star = v.value(P, r);
//
// Outputs:
//           r - status, x, the value and the multipliers; "optimal" only if x and the multipliers
//             pass the check of the residuals and the gap in the data of the program (floating
//             point: x may violate a constraint by r.violation)
//
// See also: linprog

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp: coracpp/global/semidefprog

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"

#include <cstdint>
#include <limits>
#include <vector>

namespace cora {

/// One constraint F(x) psd of a semidefinite program.
struct SemidefBlock {
    Tensor F;             ///< (n + 1, s, s), symmetric: the constant, then the variables' matrices
    double log_det = 0.0; ///< the weight w >= 0 of -w log det F(x) in the cost
};

/// A semidefinite program in x (n); an undefined tensor means no cost or no such constraint.
struct SemidefProg {
    int64_t n = 0;                    ///< number of variables
    Tensor c;                         ///< cost (n)
    std::vector<SemidefBlock> blocks; ///< the matrices that must be positive semidefinite
    Tensor Aineq, bineq;              ///< (m_ineq, n) and (m_ineq)
    Tensor Aeq, beq;                  ///< (m_eq, n) and (m_eq)
};

/// The answer of semidefprog.
struct SemidefProgResult {
    /// How the solver ended.
    enum class Status {
        /// x and the multipliers pass the check: the value is optimal up to the gap.
        optimal,
        /// No feasible point: the multipliers are a certificate, scaled to the value 1.
        infeasible,
        /// Feasible, and the cost falls without end along x, a direction here.
        unbounded,
        /// No answer passed its check.
        not_solved,
    };
    /// How the solver ended.
    Status status = Status::not_solved;
    /// The point (n): the solution; the direction if unbounded; the last iterate if not solved.
    std::vector<double> x;
    /// The value of the cost at x; NaN unless optimal.
    double fval = std::numeric_limits<double>::quiet_NaN();
    /// The value of the dual program at the multipliers, at most the cost of any feasible point.
    double dual = std::numeric_limits<double>::quiet_NaN();
    /// The multipliers Z_j (s, s) of the blocks, row-major, positive semidefinite.
    std::vector<std::vector<double>> dual_blocks;
    /// The multipliers of the inequalities, nonnegative.
    std::vector<double> dual_ineq;
    /// The multipliers of the equalities, free.
    std::vector<double> dual_eq;
    /// The largest violation of a constraint at x (the least eigenvalue, a row), 0 if none.
    double violation = std::numeric_limits<double>::infinity();
    /// The largest residual of c_i = sum_j <F_ji, Z_j> - (Aineq' lambda + Aeq' mu)_i, relative.
    double dual_residual = std::numeric_limits<double>::infinity();
};

/// Solves the program by a primal-dual interior-point method on the host. It does not raise for a
/// program without an answer that passes the check: the status is not_solved.
SemidefProgResult semidefprog(const SemidefProg &p);

/// The optimal answer of the program; Error::solver_issue if it has none.
SemidefProgResult semidefprog_optimal(const SemidefProg &p);


// Variables ---------------------------------------------------------------------------------------

/// The variables of a semidefinite program as affine matrices (n + 1, r, s), each call taking the
/// next of the n entries of x.
class SemidefVariables {
  public:
    /// n variables, with the data type, device and backend of like.
    SemidefVariables(const Tensor &like, int64_t n);

    /// A symmetric matrix (k, k) of k (k + 1) / 2 variables.
    Tensor symmetric(int64_t k);

    /// A matrix (r, s) of r s variables.
    Tensor matrix(int64_t r, int64_t s);

    /// One variable, as (n + 1, 1, 1); t.multiply(M) is its product with a constant matrix M.
    Tensor scalar();

    /// The constant matrix M (r, s) as an affine one.
    Tensor constant(const Tensor &M) const;

    /// The program that minimizes the expression e (n + 1, 1, 1), its constant left out, over the
    /// blocks; undefined e: any feasible point.
    SemidefProg minimize(const Tensor &e, std::vector<SemidefBlock> blocks) const;

    /// The value (r, s) of the affine matrix e at the solution.
    static Tensor value(const Tensor &e, const SemidefProgResult &r);

  private:
    Tensor like_;
    int64_t n_;
    int64_t next_ = 0;

    /// The matrix (r, s) whose entry k is the variable of the index of[k].
    Tensor place(const std::vector<int64_t> &of, int64_t r, int64_t s) const;
};

/// The matrix of the blocks given row by row, affine or not: a row's blocks share their height.
Tensor block_matrix(const std::vector<std::vector<Tensor>> &rows);

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
