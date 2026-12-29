// priv_program - the programs over the points of a spectrahedral shadow
//
// A block of size 1 of the inequality is a linear row, so that the programs of a polytopic shadow
// are linear and go to linprog; the others go to semidefprog. Diagonal entries that are 0 for all
// variables turn their rows into equalities, and two opposite rows are one equality, so that the
// program keeps interior points.
//
// Syntax:
//           ShadowOptimum r = priv_minimize(A, lp);
//           ShadowSupport s = priv_support(S, d);
//           std::optional<std::vector<double>> beta = priv_feasible(S);
//
// Inputs:
//           A - the matrices of the inequality, (m + 1, k, k)
//           lp - the cost and the rows in (beta, further variables), lp.n >= m
//           S - a spectrahedral shadow
//           d - a direction (n)
//
// Outputs:
//           r - the status, the point and the values of the program
//           s - the largest d'x over S and where it is taken
//           beta - variables that solve the inequality, none for the empty set
//
// See also: cora/global/semidefprog.h, cora/global/linprog.h

// Authors:       Claude Sonnet 5.6, Claude Opus 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/private/priv_findFeasiblePointSpectrahedron.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "sets/polytope/private/priv.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace cora::sets {

/// The linear rows of the inequality of a shadow in its variables.
struct ShadowRows {
    /// The rows: A beta <= b, Ae beta = be.
    HostH H;
    /// Whether they are all of the inequality: no block of size 2 and more is left.
    bool linear = false;
};

/// The rows into which the inequality A splits; one that cannot hold is kept.
ShadowRows priv_shadow_rows(const Tensor &A);

/// The program of the rows, without a cost.
LinProg priv_shadow_program(const ShadowRows &rows);

/// The answer of a program over the variables of a shadow.
struct ShadowOptimum {
    /// Whether the program has a point, and a least cost.
    enum class Status { optimal, infeasible, unbounded };
    /// How it ended.
    Status status = Status::infeasible;
    /// The point, if optimal.
    std::vector<double> x;
    /// The cost at x.
    double value = 0.0;
    /// A lower bound of the cost of every point: the dual value, less the error of the multipliers.
    double lower = 0.0;
    /// The multipliers of the equalities of lp.
    std::vector<double> dual_eq;
};

/// The least lp.f'x over the x = (beta, z) that solve the inequality A in beta and the rows of lp.
/// Error::solver_issue if the solver has no answer that passes its check.
ShadowOptimum priv_minimize(const Tensor &A, LinProg lp);

/// The least distance t in the infinity norm of a point of S from p, over (beta, t).
ShadowOptimum priv_shadow_nearest(const SpectraShadow &S, const std::vector<double> &p);

/// The largest d'x over a shadow.
struct ShadowSupport {
    /// The bound, enlarged by the error of the solver; -inf for the empty set, +inf if unbounded.
    double value = 0.0;
    /// The point where it is taken (n), empty if there is none.
    std::vector<double> x;
    /// The variables of the point (m).
    std::vector<double> beta;
};

/// The largest d'x over S.
ShadowSupport priv_support(const SpectraShadow &S, const std::vector<double> &d);

/// Variables that solve the inequality of S, none if S is empty.
std::optional<std::vector<double>> priv_feasible(const SpectraShadow &S);

/// The point c + G' beta of S.
std::vector<double> priv_point(const SpectraShadow &S, const std::vector<double> &beta);

/// The entries of a tensor, detached; Error::not_supported if it needs a gradient: the solution of
/// a program has none.
std::vector<double> priv_host(const Tensor &t);

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
