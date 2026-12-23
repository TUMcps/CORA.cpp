// priv_full_dim - whether a polytope has an interior: numerically, or by the slack of halfspaces
//
// Numerical: vertices and one-dimensional sets by their span (is_full_dim_subspace); a halfspace
// set without equalities if no pair of opposite rows is flat or empty and the largest slack of all
// rows is positive, half the solver's slack checked at its point in exact arithmetic where the
// answers are checked (linprog_checked). priv_polytope_full_dim_halfspaces is that test for
// halfspaces of any dimension. Not a batch.
//
// Syntax:
//           bool res = priv_polytope_full_dim_tolerance(P);
//           bool res = priv_polytope_full_dim_tolerance(P, tol);
//           bool res = priv_polytope_full_dim_halfspaces(P, tol);
//
// Inputs:
//           P - polytope of dimension n, not a batch
//           tol - the rank tolerance and that of flat opposite rows; optional, default: the
//             repository tolerance
//
// Outputs:
//           res - whether the interior is nonempty
//
// See also: Polytope::is_full_dim, Polytope::is_full_dim_subspace

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       06-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA.cpp: coracpp/polytope/full_dim_tolerance

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/linprog.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "cora/sets/polytope/polytope.h"
#include "global/exact_rational.h"
#include "sets/polytope/private/priv.h"

#include <cstddef>
#include <limits>
#include <optional>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();


// The halfspace tests -----------------------------------------------------------------------------

/// Whether the rows have an anti-parallel pair that is flat or empty (a test on the
/// normalized rows): a x <= b and -a x <= c with -c >= b.
bool aux_flat_pair(HostH H, double tol) {
    priv_normalize_rows(H);
    for (std::size_t r = 0; r < H.A.size(); ++r) {
        for (std::size_t c = 0; c < r; ++c) {
            if (!within_tol(priv_dot(H.A[r], H.A[c]), -1.0, machine_eps())) {
                continue;
            }
            if (-H.b[c] > H.b[r] || within_tol(-H.b[c], H.b[r], tol)) {
                return true;
            }
        }
    }
    return false;
}

/// Whether every row keeps the slack s at x: a_i'x + s <= b_i in exact arithmetic.
bool aux_slack_holds(const HostH &H, const Row &x, double s) {
    for (std::size_t i = 0; i < H.A.size(); ++i) {
        ExactRational lhs = ExactRational::from_double(s);
        for (std::size_t j = 0; j < x.size(); ++j) {
            lhs = lhs + ExactRational::from_double(H.A[i][j]) * ExactRational::from_double(x[j]);
        }
        if (!(lhs <= ExactRational::from_double(H.b[i]))) {
            return false;
        }
    }
    return true;
}

/// The program of the largest common slack t of A x + t <= b in the variables (x, t), 0 <= t.
LinProg aux_slack_program(const HostH &H) {
    LinProg lp;
    lp.n = int(H.n + 1);
    lp.f.assign(std::size_t(lp.n), 0.0);
    lp.f[std::size_t(H.n)] = -1.0;
    for (Row row : H.A) {
        row.push_back(1.0);
        lp.Aineq.insert(lp.Aineq.end(), row.begin(), row.end());
    }
    lp.bineq = H.b;
    lp.lb.assign(std::size_t(lp.n), -kInf);
    lp.lb[std::size_t(H.n)] = 0.0;
    return lp;
}

/// Whether a halfspace set without equalities has an interior: the largest common slack t <= limit
/// of A x + t <= b is positive, proved (linprog_checked) by half the solver's slack at its point x
/// in exact arithmetic. Where the solver finds no bound on t, the limit 1 gives the point.
bool aux_slack_positive(const HostH &H, double limit = kInf) {
    LinProg lp = aux_slack_program(H);
    lp.ub.assign(std::size_t(lp.n), kInf);
    lp.ub[std::size_t(H.n)] = limit;
    const LinProgResult r = linprog(lp, false);
    // no bound on the slack: a point with the slack 1 shows it
    if (r.status == LinProgResult::Status::unbounded) {
        return limit == kInf && aux_slack_positive(H, 1.0);
    }
    if (r.status != LinProgResult::Status::optimal || r.x.size() != std::size_t(lp.n)) {
        return false;
    }
    // a slack beyond the tolerance, half of it kept by every row at the solver's point
    const Row x(r.x.begin(), r.x.begin() + std::ptrdiff_t(H.n));
    return !within_tol(0.0, r.fval, numerics::kPolytopeFullDim) && r.fval < 0.0 &&
           (!linprog_checked() || aux_slack_holds(H, x, -0.5 * r.fval));
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool priv_polytope_full_dim_tolerance(const Polytope &P, double tol) {
    // 1. vertices and lines: by the subspace
    if (P.is_v_rep() || P.dim() == 1) {
        return P.is_full_dim_subspace(tol).first;
    }
    // 2. the halfspaces
    return priv_polytope_full_dim_halfspaces(P, tol);
}

bool priv_polytope_full_dim_tolerance(const Polytope &P) {
    // 1. at the default tolerance
    return priv_polytope_full_dim_tolerance(
        P, resolve_tol(std::nullopt, (P.is_h_rep() ? P.A() : P.V()).dtype()));
}

bool priv_polytope_full_dim_halfspaces(const Polytope &P, double tol) {
    // 1. the halfspaces; an exactly zero row 0 <= b would cap the slack of the program at b
    HostH H = priv_host_h(P.constraints());
    // 2. such rows go; one that no point satisfies leaves no set
    if (priv_compact_zeros(H, 0.0)) {
        return false;
    }
    // 3. equalities leave no interior; else opposite rows must not touch and some slack must remain
    return H.Ae.empty() && !aux_flat_pair(H, tol) && aux_slack_positive(H);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
