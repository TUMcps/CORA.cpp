// intersect - the intersection of a constrained zonotope with a set
//
// The intersection is exact. For a constrained zonotope, a zonotope and an interval one equality
// per dimension makes the points agree, c + G x = c2 + G2 x2; the factors of both sets stay, each
// with its constraints, and the result has no zero rows and generators (compact). A polytope adds
// its equalities as constraints, and each inequality a'x <= b the constraint a'(c + G x) + s r = m
// with a new factor s, where [m - r, m + r] = [min a'x, b]; a halfspace that holds the set is
// skipped for a constrained hyperplane. The result keeps the new factors. Not a batch for a
// polytope.
//
// Syntax:
//           cZres = cz.intersect(S);
//           cZres = cz.intersect(Z);
//           cZres = cz.intersect(I);
//           cZres = cz.intersect(P);
//
// Inputs:
//           cz - constrained zonotope of dimension n
//           S - constrained zonotope of dimension n
//           Z - zonotope of dimension n
//           I - interval of dimension n
//           P - polytope of dimension n
//
// Outputs:
//           cZres - the intersection as a constrained zonotope
//
// See also: con_intersect, compact, Zonotope::intersect
//
// References:
//    [1] J. K. Scott, D. M. Raimondo, G. R. Marseglia, R. D. Braatz. "Constrained zonotopes: a new
//        tool for set-based estimation and fault detection", Automatica 69, 2016, pp. 126-136.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Dmitry Grebenyuk, Niklas Kochdumper, Viktor Kotsev, Mark Wetzlinger
// CORA: contSet/@conZonotope/and_.m
// CORA: contSet/@polytope/and_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/con_zonotope/private/priv.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "global/blocks.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Two constrained zonotopes -----------------------------------------------------------------------

/// Raises if the intersection is refused: the sets must have the same dimension.
void aux_check_inputs(const ConZonotope &cz, const ConZonotope &S) {
    if (S.dim() == cz.dim()) {
        return;
    }
    CORA_FAIL(Error::dimension_mismatch, "intersect: the sets differ in dimension, " +
                                             std::to_string(cz.dim()) + " and " +
                                             std::to_string(S.dim()));
}

/// The intersection of two sets: the agreement rows of the images c + G x, without zeros.
ConZonotope aux_intersection(const ConZonotope &cz, const ConZonotope &S) {
    return priv_compact(priv_agreement(cz, S, cz.c(), cz.generators()));
}

/// The rows of R (rows, cols) as row-major host values; zero rows give none.
std::vector<double> aux_rows(const Tensor &R) {
    return R.shape()[0] == 0 ? std::vector<double>{} : R.data();
}


// A polytope --------------------------------------------------------------------------------------

/// The intersection with {x | A x <= b, Ae x = be}: the equalities as constraints, then each
/// inequality with a factor of its own (bounds as in the docstring of the file).
ConZonotope aux_intersection(const ConZonotope &cz, const Polytope &P) {
    const Polytope::Constraints H = P.constraints();
    const bool hyperplane = P.representsa("conHyperplane", numerics::kGuardHyperplane);
    const int64_t n = cz.dim();
    ConZonotope out = cz;
    if (H.Ae.shape()[0] > 0) {
        // Ae (c + G x) = be for the factors x, below the rows of the set
        const Polytope rows = Polytope::equalities(
            H.Ae.matmul(cz.generators().matrix_transpose()),
            (H.be.expand_dims(-1) - H.Ae.matmul(cz.c().expand_dims(-1))).squeeze(-1));
        out = ConZonotope(cz.c(), cz.generators(), cz.factor_polytope().stack_rows(rows));
    }
    // a constrained hyperplane takes the bounds from the set so far, else from the set after Ae
    const HostConZonotope base = priv_host_con_zonotope(out);
    const std::vector<double> rows = aux_rows(H.A), offsets = aux_rows(H.b);
    for (std::size_t i = 0; i < offsets.size(); ++i) {
        const std::vector<double> a(rows.begin() + std::ptrdiff_t(i * n),
                                    rows.begin() + std::ptrdiff_t((i + 1) * n));
        const auto range = priv_range(hyperplane ? priv_host_con_zonotope(out) : base, a);
        if (!range) {
            return ConZonotope::empty(n); // the set is already empty
        }
        const double lb = range->first, ub = offsets[i];
        if (lb > ub) {
            return ConZonotope::empty(n); // beyond the halfspace (CORA would keep lb)
        }
        if (hyperplane && range->second <= ub + numerics::kGuardContains) {
            continue; // it holds
        }
        // a'(c + G x) + s (lb - ub) / 2 = (ub + lb) / 2 with the new factor s in [-1, 1]
        const Tensor a_row = Tensor::like(out.c().expand_dims(-1), a, {1, n});
        const Tensor slack = out.c().expand_dims(-1).full_like({1, 1}, 0.5 * (lb - ub));
        const Polytope row = Polytope::equalities(
            Tensor::concat({a_row.matmul(out.generators().matrix_transpose()), slack}, -1),
            (out.c().expand_dims(-1).full_like({1, 1}, 0.5 * (ub + lb)) -
             a_row.matmul(out.c().expand_dims(-1)))
                .squeeze(-1));
        // the new factor s scales no generator and is free in the rows of the set
        const Tensor G =
            Tensor::concat({out.generators(), zeros_block(out.generators(), 1, n)}, -2);
        const Polytope F = out.factor_polytope();
        out = ConZonotope(out.c(), G, F.lift(F.dim() + 1).stack_rows(row));
    }
    return out;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConZonotope::intersect are wrong.
void aux_check_inputs(const ConZonotope &self, const Polytope &P, const Tensor &c) {
    priv_check_polytope(self, P, c, "intersect", "with a polytope, a single set, not a batch");
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConZonotope ConZonotope::intersect(const ConZonotope &S) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, S);
    }

    // 1. the intersection
    return aux_intersection(*this, S);
}

// a zonotope and an interval enter as constrained zonotopes without constraints
ConZonotope ConZonotope::intersect(const Zonotope &Z) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, ConZonotope(Z));
    }

    // 1. a zonotope is a set without constraints
    const ConZonotope S(Z);
    // 2. the intersection
    return aux_intersection(*this, S);
}

ConZonotope ConZonotope::intersect(const Interval &I) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, ConZonotope(I));
    }

    // 1. an interval is a set without constraints
    const ConZonotope S(I);
    // 2. the intersection
    return aux_intersection(*this, S);
}

// a polytope: one set of its dimension
ConZonotope ConZonotope::intersect(const Polytope &P) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, P, c_);
    }

    // 1. the intersection
    return aux_intersection(*this, P);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
