// contains - whether a zonotope contains a zonotope or an interval
//
// Without a tolerance a true is a proof, decided exactly (priv_contains_facets): if every generator
// of Z lies on one axis, by rows; else for "exact:polymax", and for "exact" below dimension 4, by
// the facet normals of Z. A zonotope that is not full-dimensional and no box holds nothing there.
// A given tol, "exact:venum", "exact" from dimension 4 on and "approx" (the sufficient test [1])
// are decided in rounded arithmetic by priv_contains_rounded, outside the proof. Not for a batch.
// A NaN, or an infinite entry other than the end of an interval, is Error::reach_set_explosion.
// Points and matrices are in contains_points.
//
// Syntax:
//           res = Z.contains(S, method, tol);
//           res = Z.contains(I, method, tol);
//
// Inputs:
//           Z - a zonotope of dimension n, not a batch
//           S - a zonotope of dimension n
//           I - an interval of dimension n
//           method - how containment is decided (optional):
//             "exact" (default)    exact
//             "exact:venum"        exact, by the vertices of S
//             "exact:polymax"      exact, by the support values of S along the facets of Z
//             "approx"             sufficient, up to tol: false does not say that S is not in Z [1]
//             "approx:st"          as "approx"
//             "approx:stDual"      Error::not_supported
//             "sampling"           Error::not_supported
//             "sampling:primal"    Error::not_supported
//             "sampling:dual"      Error::not_supported
//             "opt"                Error::not_supported
//           tol - how far a set may lie outside, and how flat Z may be; optional, default 0: a true
//             is then a proof on the exact routes
//
// Outputs:
//           res - whether S or I lies in Z
//
// See also: boundary_point, Interval::contains
//
// References:
//    [1] S. Sadraddini, R. Tedrake. "Linear encodings for polytope containment problems", CDC
//        2019.
//    [2] A. Kulmburg, M. Althoff. "On the co-NP-completeness of the zonotope containment problem",
//        European Journal of Control, 2021.
//    [3] A. Kulmburg, L. Schaefer, M. Althoff. "Approximability of the containment problem for
//        zonotopes and ellipsotopes", IEEE TAC, 2025.
//    [4] A. Kulmburg, I. Brkan, M. Althoff. "Search-based and stochastic solutions to the zonotope
//        and ellipsotope containment problems", ECC 2024.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       03-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Niklas Kochdumper, Adrian Kulmburg, Ivan Brkan
// CORA: contSet/@zonotope/contains_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/format.h"
#include "global/scalar_interval.h"
#include "sets/cont_set/private/priv_check_finite.h"
#include "sets/zonotope/private/priv.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A zonotope that contains the bounded interval I: its radius rounded up to reach both ends.
HostZonotope aux_around(const Interval &I) {
    const std::vector<double> c = I.center().data(), lo = I.inf().data(), hi = I.sup().data();
    std::vector<std::size_t> axes;
    std::vector<double> radius;
    for (std::size_t i = 0; i < c.size(); ++i) {
        const double r =
            std::max(cora::detail::sub_up(hi[i], c[i]), cora::detail::sub_up(c[i], lo[i]));
        if (r > 0) {
            axes.push_back(i);
            radius.push_back(r);
        }
    }
    HostZonotope Z{int64_t(c.size()), int64_t(axes.size()), c, {}};
    Z.G.assign(c.size() * axes.size(), 0.0);
    for (std::size_t j = 0; j < axes.size(); ++j) {
        Z.G[axes[j] * axes.size() + j] = radius[j];
    }
    return Z;
}

// Sets --------------------------------------------------------------------------------------------

/// Whether the zonotope contains the zonotope S: at tol 0 by an exact test, where there is one.
bool aux_contains_zonotope(const Zonotope &Z, const Zonotope &S, const std::string &method,
                           double tol) {
    if (tol == 0) {
        const std::optional<std::vector<double>> exact =
            priv_contains_exactly(Z, {priv_host_zonotope(S.compact("zeros", 0.0))}, method);
        if (exact) {
            return (*exact)[0] != 0;
        }
    }
    return priv_contains_set_rounded(Z, S, method, tol);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::contains are wrong.
void aux_check_inputs(const Zonotope &self, const Tol &tol_arg, const Tensor &c, const Zonotope &S,
                      const std::string &method) {
    check_tol(tol_arg, c.dtype());
    // the dimensions, then the batch and the method
    priv_check_zonotopes(self, S);
    priv_check_contains(c.ndim() != 1 || S.center().ndim() != 1, method, false);
}

/// Raises if the inputs of Zonotope::contains are wrong.
void aux_check_inputs(const Zonotope &self, const Tol &tol_arg, const Tensor &c, const Interval &I,
                      const std::string &method) {
    check_tol(tol_arg, c.dtype());
    priv_check_box(self, I, "contains");
    priv_check_contains(c.ndim() != 1 || I.inf().ndim() != 1, method, false);
}

} // namespace


// ===========================================  MAIN  =========================================== //

/// Raises if the call is refused: a batch, a method not known for the operand (points or a
/// set) or not supported.
void priv_check_contains(bool batch, const std::string &method, bool points) {
    if (batch) {
        CORA_FAIL(Error::not_supported, "a linear program per set: it supports a single "
                                        "zonotope, not a batch");
    }
    const bool for_sets = method == "approx:st" || method == "approx:stDual" ||
                          method == "sampling" || method == "sampling:primal" ||
                          method == "sampling:dual" || method == "opt";
    const bool known = method == "exact" || method == "exact:venum" || method == "exact:polymax" ||
                       method == "approx" || (!points && for_sets);
    if (!known) {
        CORA_FAIL(Error::no_specific_alg, "no algorithm '" + method + "' for this set");
    }
    if (method == "approx:stDual" || method == "opt" || method.rfind("sampling", 0) == 0) {
        CORA_FAIL(Error::not_supported, "the method '" + method + "' is not supported");
    }
}

bool Zonotope::contains(const Zonotope &S, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, c_, S, method);
    }

    // 1. a NaN or an infinite entry has no answer
    priv_check_finite(*this);
    priv_check_finite(S);
    // 2. tolerance: exact unless the caller, or a ToleranceScope, gives one
    const double tol = resolve_tol(tol_arg || current_tolerance() ? tol_arg : Tol(0.0), c_.dtype());
    // 3. containment
    return aux_contains_zonotope(*this, S, method, tol);
}

bool Zonotope::contains(const Interval &I, const std::string &method, Tol tol_arg) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, tol_arg, c_, I, method);
    }

    // 1. a NaN or an infinite entry has no answer
    priv_check_finite(*this);
    priv_check_finite(I);
    // 2. tolerance: exact unless the caller, or a ToleranceScope, gives one
    const double tol = resolve_tol(tol_arg || current_tolerance() ? tol_arg : Tol(0.0), c_.dtype());
    // 3. a zonotope is bounded, an interval with an infinite end is not
    if (!priv_all_finite(I.inf()) || !priv_all_finite(I.sup())) {
        return false;
    }
    // 4. at tol 0 an exact test of a zonotope that contains the interval
    if (tol == 0) {
        const std::optional<std::vector<double>> exact =
            priv_contains_exactly(*this, {aux_around(I)}, method);
        if (exact) {
            return (*exact)[0] != 0;
        }
    }
    // 5. else the interval as the zonotope of its axes
    return priv_contains_set_rounded(*this, I.zonotope(), method, tol);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
