// polytope - a polytope inside or around a spectrahedral shadow
//
// The support function in directions spread over the circle or the sphere. "inner": the hull of
// the points where d'x is largest. "outer": the halfspaces d'x <= rho(d), which hold the set.
// Directions without a largest value are left out; without any, the whole space. Dimensions 1 to 3.
// While the programs are checked (linprog_checked), the halfspaces are proved to hold the set, and
// a point is left out unless it is proved to be in the set up to the accuracy of the solver.
//
// Syntax:
//           Polytope P = S.polytope();
//           Polytope P = S.polytope(type);
//           Polytope P = S.polytope(type, splits);
//
// Inputs:
//           S - a spectrahedral shadow of dimension 1, 2 or 3
//           type - which polytope; optional:
//             "inner" (default)   the hull of the points of the boundary
//             "outer"             the halfspaces around the set
//           splits - the number of directions in the plane and in space; optional, default: 100
//
// Outputs:
//           P - the polytope; empty for the empty set
//
// See also: spectra_shadow

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   29-December-2026
// Reviewed:      ---

// CORA authors: Adrian Kulmburg
// CORA: contSet/@spectraShadow/polytope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/polytope/polytope.h"
#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/spectra_shadow/spectra_shadow.h"
#include "global/eq_point_set.h"
#include "sets/spectra_shadow/private/priv_exact_shadow.h"
#include "sets/spectra_shadow/private/priv_program.h"

#include <cmath>
#include <cstdint>
#include <numbers>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The directions, one per entry.
std::vector<std::vector<double>> aux_directions(int64_t n, int splits) {
    if (n == 1) {
        return {{1.0}, {-1.0}};
    }
    if (n == 2) {
        // linspace(0, 2 pi, splits)
        std::vector<std::vector<double>> circle;
        for (int k = 0; k < splits; ++k) {
            const double phi =
                splits == 1 ? 2.0 * std::numbers::pi : 2.0 * std::numbers::pi * k / (splits - 1);
            circle.push_back({std::cos(phi), std::sin(phi)});
        }
        return circle;
    }
    return splits == 0 ? std::vector<std::vector<double>>{} : eq_point_set(2, splits);
}


/// The directions with a largest value: the directions, the values and the points, row by row.
struct Bounds {
    std::vector<double> A, b, V;
};

/// Whether the point of s is proved to be in S up to the accuracy of the solver; checked programs
/// alone need this.
bool aux_is_inside(const SpectraShadow &S, const ShadowRows &rows, const ShadowSupport &s) {
    return !linprog_checked() || S.num_generators() == 0 ||
           priv_shadow_contains(S, rows, priv_shadow_hints(S, rows, s.beta), s.x,
                                priv_shadow_reach(s.x, 0.0));
}

/// The bounds of S in the directions, `inner` those with a point of the set.
Bounds aux_bounds(const SpectraShadow &S, const std::vector<std::vector<double>> &directions,
                  bool inner) {
    Bounds out;
    const ShadowRows rows = priv_shadow_rows(S.A());
    bool dropped = false;
    for (const std::vector<double> &d : directions) {
        const ShadowSupport s = priv_support(S, d);
        const bool kept = std::isfinite(s.value) && (!inner || aux_is_inside(S, rows, s));
        dropped = dropped || (std::isfinite(s.value) && !kept);
        if (kept) {
            out.A.insert(out.A.end(), d.begin(), d.end());
            out.b.push_back(s.value);
            out.V.insert(out.V.end(), s.x.begin(), s.x.end());
        }
    }
    if (dropped && out.b.empty()) {
        CORA_FAIL(Error::solver_issue,
                  std::string("no point of the shadow is proved to be in it: there is no polytope "
                              "inside"));
    }
    return out;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of SpectraShadow::polytope are wrong.
void aux_check_inputs(const std::string &type, int splits, int64_t n) {
    if (type != "inner" && type != "outer") {
        CORA_FAIL(Error::wrong_value, "type must be 'inner' or 'outer', got '" + type + "'");
    }
    if (splits < 0) {
        CORA_FAIL(Error::wrong_value, std::string("splits must be nonnegative"));
    }
    if (n < 1 || n > 3) {
        CORA_FAIL(Error::not_supported,
                  std::string("the polytope of a spectrahedral shadow is made in the dimensions "
                              "1, 2 and 3"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Polytope SpectraShadow::polytope(const std::string &type, int splits) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(type, splits, dim());
    }

    // 1. the empty set
    const int64_t n = dim();
    // 2. nothing to bound
    if (representsa("emptySet")) {
        return Polytope::empty(n);
    }
    // 3. the support function in every direction
    const Bounds found = aux_bounds(*this, aux_directions(n, splits), type == "inner");
    // 4. no direction is bounded
    if (found.b.empty()) {
        return Polytope::inf(n);
    }
    // 5. the halfspaces, or the hull of the points
    const auto rows = int64_t(found.b.size());
    // 6. by the type
    return type == "outer"
               ? Polytope(Tensor::like(c_, found.A, {rows, n}), Tensor::like(c_, found.b, {rows}))
               : Polytope(Tensor::like(c_, found.V, {rows, n}));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
