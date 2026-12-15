// rescale - a constrained polynomial zonotope on the contracted domain of its factors
//
// The constraints cut the domain [-1, 1]^p of the factors: a contractor (the method) shrinks it
// to an interval D that still holds every factor value that satisfies them. Every factor a_k is
// then replaced by center(D_k) + rad(D_k) a_k (get_subset), so that it ranges over [-1, 1]
// again; the generators and the constraints are rewritten, and the equal exponents merge
// (compact). The set stays the same, only the factors have less slack, which tightens the
// enclosures that ignore the constraints (interval, zonotope). Without constraints nothing
// changes.
//
// Syntax:
//           S = cPZ.rescale();
//           S = cPZ.rescale(method);
//
// Inputs:
//           cPZ - a constrained polynomial zonotope of dimension n
//           method - the contractor of the domain (optional):
//             "forwardBackward" (default)   forward-backward propagation
//             "linearize"                   the linearized constraints
//             "polynomial"                  the polynomial in each factor
//             "interval"                    interval Newton
//             "all"                         all of them
//
// Outputs:
//           S - the same set on the contracted domain; Error::empty_set if the contractor shows
//             that no factor value satisfies the constraints
//
// Guarantee: exact
//
// See also: get_subset, zonotope, compact

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conPolyZono/rescale.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/interval/interval.h"
#include "sets/con_poly_zono/private/priv.h"
#include "sets/poly_zonotope/private/priv.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Steps -------------------------------------------------------------------------------------------

/// The set with every factor restricted to its interval of D (the factors in the order of ids),
/// the equal exponents merged after each.
ConPolyZono aux_restrict(const ConPolyZono &S, const Interval &D) {
    const std::vector<double> lo = D.inf().data(), hi = D.sup().data();
    const std::vector<int64_t> &ids = S.ids();
    ConPolyZono out = S;
    for (std::size_t k = 0; k < ids.size(); ++k) {
        // a factor that compact dropped no generator reads any more
        if (priv_find_id(out.ids(), ids[k]) < 0 || (lo[k] == -1.0 && hi[k] == 1.0)) {
            continue;
        }
        const Interval val(D.inf().slice(0, int64_t(k), int64_t(k) + 1),
                           D.sup().slice(0, int64_t(k), int64_t(k) + 1));
        out = out.get_subset(ids[k], val).compact();
    }
    return out;
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the method of rescale is unknown.
void aux_check_inputs(const std::string &method) {
    const std::vector<std::string> known = {"forwardBackward", "linearize", "polynomial",
                                            "interval", "all"};
    if (!(std::find(known.begin(), known.end(), method) != known.end())) {
        CORA_FAIL(Error::wrong_value, "unknown method '" + method + "'");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConPolyZono ConPolyZono::rescale(const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(method);
    }

    // 1. no constraint: nothing to contract
    if (A().shape()[0] == 0) {
        return *this;
    }
    // 2. the domain of the factors contracted by the constraints
    const std::optional<Interval> D =
        priv_contract_poly(A(), b(), constraint_exponents(), int64_t(ids().size()), method);
    // 3. no factor value left: the set is empty
    if (!D) {
        CORA_FAIL(Error::empty_set, "the constraints leave no point of the domain");
    }
    // 4. every factor on its part of the domain
    return aux_restrict(*this, *D);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
