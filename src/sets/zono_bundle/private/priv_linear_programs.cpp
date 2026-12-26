// priv_linear_programs - the linear programs of a zonotope bundle on the host
//
// The emptiness of a bundle and the containment of a constrained zonotope in a zonotope are
// answered by the programs of the factor polytope of the constrained zonotope of the bundle; the
// exact disjointness of the members is in priv_common_point.
//
// Syntax:
//           bool empty = priv_bundle_is_empty(bundle);
//           bool in = priv_con_zonotope_in_zonotope(A, B, tol);
//
// Inputs:
//           bundle - a bundle
//           A - a constrained zonotope (a single set)
//           B - a zonotope (a single set)
//           tol - the tolerance of the comparison with the offset of a facet
//
// Outputs:
//           R - the answer of the function
//
// See also: ZonoBundle::con_zonotope, ConZonotope, priv_common_point

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   26-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA asks the polytope of the bundle (isempty, contains); here the constrained
// CORA.cpp: coracpp/zonoBundle/linear_programs

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/global/within_tol.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zono_bundle/zono_bundle.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zono_bundle/private/priv.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether the largest value of A along the facet normal k (row k of C) is at most the offset d,
/// up to tol.
bool aux_below_facet(const ConZonotope &A, const Tensor &C, std::size_t k, double d, double tol) {
    const Tensor row = C.slice(-2, int64_t(k), int64_t(k) + 1).squeeze(-2);
    const double largest = A.support_function_range(row).sup().item();
    // at a distance, the facet is moved out by sum |a_i| r_i
    const double reach =
        distance_beyond_rounding(tol) > 0 ? outside_reach(tol, 0.0) * row.abs().sum().item() : tol;
    return largest <= d || within_distance(largest, d, reach);
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool priv_bundle_is_empty(const ZonoBundle &bundle) {
    // 1. the bundle as a constrained zonotope: empty if the programs of its factors are
    return bundle.con_zonotope().factor_programs().is_empty();
}

bool priv_con_zonotope_in_zonotope(const ConZonotope &A, const Zonotope &B, double tol) {
    // 1. A without redundant rows and generators
    const ConZonotope inner = A.compact();
    // 2. an empty set lies in every set
    if (inner.factor_programs().is_empty()) {
        return true;
    }
    // 3. the facets of B
    const Polytope P = B.polytope();
    // 4. the offsets of the facets
    const std::vector<double> d = P.b().data();
    // 5. the largest value of A along every facet normal of B stays below the facet's offset
    for (std::size_t k = 0; k < d.size(); ++k) {
        if (!aux_below_facet(inner, P.A(), k, d[k], tol)) {
            return false;
        }
    }
    // 6. A lies in B
    return true;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
