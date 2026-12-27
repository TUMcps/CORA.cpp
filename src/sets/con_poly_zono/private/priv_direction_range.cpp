// priv_direction_range - the range of a linear function over a constrained polynomial zonotope
//
// The set is mapped to the line by the direction, and the image is enclosed by an interval:
//
//   "conZonotope"   that of the constrained zonotope around it: linear programs over the linearized
//                   constraints
//   "interval"      that of its zonotope on the factor domain that the constraints leave
//   "split"         the hull of the intervals of the pieces after `splits` halvings along the
//   factor
//                   of the longest generators; a piece whose constraints cannot hold is dropped
//
// Syntax:
//           I = priv_direction_range(cPZ, d, method, splits);
//           priv_check_range_method(method);
//
// Inputs:
//           cPZ - a constrained polynomial zonotope of dimension n
//           d - one direction (n)
//           method - how the image is enclosed:
//             "conZonotope"   by the constrained zonotope around it
//             "interval"      by its zonotope on the factor domain that the constraints leave
//             "split"         by the hull over its pieces
//           splits - the halvings of "split"
//
// Outputs:
//           I - an interval of dimension 1 that holds the values; empty if the set is proved empty
//
// Guarantee: outer
//
// See also: interval, support_function, split_longest_gen

// Authors:       Claude Opus 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: the range that the interval and the support function of the methods share

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_poly_zono/con_poly_zono.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/con_poly_zono/private/priv.h"

#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The pieces of the set after `splits` rounds of halving; a set without factors stays.
std::vector<ConPolyZono> aux_pieces(const ConPolyZono &S, int splits) {
    std::vector<ConPolyZono> pieces = {S};
    for (int round = 0; round < splits && !S.ids().empty(); ++round) {
        std::vector<ConPolyZono> next;
        next.reserve(2 * pieces.size());
        for (const ConPolyZono &P : pieces) {
            auto [a, b] = P.split_longest_gen();
            next.push_back(std::move(a));
            next.push_back(std::move(b));
        }
        pieces = std::move(next);
    }
    return pieces;
}

/// The hull of the intervals of the pieces that can hold a point; empty if there is none.
Interval aux_hull(const std::vector<ConPolyZono> &pieces) {
    Interval hull = Interval::empty(1);
    for (const ConPolyZono &P : pieces) {
        const std::optional<Zonotope> Z = priv_contracted_zonotope(P, "linearize");
        if (Z) {
            hull = hull.is_empty() ? Z->interval() : hull.unite(Z->interval());
        }
    }
    return hull;
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval priv_direction_range(const ConPolyZono &S, const Tensor &d, const std::string &method,
                              int splits) {
    // 1. the image of the set on the line
    const ConPolyZono line = S.linear_map(d.reshape({1, S.dim()}));
    // 2. the pieces of the image
    if (method == "split") {
        return aux_hull(aux_pieces(line, splits));
    }
    // 3. the zonotope on the domain that the constraints leave
    const std::optional<Zonotope> Z = priv_contracted_zonotope(line, "linearize");
    // 4. none: the set is empty
    if (!Z) {
        return Interval::empty(1);
    }
    // 5. its interval, or the one of the constrained zonotope
    return method == "interval" ? Z->interval() : line.con_zonotope().interval();
}

void priv_check_range_method(const std::string &method) {
    // 1. the quadratic program is not ported
    if (method == "quadProg") {
        CORA_FAIL(
            Error::not_supported,
            "the method 'quadProg' is not supported; use 'conZonotope', 'interval' or 'split'");
    }
    // 2. the known methods
    if (!(method == "conZonotope" || method == "interval" || method == "split")) {
        CORA_FAIL(Error::wrong_value,
                  "the method must be 'conZonotope', 'interval' or 'split', got '" + method + "'");
    }
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
