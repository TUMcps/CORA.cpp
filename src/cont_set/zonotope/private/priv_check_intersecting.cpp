// priv_check_intersecting - why is_intersecting of a zonotope or a constrained zonotope refuses
//
// A batch is refused because it needs a linear program per pair.
//
// Syntax:
//           priv_check_intersecting(method, c, other);
//
// Inputs:
//           method - how intersection is decided:
//             "exact"    by a linear program
//             "approx"   by the interval enclosures
//           c - the center of the first set (n), or a batch (batch..., n)
//           other - the center of the other set (n), or a batch (batch..., n)
//           operation - the name of the operation in the message
//
// See also: Zonotope::is_intersecting, ConZonotope::is_intersecting

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   19-November-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonotope/isIntersecting_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zonotope/private/priv.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "global/format.h"

#include <cstdint>
#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

void priv_check_intersecting(const std::string &method, const Tensor &c, const Tensor &other,
                             const char *operation) {
    // 1. the method is one of the two known
    if (method != "exact" && method != "approx") {
        CORA_FAIL(Error::wrong_value,
                  std::string(operation) + ": " +
                      ("the method must be 'exact' or 'approx', got '" + method + "'"));
    }
    // 2. a batch needs a program per pair
    if (c.ndim() != 2 || other.ndim() != 2) {
        CORA_FAIL(Error::not_supported, std::string(operation) + ": " +
                                            (std::string("it supports single sets, not a batch")));
    }
}

void priv_check_intersecting_points(const std::string &method, const Tensor &c, const Tensor &p,
                                    const char *operation) {
    // 1. the dimension n of the set, whose center c is (..., n)
    const int64_t n = c.size(-1);
    // 2. the points are rows (..., n) of that dimension
    if (!is_vector(p, n)) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string(operation) + ": " +
                      ("the points must be (..., " + std::to_string(n) +
                       "), one per row, got the shape " + shape_text(p.shape())));
    }
    // 3. any number of points: only the set must be single
    priv_check_intersecting(method, c.expand_dims(-1), c.expand_dims(-1), operation);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
