// priv_check_polytope - why a polytope cannot meet a constrained zonotope
//
// Syntax:
//           priv_check_polytope(Z, P, c, "cut", "a single set, not a batch");
//
// Inputs:
//           Z - constrained zonotope
//           P - polytope
//           c - the center of Z (n), or a batch (batch..., n)
//           operation - the name of the operation in the message
//           single - the message about a batch, after the name of the operation
//
// See also: ConZonotope::cut, ConZonotope::intersect

// Authors:       Claude Sonnet 5.5
// Written:       01-December-2026
// Last update:   ---
// Reviewed:      04-December-2026 (Tobias Ladner)

// CORA.cpp only: MATLAB checks the dimensions with equalDimCheck

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/con_zonotope/private/priv.h"
#include "cora/cont_set/con_zonotope/con_zonotope.h"
#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"

#include <string>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

void priv_check_polytope(const ConZonotope &Z, const Polytope &P, const Tensor &c,
                         const char *operation, const char *single) {
    // 1. the polytope has the dimension of the set
    if (!(P.dim() == Z.dim())) {
        CORA_FAIL(Error::dimension_mismatch,
                  std::string(operation) + ": the sets differ in dimension, " +
                      std::to_string(Z.dim()) + " and " + std::to_string(P.dim()));
    }
    // 2. the set is a single one: the center is a vector, not a batch
    if (!(c.ndim() == 1)) {
        CORA_FAIL(Error::not_supported, std::string(operation) + ": " + single);
    }
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
