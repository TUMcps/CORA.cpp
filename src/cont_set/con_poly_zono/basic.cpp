// basic - the small functions of ConPolyZono: accessors and shape queries
//
// See also: con_poly_zono

// CORA.cpp only: the small members of the class

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/con_poly_zono/con_poly_zono.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"

#include <cmath>
#include <cstdint>

namespace cora::sets {


// ===========================================  MAIN  =========================================== //

// =====================================  rand_point_impl  ==================================== //
// Authors:       Claude Opus 5.5
// Written:       25-November-2026
// Last update:   ---
// Reviewed:      ---

// Refuses: random points of a constrained polynomial zonotope are not ported.
Tensor ConPolyZono::rand_point_impl(int64_t, Rng &) const {
    CORA_FAIL(Error::not_supported,
              "rand_point: a point of a constrained polynomial zonotope needs a solution of the "
              "polynomial constraints (CORA's randPoint_ is not ported)");
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
