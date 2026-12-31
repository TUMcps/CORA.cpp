// capsule - a capsule that contains a zonotope
//
// The zonotope is rotated into the basis B of the left singular vectors of [-G, G], where its
// interval enclosure is tight; the capsule of that enclosure is rotated back. B is orthogonal, so
// the radius stays.
//
// Syntax:
//           Capsule C = Z.capsule();
//
// Inputs:
//           Z - a zonotope of dimension n, not a batch
//
// Outputs:
//           C - a capsule that contains Z: center and generator are those of the interval enclosure
//             in the basis B rotated back (n), the radius is that of its capsule ()
//
// Guarantee: outer
//
// See also: interval, Interval::capsule, Capsule::Capsule

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       07-December-2026
// Last update:   31-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonotope/capsule.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/capsule/capsule.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/zonotope/zonotope.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::capsule are wrong.
void aux_check_inputs(const Zonotope &Z) {
    if (!(Z.center().ndim() == 1)) {
        CORA_FAIL(Error::not_supported,
                  std::string("a zonotope converts one at a time, not as a batch"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Capsule Zonotope::capsule() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
    }

    // 1. dimension
    const int64_t n = dim();
    // 2. generators of the zonotope, transposed
    const Tensor G = generators().matrix_transpose();
    // 3. B: the left singular vectors of [-G, G]
    Tensor B = Tensor::concat({G.negative(), G}, 1).svd()[0];
    // 4. complete B to n columns
    if (B.shape().back() < n) {
        B = Tensor::concat({B, G.eye_like(n)}, 1).qr().first;
    }
    // 5. the interval enclosure of the rotated zonotope as a capsule
    const Capsule rotated =
        with_tensor_shape(*this, {}).linear_map(B.matrix_transpose()).interval().capsule();
    // 6. center: rotated back
    const Tensor c = B.matmul(rotated.c().expand_dims(-1)).squeeze(-1);
    // 7. generator: rotated back
    const Tensor g = B.matmul(rotated.generator().expand_dims(-1)).squeeze(-1);
    // 8. capsule: the radius is unchanged
    return Capsule(c, g, rotated.r());
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
