// polytope - the polytope of an interval
//
// The halfspace form of the interval: x <= sup and -x <= -inf, the rows of the identity above those
// of its negative,
//
//           [ I ]       [  sup ]
//           [-I ] x <=  [ -inf ]
//
// The constructor of the polytope drops the rows with an infinite offset, so an unbounded side
// gives no row. The empty interval gives the empty polytope.
//
// Syntax:
//           P = I.polytope();
//
// Inputs:
//           I - an interval of dimension n with bounds (batch..., n); an interval matrix is
//             Error::wrong_value
//
// Outputs:
//           P - the polytope with the rows A = [I; -I] (batch..., 2 n, n) and offsets
//             b = [sup; -inf] (batch..., 2 n), without the rows of an infinite offset
//
// See also: zonotope, Polytope::Polytope

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       07-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@interval/polytope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/polytope/polytope.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "global/blocks.h"
#include "global/format.h"

#include <cstdint>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::polytope are wrong.
void aux_check_inputs(const Interval &I) {
    if (!(I.elem_rank() == 1)) {
        CORA_FAIL(Error::wrong_value,
                  "polytope: the interval must not be an n-d array with n > 1, got the shape " +
                      shape_text(I.inf().shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Polytope Interval::polytope() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this);
    }

    // 1. the dimension
    const int64_t n = dim();
    // 2. the empty interval
    if (is_empty()) {
        return Polytope::empty(n);
    }
    // 3. x <= sup and -x <= -inf; the rows with an infinite offset are dropped by the constructor
    const Tensor eye = identity_block(inf().expand_dims(-1), n);
    // 4. the negative identity as 0 - I, so that its zeros are +0
    const Tensor negative = zeros_block(inf().expand_dims(-1), n, n) - eye;
    // 5. the halfspace form
    return {Tensor::concat({eye, negative}, -2), Tensor::concat({sup(), -inf()}, -1)};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
