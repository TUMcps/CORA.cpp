// complement - the complement of a polytope
//
// The complement is defined for one inequality (and no equality), the empty set and R^n. The
// complement of {a x <= b} is not closed; the result is the closed halfspace {-a x <= -b - eps},
// which lies inside it. The complement of the empty set is R^n and of R^n the empty set. Anything
// else is Error::not_supported. Not a batch.
//
// Syntax:
//           Pres = P.complement();
//
// Inputs:
//           P - polytope of dimension n, a single inequality, empty, or R^n
//
// Outputs:
//           Pres - the complement, up to eps for a halfspace
//
// See also: Polytope::empty, Polytope::inf, EmptySet::complement

// Authors:       Claude Sonnet 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Viktor Kotsev, Mark Wetzlinger
// CORA: contSet/@polytope/not.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_set/polytope/polytope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include <string>


namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Polytope::complement are wrong.
void aux_check_inputs(const Tensor &like) {
    if (!(like.ndim() == 2)) {
        CORA_FAIL(Error::not_supported,
                  std::string("complement: it supports a single polytope, not a batch"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Polytope Polytope::complement() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(is_h_rep() ? A_ : V_);
    }

    // 1. the halfspaces
    const Constraints C = constraints();
    // 2. one inequality: the opposite halfspace, moved off the boundary by eps
    if (C.be.numel() == 0 && C.b.numel() == 1) {
        return {-C.A, -C.b - machine_eps(C.b.dtype())};
    }
    // 3. offset
    const double eps = machine_eps(C.b.dtype());
    // 4. the empty set: R^n
    if (representsa("emptySet", eps)) {
        return inf(dim());
    }
    // 5. R^n: the empty set
    if (representsa("fullspace", eps)) {
        return empty(dim());
    }
    // 6. not supported
    CORA_FAIL(Error::not_supported, "complement: it is supported for a single inequality, the "
                                    "empty set and the whole space only");
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
