// enclose - an ellipsoid that contains an ellipsoid and the image of another
//
// The second set is E2 = M Eplus. The result would be the outer union, the minimum-volume ellipsoid
// that contains both, which needs a semidefinite program; no solver is available, so every form is
// Error::not_supported after its checks (the comment of the MATLAB function says M E + Eplus, its
// code M Eplus, docs/cora-differences.md; the code's form is kept). The ellipsoids are single
// and nonempty.
//
// Syntax:
//           R = E.enclose(E2);
//           R = E.enclose(M, Eplus);
//
// Inputs:
//           E - ellipsoid of dimension n
//           E2 - ellipsoid of dimension n
//           M - matrix (n, m)
//           Eplus - ellipsoid of dimension m
//
// Outputs:
//           R - the minimum-volume ellipsoid that contains E and the second set
//
// See also: Zonotope::enclose, intersect

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/enclose.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/cont_set/private/priv_noops.h"
#include "cont_set/ellipsoid/private/priv.h"
#include "cora/cont_set/cont_set.h"
#include "cora/cont_set/ellipsoid/ellipsoid.h"
#include "cora/cont_set/set.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The failure of every form: no SDP solver for the minimum-volume union (no return, so that no
/// caller has code after it).
[[noreturn]] void aux_no_sdp_solver() {
    CORA_FAIL(Error::not_supported,
              "enclose: the outer union of two ellipsoids is a minimum-volume problem for an SDP "
              "solver, which is not available");
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Ellipsoid::enclose are wrong.
void aux_check_inputs(const Ellipsoid &self, const Tensor &M, const Ellipsoid &Eplus) {
    if (!(M.defined() && M.ndim() == 2 && M.shape()[0] == self.dim() &&
          M.shape()[1] == Eplus.dim())) {
        CORA_FAIL(Error::wrong_value, "enclose: M must be a matrix (" + std::to_string(self.dim()) +
                                          ", " + std::to_string(Eplus.dim()) + ")");
    }
    priv_check_unbatched(Eplus, "enclose");
    if (!(!priv_is_empty(Eplus))) {
        CORA_FAIL(Error::empty_set, std::string("enclose: Eplus is empty"));
    }
    // the second ellipsoid is M Eplus
    const Ellipsoid E2(M.matmul(Eplus.q().expand_dims(-1)).squeeze(-1),
                       priv_congruence(M, Eplus.Q()), Eplus.tol());
    priv_check_pair(self, E2, "enclose");
}

} // namespace


// ===========================================  MAIN  =========================================== //

Ellipsoid Ellipsoid::enclose(const Ellipsoid &E2) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_pair(*this, E2, "enclose");
    }

    // 1. no solver
    aux_no_sdp_solver();
}

Ellipsoid Ellipsoid::enclose(const Tensor &M, const Ellipsoid &Eplus) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, M, Eplus);
    }

    // 1. no solver
    aux_no_sdp_solver();
}

Set Ellipsoid::enclose_impl(const ContSet &S2) const {
    // 1. only ellipsoids
    if (S2.class_id() != ClassId::ellipsoid) {
        priv_noops("enclose", *this, &S2);
    }
    // 2. no solver
    aux_no_sdp_solver();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
