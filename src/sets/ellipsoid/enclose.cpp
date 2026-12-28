// enclose - an ellipsoid that contains an ellipsoid and the image of another
//
// The second set is E2 = M Eplus (the comment of the MATLAB function says M E + Eplus, its code M
// Eplus, docs/cora-differences.md; the code's form is kept). The result is the ellipsoid of least
// volume around both, which contains their convex hull (unite). The ellipsoids are single and
// nonempty.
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
// Guarantee: outer
//
// See also: Zonotope::enclose, unite

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Opus 5.6
// Written:       04-November-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA authors: Victor Gassmann
// CORA: contSet/@ellipsoid/enclose.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/set.h"
#include "sets/cont_set/private/priv_noops.h"
#include "sets/ellipsoid/private/priv.h"

#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The second ellipsoid, M Eplus.
Ellipsoid aux_image(const Tensor &M, const Ellipsoid &Eplus) {
    return {M.matmul(Eplus.q().expand_dims(-1)).squeeze(-1), priv_congruence(M, Eplus.Q()),
            Eplus.tol()};
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Ellipsoid::enclose are wrong.
void aux_check_inputs(const Ellipsoid &self, const Tensor &M, const Ellipsoid &Eplus) {
    if (!(M.defined() && M.ndim() == 2 && M.shape()[0] == self.dim() &&
          M.shape()[1] == Eplus.dim())) {
        CORA_FAIL(Error::wrong_value, "M must be a matrix (" + std::to_string(self.dim()) + ", " +
                                          std::to_string(Eplus.dim()) + ")");
    }
    priv_check_unbatched(Eplus);
    if (!(!priv_is_empty(Eplus))) {
        CORA_FAIL(Error::empty_set, std::string("Eplus is empty"));
    }
    priv_check_pair(self, aux_image(M, Eplus));
}

} // namespace


// ===========================================  MAIN  =========================================== //

Ellipsoid Ellipsoid::enclose(const Ellipsoid &E2) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        priv_check_pair(*this, E2);
    }

    // 1. the hull of both
    return convex_hull(E2);
}

Ellipsoid Ellipsoid::enclose(const Tensor &M, const Ellipsoid &Eplus) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, M, Eplus);
    }

    // 1. the hull of this ellipsoid and the image
    return convex_hull(aux_image(M, Eplus));
}

Set Ellipsoid::enclose_impl(const ContSet &S2) const {
    // 1. only ellipsoids
    if (S2.class_id() != ClassId::ellipsoid) {
        priv_noops("enclose", *this, &S2);
    }
    // 2. the enclosure of both
    return enclose(static_cast<const Ellipsoid &>(S2));
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
