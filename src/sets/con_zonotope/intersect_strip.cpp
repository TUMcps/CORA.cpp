// intersect_strip - the intersection of a constrained zonotope with the strips |C x - y| <= phi
//
// The zonotope around the strips is built with a gain L (n, k): center c + L (y - C c), generators
// [G - L (C G), L diag(phi)]. The result adds the strip constraints C G x - phi x_new = y - C c on
// the factors, so it is an enclosure for every gain and exact for the constraints of cz. A given L
// is used as it is. For the string forms the gain is chosen as in Zonotope::intersect_strip.
// "bravo" returns the zonotope around the first strip without the constraints. The form with a
// StripObserver chooses the gain by "wang-FRad".
//
// Syntax:
//           cZres = cz.intersect_strip(C, phi, y);
//           cZres = cz.intersect_strip(C, phi, y, method);
//           cZres = cz.intersect_strip(C, phi, y, lambda);
//           cZres = cz.intersect_strip(C, phi, y, aux);
//
// Inputs:
//           cz - constrained zonotope of dimension n
//           C - strip directions (k, n)
//           phi - strip half-widths (k)
//           y - strip centers (k)
//           method - how the gain is chosen (optional):
//             "normGen" (default)   from the norms of the generators
//             "alamo-FRad"          for one strip (k = 1), else Error::special_error
//             "bravo"               for a single set, not a batch: Error::not_supported
//             "wang-FRad"           needs the observer: Error::wrong_value, pass aux
//             "svd", "radius"       Error::not_supported (they need an optimizer)
//           lambda - the gain (n, k)
//           aux - the matrices E, F, A, C of the observer (StripObserver)
//
// Outputs:
//           cZres - the constrained zonotope of the intersection with the strips
//
// See also: intersect, Zonotope::intersect_strip
//
// References:
//    [1] A. Alanwar, V. Gassmann, X. He, H. Said, H. Sandberg, K. H. Johansson, M. Althoff.
//        "Privacy-preserving set-based estimation using partially homomorphic encryption",
//        European Journal of Control, 2023.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       04-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@conZonotope/intersectStrip.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/con_zonotope/methods.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The set of the strips ---------------------------------------------------------------------------

/// The set of the zonotope Z that the gain made (center, generators), with the constraints of cz
/// and the rows C G x - phi x_new = y - C c for the new factors.
ConZonotope aux_with_strips(const ConZonotope &cz, const Zonotope &Z, const Tensor &C,
                            const Tensor &phi, const Tensor &y) {
    const int64_t k = C.shape()[0];
    const Tensor CG = C.matmul(cz.generators().matrix_transpose());
    Shape widths = CG.shape();
    widths.back() = k;
    const Tensor strips = (-phi).expand_dims(-1).diag().broadcast_to(widths);
    const Polytope rows =
        Polytope::equalities(Tensor::concat({CG, strips}, -1),
                             (y.expand_dims(-1) - C.matmul(cz.c().expand_dims(-1))).squeeze(-1));
    // the rows of cz leave the k new factors free
    const Polytope &F = cz.factor_polytope();
    return {Z.center(), Z.generators(), F.lift(F.dim() + k).stack_rows(rows)};
}


// Checks ------------------------------------------------------------------------------------------

/// Why the method is refused for the strips, if it is: an unknown one, one that needs an optimizer
/// or an observer, one for a single strip, or 'bravo' for a batch.
void aux_check_method(const ConZonotope &cz, const Tensor &C, const std::string &method) {
    const bool known = methods::con_zonotope_intersect_strip().has(method) || method == "svd" ||
                       method == "radius" || method == "wang-FRad";
    if (!known) {
        CORA_FAIL(Error::wrong_value, "unknown method '" + method + "'");
    }
    // the methods that need more than the set
    if (method == "svd" || method == "radius") {
        CORA_FAIL(Error::not_supported,
                  ("the method '" + method + "' needs an unconstrained optimizer"));
    }
    if (method == "wang-FRad") {
        CORA_FAIL(Error::wrong_value,
                  (std::string("the method 'wang-FRad' needs the matrices E, F, A, C of the "
                               "observer: pass a StripObserver")));
    }
    if (method == "alamo-FRad" && C.shape()[0] != 1) {
        CORA_FAIL(Error::special_error, "'" + method + "' is for a single strip");
    }
    if (method == "bravo" && cz.c().ndim() != 1) {
        CORA_FAIL(Error::not_supported,
                  (std::string("'bravo' chooses among candidates per set; it supports a "
                               "single set, not a batch")));
    }
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConZonotope::intersect_strip are wrong.
void aux_check_inputs(const ConZonotope &self, const Tensor &C, const Tensor &phi, const Tensor &y,
                      const std::string &method) {
    priv_check_strip(self.dim(), C, phi, y);
    aux_check_method(self, C, method);
}

/// Raises if the inputs of ConZonotope::intersect_strip are wrong.
void aux_check_inputs(const ConZonotope &self, const Tensor &C, const Tensor &phi, const Tensor &y,
                      const Tensor &lambda) {
    // a given gain: any matrix of the right size gives an enclosure
    priv_check_strip(self.dim(), C, phi, y);
    priv_check_gain(self.dim(), C, lambda);
}

/// Raises if the inputs of ConZonotope::intersect_strip are wrong.
void aux_check_inputs(const ConZonotope &self, const Tensor &C, const Tensor &phi, const Tensor &y,
                      const ConZonotope::StripObserver &aux) {
    // the gain of "wang-FRad" from the observer's matrices
    priv_check_strip(self.dim(), C, phi, y);
    priv_check_observer(self.dim(), aux);
}

} // namespace


// ===========================================  MAIN  =========================================== //

ConZonotope priv_strip_by(const ConZonotope &cz, const Tensor &C, const Tensor &phi,
                          const Tensor &y, const std::string &method) {
    // check inputs
    InputChecks checks;

    // 1. "normGen" is its gain in the form of a given one: G - L (C G), as CORALean computes it
    if (method == "normGen") {
        const Tensor L =
            priv_gain_norm_gen(Zonotope(cz.c(), cz.generators()), C, phi.expand_dims(-1));
        return cz.intersect_strip(C, phi, y, L);
    }
    // 2. the zonotope around the strip
    const Zonotope Z = Zonotope(cz.c(), cz.generators()).intersect_strip(C, phi, y, method);
    // 3. 'bravo' returns the zonotope around the strip, without the constraints
    if (method == "bravo") {
        return ConZonotope(Z);
    }
    // 4. the set with the strip constraints
    return aux_with_strips(cz, Z, C, phi, y);
}


ConZonotope ConZonotope::intersect_strip(const Tensor &C, const Tensor &phi, const Tensor &y,
                                         const std::string &method) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, C, phi, y, method);
    }

    // 1. by the method of that name, of the library or an own one
    return methods::con_zonotope_intersect_strip().call(method, *this, C, phi, y);
}

ConZonotope ConZonotope::intersect_strip(const Tensor &C, const Tensor &phi, const Tensor &y,
                                         const Tensor &lambda) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, C, phi, y, lambda);
    }

    // 1. the fixed order of the formalized definition: c + L (y - C c), G - L (C G), L diag(phi)
    const Zonotope image = Zonotope(c_, G_).linear_map(C);
    // 2. shifted center
    const Tensor shifted =
        c_.expand_dims(-1) + lambda.matmul(y.expand_dims(-1) - image.center().expand_dims(-1));
    // 3. generators as columns
    const Tensor G = G_.matrix_transpose();
    // 4. kept generators
    const Tensor kept = G - lambda.matmul(image.generators().matrix_transpose());
    // 5. added generators
    const Tensor added = lambda.multiply(phi.expand_dims(-2));
    // 6. the zonotope
    const Zonotope Z(shifted.squeeze(-1), Tensor::concat({kept, added}, -1).matrix_transpose());
    // 7. the set with the strip constraints
    return aux_with_strips(*this, Z, C, phi, y);
}

ConZonotope ConZonotope::intersect_strip(const Tensor &C, const Tensor &phi, const Tensor &y,
                                         const StripObserver &aux) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, C, phi, y, aux);
    }

    // 1. the set with the strip constraints
    return aux_with_strips(*this, Zonotope(c_, G_).intersect_strip(C, phi, y, aux), C, phi, y);
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
