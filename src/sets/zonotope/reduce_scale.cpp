// reduce_scale - fewer generators for a zonotope, the template of Girard scaled to the least length
//
// Girard's reduction gives a template of generators; they are scaled by the factors that enclose
// the zonotope with the least total length of the scaled generators (a linear program, the
// containment of Sadraddini and Tedrake), within the solver's tolerance. While the programs are
// checked (linprog_checked: by default on the lean backend) they are also enlarged by at least
// 2^-40 (about 1e-12) of their size, so that a check in directed rounding proves the result to
// contain the zonotope. Without an optimum or a proof (as for a flat zonotope) Girard's reduction
// is returned.
// The result contains the zonotope and has at most order * n generators. Not a batch.
//
// Syntax:
//           Zred = Z.reduce_scale();
//           Zred = Z.reduce_scale(order);
//
// Inputs:
//           Z - a zonotope of dimension n
//           order - the largest number of generators per dimension, at least 1; optional, default 1
//
// Outputs:
//           Zred - a zonotope that contains Z
//
// Guarantee: outer
//
// See also: reduce, reduce_combastel
//
// References:
//    [1] S. Sadraddini, R. Tedrake. "Linear encodings for polytope containment problems", CDC
//        2019.
//    [2] L. Luetzow et al. "Underapproximative methods for order reduction of zonotopes", IEEE
//        Control Systems Letters, 2025.

// Authors:       Claude Sonnet 5.5, Claude Sonnet 5.6
// Written:       16-December-2026
// Last update:   01-January-2027
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonotope/private/priv_reduceScale.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

#include <optional>
#include <string>
#include <utility>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Zonotope::reduce_scale are wrong.
void aux_check_inputs(const Tensor &G, int order) {
    if (!(order >= 1)) {
        CORA_FAIL(Error::wrong_value,
                  "the zonotope order must be at least 1, got " + std::to_string(order));
    }
    if (!(G.ndim() == 2)) {
        CORA_FAIL(Error::not_supported, std::string("not for a batch of zonotopes"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Zonotope Zonotope::reduce_scale(int order) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(G_, order);
    }

    // 1. the template: Girard's reduction
    const Zonotope girard = reduce(order);
    // 2. few enough generators: nothing is scaled
    if (nr_generators() <= order * dim()) {
        return girard;
    }
    // 3. the template scaled (checked: proved to contain the zonotope), else the template
    const std::optional<std::pair<Zonotope, double>> scaled =
        priv_scaled_template(*this, girard, false);
    return scaled ? priv_untied(scaled->first, has_ids()) : girard;
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
