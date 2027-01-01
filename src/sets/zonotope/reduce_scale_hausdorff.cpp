// reduce_scale_hausdorff - Girard's template scaled to the least Hausdorff distance
//
// Girard's reduction gives a template of generators; they are scaled by the factors that enclose
// the zonotope and minimize an upper bound on the Hausdorff distance in the infinity norm
// (a linear program, Equation (42) of Sadraddini and Tedrake), within the solver's tolerance.
// While the programs are checked (linprog_checked: by default on the lean backend) they are also
// enlarged by at least 2^-40 of their size, so that a check proves that the result contains Z.
// Without an optimum or a proof, Girard's reduction and the largest radius of its box are returned.
// The result contains the zonotope and has at most order * n generators. Not a batch.
//
// Syntax:
//           [Zred, dH] = Z.reduce_scale_hausdorff();
//           [Zred, dH] = Z.reduce_scale_hausdorff(order);
//
// Inputs:
//           Z - a zonotope of dimension n
//           order - the largest number of generators per dimension, at least 1; optional, default 1
//
// Outputs:
//           Zred - a zonotope that contains Z
//           dH - an upper bound on the Hausdorff distance of Zred and Z in the infinity norm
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
// CORA: contSet/@zonotope/private/priv_reduceScaleHausdorff.m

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

/// Raises if the inputs of Zonotope::reduce_scale_hausdorff are wrong.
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

std::pair<Zonotope, double> Zonotope::reduce_scale_hausdorff(int order) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(G_, order);
    }

    // 1. the template: Girard's reduction
    const Zonotope girard = reduce(order);
    // 2. few enough generators: nothing is scaled
    if (nr_generators() <= order * dim()) {
        return {girard, 0.0};
    }
    // 3. the template scaled (checked: proved to contain the zonotope), and the distance
    const std::optional<std::pair<Zonotope, double>> scaled =
        priv_scaled_template(*this, girard, true);
    // 4. without a solution or a proof: the template
    return scaled ? std::pair{priv_untied(scaled->first, has_ids()), scaled->second}
                  : std::pair{girard, girard.G_.detach().abs().sum(-2).max().item()};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
