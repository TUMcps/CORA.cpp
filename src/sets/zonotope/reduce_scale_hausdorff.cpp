// reduce_scale_hausdorff - Girard's template scaled to the least Hausdorff distance
//
// Girard's reduction gives a template of generators; they are scaled by the factors that enclose
// the zonotope and minimize an upper bound on the Hausdorff distance in the infinity norm
// (a linear program, Equation (42) of Sadraddini and Tedrake). If the program has no optimum,
// Girard's reduction and the largest radius of its box are returned. The result contains the
// zonotope and has at most order * n generators. Not a batch.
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

// Authors:       Claude Sonnet 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@zonotope/private/priv_reduceScaleHausdorff.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/zonotope/private/priv.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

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
    // 3. the scales that enclose the zonotope; the generators of both as columns on the host
    const std::optional<ScaleResult> best =
        priv_scale_lp(G_.detach().matrix_transpose().data(),
                      girard.G_.detach().matrix_transpose().data(), dim(), true);
    // 4. no optimum: the template
    if (!best) {
        return {girard, girard.G_.detach().abs().sum(-2).max().item()};
    }
    // 5. the template generators scaled
    const Tensor scale = Tensor::like(G_, best->scale, {int64_t(best->scale.size()), 1});
    return {Zonotope(c_, girard.G_.multiply(scale)), best->distance};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
