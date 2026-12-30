// polytope - the halfspace form of a constrained zonotope
//
// The lifted zonotope [c; -b] + [G; A] x contains the points (point of the set, A x - b). Its
// facets, cut at 0 in the last coordinates, bound the set exactly in every dimension (the MATLAB
// implementation takes the vertices in the plane, docs/cora-differences.md). Not a batch.
//
// Syntax:
//           P = cz.polytope();
//
// Inputs:
//           cz - constrained zonotope of dimension n, not a batch
//
// Outputs:
//           P - the same set as {x | C x <= d}
//
// Guarantee: exact
//
// See also: zono_bundle, Polytope::con_zonotope
//
// References:
//    [1] J. K. Scott, D. M. Raimondo, G. R. Marseglia, R. D. Braatz. "Constrained zonotopes: a new
//        tool for set-based estimation and fault detection", Automatica 69, 2016, pp. 126-136.

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       06-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@conZonotope/polytope.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/sets/polytope/polytope.h"
#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "sets/con_zonotope/private/priv.h"
#include "sets/cont_set/private/priv_check_data.h"
#include "sets/zonotope/private/priv.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
/// The offsets d of the rows C (h, n), raised to the proved largest values over the set.
Tensor aux_proved_offsets(const ConZonotope &cz, const Tensor &C, const Tensor &d) {
    std::vector<double> offsets = d.data();
    const HostConZonotope H = priv_host_con_zonotope(cz);
    for (std::size_t i = 0; i < offsets.size(); ++i) {
        const Tensor row = C.slice(0, int64_t(i), int64_t(i) + 1).squeeze(0);
        const std::optional<PrivSupport> best = priv_support(H, row.data());
        offsets[i] = best ? std::max(offsets[i], best->value) : offsets[i];
    }
    return Tensor::like(d, offsets, d.shape());
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConZonotope::polytope are wrong.
void aux_check_inputs(const Tensor &c) {
    if (!(c.ndim() == 1)) {
        CORA_FAIL(Error::not_supported, std::string("it supports a single set, not a batch"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Polytope ConZonotope::polytope() const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(c_);
        priv_check_range({c_, G_, A(), b()});
    }

    // 1. the facets of the lifted zonotope, cut at 0 in the constraint coordinates
    const Zonotope lifted = Zonotope(
        (Tensor::concat({c_.expand_dims(-1), priv_b_column(*this) * -1.0}, -2)).squeeze(-1),
        (Tensor::concat({G_.matrix_transpose(), A()}, -2)).matrix_transpose());
    // 2. the facets
    const auto [C, d] = priv_zonotope_halfspaces(lifted);
    // 3. cut at 0
    const Tensor rows = C.slice(-1, 0, dim()), offsets = d.squeeze(-1);
    // 4. checked: no offset is below the largest value of its row over the set
    return {rows, linprog_checked() ? aux_proved_offsets(*this, rows, offsets) : offsets};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
