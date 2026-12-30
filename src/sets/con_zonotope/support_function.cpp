// support_function - the support function of a constrained zonotope
//
// Without constraints the formula of the zonotope; with constraints a linear program over the
// factors. The empty set has the value -Inf. A set with constraints is not a batch.
// Data that is not finite is refused (Error::reach_set_explosion, priv_check_data).
//
// Syntax:
//           rho = cz.support_function(d);
//           I = cz.support_function_range(d);
//
// Inputs:
//           d - direction (..., n)
//
// Outputs:
//           rho - max_{x in cz} d'x, shape (...), or the range [min, max] as an interval
//
// See also: priv_support, Zonotope::support_function

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       06-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Mark Wetzlinger
// CORA: contSet/@conZonotope/supportFunc_.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/con_zonotope/con_zonotope.h"
#include "cora/sets/interval/interval.h"
#include "global/format.h"
#include "sets/con_zonotope/private/priv.h"
#include "sets/cont_set/private/priv_check_data.h"

#include <limits>
#include <optional>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of ConZonotope::support_function_range are wrong.
void aux_check_inputs(const ConZonotope &self, const Tensor &d) {
    if (!(d.ndim() == 1 && d.shape()[0] == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "the direction must be a vector (" +
                                                 std::to_string(self.dim()) + "), got " +
                                                 shape_text(d.shape()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Tensor ConZonotope::support_function_impl(const Tensor &d) const {
    // 1. data that is not finite proves nothing
    priv_check_data(*this);
    priv_check_range({c_, G_, A(), b()});
    priv_check_direction(d);
    // 2. no constraint: the zonotope
    if (A().shape()[A().ndim() - 2] == 0) {
        return Zonotope(c_, G_).support_function(d);
    }
    // 3. a single direction
    if (d.ndim() != 1) {
        CORA_FAIL(Error::not_supported, "a constrained set takes one direction");
    }
    // 4. the best point
    const std::optional<PrivSupport> best = priv_support(priv_host_con_zonotope(*this), d.data());
    // 5. its value
    const double value = best ? best->value : -std::numeric_limits<double>::infinity();
    // 6. the value as a tensor
    return Tensor::like(c_, {value}, Shape{});
}

Interval ConZonotope::support_function_range(const Tensor &d) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, d);
    }

    // 1. data that is not finite proves nothing
    priv_check_data(*this);
    priv_check_range({c_, G_, A(), b()});
    priv_check_direction(d);
    // 2. both ends from the programs over the factors; none if the set is empty
    const auto range = priv_range(priv_host_con_zonotope(*this), d.data());
    // 3. empty set
    if (!range) {
        return Interval::empty(1);
    }
    // 4. the range
    return {Tensor::like(c_, {range->first}, {1}), Tensor::like(c_, {range->second}, {1})};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
