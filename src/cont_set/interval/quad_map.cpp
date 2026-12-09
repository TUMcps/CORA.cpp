// quad_map - the interval enclosure of the image of an interval under a quadratic map
//
// The map is x -> (x' Q[i] x)_i for one interval, and (x1' Q[i] x2)_i for x1 in I and x2 in I2. It
// is computed on the zonotopes of the intervals (Zonotope::quad_map), and the result is the
// interval hull of that image. The intervals must be bounded vectors (Error::wrong_value); the
// matrices must fit the dimension, and the intervals have one dimension
// (Error::dimension_mismatch).
//
// Syntax:
//           Ires = I.quad_map(Q);
//           Ires = I.quad_map(I2, Q);
//
// Inputs:
//           I - a bounded interval of dimension n, bounds (n)
//           I2 - a bounded interval of dimension n, bounds (n)
//           Q - the matrices of the outputs, a list of n x n matrices (n, n), one per output i
//
// Outputs:
//           Ires - the interval with one coordinate per matrix, bounds (|Q|)
//
// See also: Zonotope::quad_map

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       03-November-2026
// Last update:   02-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contSet/@interval/quadMap.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cont_set/zonotope/private/priv.h"
#include "cora/cont_set/interval/interval.h"
#include "cora/cont_set/zonotope/zonotope.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"

#include <string>
#include <vector>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether the interval is a bounded vector, the only one that has a zonotope.
bool aux_has_zonotope(const Interval &I) { return I.is_bounded().all() && I.elem_rank() == 1; }


// Checks ------------------------------------------------------------------------------------------

/// Raises if the inputs of Interval::quad_map are wrong.
void aux_check_inputs(const Interval &self, const std::vector<Tensor> &Q) {
    if (!(aux_has_zonotope(self))) {
        CORA_FAIL(Error::wrong_value,
                  std::string("quad_map: the interval must be a bounded vector"));
    }
    const std::string problem = priv_quad_map_problem(Q, self.dim());
    if (!(problem.empty())) {
        CORA_FAIL(Error::dimension_mismatch, "quad_map: " + problem);
    }
}

/// Raises if the inputs of Interval::quad_map are wrong.
void aux_check_inputs(const Interval &self, const Interval &I2, const std::vector<Tensor> &Q) {
    if (!(aux_has_zonotope(self) && aux_has_zonotope(I2))) {
        CORA_FAIL(Error::wrong_value,
                  std::string("quad_map: the intervals must be bounded vectors"));
    }
    const std::string problem = priv_quad_map_problem(Q, self.dim());
    if (!(problem.empty())) {
        CORA_FAIL(Error::dimension_mismatch, "quad_map: " + problem);
    }
    if (!(I2.dim() == self.dim())) {
        CORA_FAIL(Error::dimension_mismatch, "quad_map: the intervals differ in dimension, " +
                                                 std::to_string(self.dim()) + " and " +
                                                 std::to_string(I2.dim()));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Interval Interval::quad_map(const std::vector<Tensor> &Q) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, Q);
    }

    // 1. via the zonotope
    return zonotope().quad_map(Q).interval();
}

Interval Interval::quad_map(const Interval &I2, const std::vector<Tensor> &Q) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, I2, Q);
    }

    // 1. via the zonotopes
    return zonotope().quad_map(I2.zonotope(), Q).interval();
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
