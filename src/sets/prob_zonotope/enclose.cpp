// enclose - a probabilistic zonotope of one and its image under the flow of a linear system
//
// The step of a time interval without input [1, Sec. VI-A]: the points x of the confidence set
// zonotope() reach exp(Ar) x + Rtrans at the end of the step, and the means grow by
// D = enclose(0, (exp(Ar) - I) zonotope() + Rtrans), the zonotope of the segments from 0 to those
// moves. [1, eq. (6)] adds a correction F to exp(Ar) - I for the curved paths in between; it is
// left out here, so the means hold the start and the end of the step but not every point between.
// The covariance becomes exp(Ar) Sigma exp(Ar)' if trace(Ar) < 0, the end whose density values are
// larger [1, Prop. 3], and stays otherwise. No enclosure of the laws over the interval is claimed.
//
// Syntax:
//           R = P.enclose(Ar);
//           R = P.enclose(Ar, Rtrans);
//
// Inputs:
//           P - a probabilistic zonotope of dimension n
//           Ar - the system matrix times the time step (n, n), finite
//           Rtrans - the move of a constant input over the step (n); optional, default 0
//
// Outputs:
//           R - the probabilistic zonotope of the means of P plus D and the covariance above
//
// See also: zonotope, plus, Zonotope::enclose
//
// References:
//    [1] M. Althoff, O. Stursberg, M. Buss. "Safety assessment for stochastic linear systems using
//        enclosing hulls of probability density functions", ECC 2009.

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contSet/@probZonotope/enclose.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/prob_zonotope/prob_zonotope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "global/format.h"
#include "sets/con_zonotope/private/priv_finite.h"

#include <cstdint>
#include <string>

namespace cora::sets {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Raises unless Ar is a finite matrix (n, n).
void aux_check_matrix(const Tensor &Ar, int64_t n) {
    if (!(Ar.ndim() == 2 && Ar.size(0) == n && Ar.size(1) == n)) {
        CORA_FAIL(Error::dimension_mismatch, "Ar must be a matrix (" + std::to_string(n) + ", " +
                                                 std::to_string(n) + "), got the shape " +
                                                 shape_text(Ar.shape()));
    }
    if (!(priv_finite(Ar))) {
        CORA_FAIL(Error::wrong_value, std::string("Ar must be finite"));
    }
}

/// Raises unless Ar is a finite matrix (n, n) and Rtrans a finite point (n).
void aux_check_inputs(const Tensor &Ar, const Tensor &Rtrans, int64_t n) {
    aux_check_matrix(Ar, n);
    if (!(Rtrans.ndim() == 1 && Rtrans.size(0) == n)) {
        CORA_FAIL(Error::dimension_mismatch, "Rtrans must be a point (" + std::to_string(n) +
                                                 "), got the shape " + shape_text(Rtrans.shape()));
    }
    if (!(priv_finite(Rtrans))) {
        CORA_FAIL(Error::wrong_value, std::string("Rtrans must be finite"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

ProbZonotope ProbZonotope::enclose(const Tensor &Ar) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_matrix(Ar, dim());
    }

    // 1. result: without the move of an input
    return enclose(Ar, center().zeros_like());
}

ProbZonotope ProbZonotope::enclose(const Tensor &Ar, const Tensor &Rtrans) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(Ar, Rtrans, dim());
    }

    // 1. the map of the time step
    const Tensor E = Ar.expm();
    // 2. the moves of the points of the confidence set, and the segments from 0 to them
    const Zonotope moves = zonotope().linear_map(E - E.eye_like()).plus(Rtrans);
    const Tensor origin = center().zeros_like();
    const Zonotope D = Zonotope(origin, origin.expand_dims(0).slice(0, 0, 0)).enclose(moves);
    // 3. the covariance of the end with the larger density values (negative trace: the end)
    const bool shrinks = Ar.trace().item() < 0.0;
    const Tensor Sigma = shrinks ? E.matmul(Sigma_).matmul(E.matrix_transpose()) : Sigma_;
    // 4. result: the means grown by the moves
    return {Unchecked{}, Z_.plus(D), Sigma, gamma_};
}

} // namespace cora::sets

// ---------------------------------------  END OF CODE  ---------------------------------------- //
