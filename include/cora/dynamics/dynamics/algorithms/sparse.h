// sparse - the "sparse" algorithm (SINDy) of the system identification
//
// The support of the coefficients by sequentially thresholded least squares (|c| < threshold
// dropped, the rest refit) [1], then the rank of the dynamic mode decomposition on that support
// whose simulation fits best. Choose it for a nonlinear system whose right-hand side is a sparse
// sum of known templates.
//
// Syntax:
//           NonlinearSys::identify(trajectories, alg::Sparse{.threshold = 1e-2});
//
// Options:
//           threshold - the smallest magnitude of a coefficient that is kept; >= 0 and finite;
//             default: 1e-2
//           iterations - the most rounds of thresholding; >= 1; default: 10
//
// See also: nonlinear_sys.h, dmd.h
//
// References:
//    [1] S. L. Brunton, J. L. Proctor, J. N. Kutz. "Discovering governing equations from data by
//        sparse identification of nonlinear dynamical systems", PNAS 113(15), 2016, pp. 3932-3937.
//    [2] J. L. Proctor, S. L. Brunton, J. N. Kutz. "Dynamic mode decomposition with control", SIAM
//        Journal on Applied Dynamical Systems 15(1), 2016, pp. 142-161.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   08-December-2026
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: contDynamics/@nonlinearSys/private/priv_identifySparse.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/global/options.h"

#include <tuple>

namespace cora::dynamics::alg {
/// The identification "sparse", SINDy [5]: the support of the coefficients by sequentially
/// thresholded least squares (|c| < threshold dropped, the rest refit), then the rank of the
/// dynamic mode decomposition on that support whose simulation fits best.
struct Sparse {
    double threshold = 1e-2; ///< the smallest magnitude of a coefficient that is kept
    int iterations = 10;     ///< the most rounds of thresholding

    /// The name of the algorithm, "sparse".
    static constexpr const char *name = "sparse";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "Sparse";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::Sparse";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(field("threshold", &Sparse::threshold, options::nonnegative()),
                               field("iterations", &Sparse::iterations, options::at_least(1)));
    }
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
