// simulate_random - runs of a neural network controlled system from random points
//
// A fraction of the start points are corners of the
// initial set, the others random points of it; every run gets one random constant external
// input of the input set. The runs are those of simulate.
//
// Syntax:
//           x = sys.simulate_random(X0, U, t_final, time_step, num_samples, fraction_vertices);
//           x = sys.simulate_random(X0, U, t_final, time_step, num_samples, fraction_vertices,
//             rng);
//
// Inputs:
//           X0 - the initial set, U - the external input set (none without external inputs),
//           num_samples - the number of runs, fraction_vertices - the share that starts at corners,
//           rng - the random generator, optional (default: a fresh Rng(kSeed), the same runs)
//
// Outputs:
//           x - as simulate
//
// See also: simulate, verify

// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   09-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@contDynamics/simulateRandom.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/neur_net_contr_sys/neur_net_contr_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/neur_net_contr_sys/private/priv_falsify.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
/// The runs with the draws of a fresh generator Rng(kSeed): the same at each call.
Trajectory aux_seeded(const NeurNetContrSys &sys, const Zonotope &X0,
                      const std::optional<Zonotope> &U, double t_final, double time_step,
                      int64_t num_samples, double fraction_vertices) {
    Rng rng(kSeed);
    return sys.simulate_random(X0, U, t_final, time_step, num_samples, fraction_vertices, rng);
}

/// The start points: the corners of the set first, then inner points, as rows (N, n).
Tensor aux_start_points(const Zonotope &X0, int64_t num_samples, double fraction_vertices,
                        Rng &rng) {
    const int64_t corners =
        static_cast<int64_t>(std::round(fraction_vertices * double(num_samples)));
    std::vector<Tensor> starts;
    if (corners > 0) {
        starts.push_back(X0.rand_point(corners, "extreme", rng));
    }
    if (num_samples > corners) {
        starts.push_back(X0.rand_point(num_samples - corners, "standard", rng));
    }
    return Tensor::concat(starts, -2);
}


// Checks ------------------------------------------------------------------------------------------

/// Raises if there is no point, the fraction of vertices is not in [0, 1], or the system has
/// external inputs but no set of them is given.
void aux_check_inputs(const NeurNetContrSys &self, const std::optional<Zonotope> &U,
                      int64_t num_samples, double fraction_vertices) {
    if (!(num_samples >= 1 && fraction_vertices >= 0 && fraction_vertices <= 1)) {
        CORA_FAIL(Error::wrong_value, "needs at least one point and a fraction in [0, 1], got " +
                                          std::to_string(num_samples) + " and " +
                                          std::to_string(fraction_vertices));
    }
    if (!(self.num_external_inputs() == 0 || U.has_value())) {
        CORA_FAIL(Error::wrong_value,
                  std::string("the system has external inputs; give their set"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::pair<Tensor, std::optional<Tensor>>
priv_random_starts(const NeurNetContrSys &sys, const Zonotope &X0, const std::optional<Zonotope> &U,
                   int64_t num_samples, double fraction_vertices, Rng &rng) {
    // 1. the start points: corners first, then inner points
    Tensor x0 = aux_start_points(X0, num_samples, fraction_vertices, rng);
    // 2. the inputs from their set, if the system has any
    std::optional<Tensor> u =
        sys.num_external_inputs() > 0
            ? std::optional<Tensor>(U->rand_point(num_samples, "standard", rng))
            : std::nullopt;
    return {std::move(x0), std::move(u)};
}

Trajectory NeurNetContrSys::simulate_random(const Zonotope &X0, const std::optional<Zonotope> &U,
                                            double t_final, double time_step, int64_t num_samples,
                                            double fraction_vertices, Rng &rng) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, U, num_samples, fraction_vertices);
    }

    // 1. the start points and the inputs
    const auto [x0, u] = priv_random_starts(*this, X0, U, num_samples, fraction_vertices, rng);
    // 2. the simulation from the points as the rows (N, n)
    return simulate(x0, u, t_final, time_step);
}

Trajectory NeurNetContrSys::simulate_random(const Zonotope &X0, const std::optional<Zonotope> &U,
                                            double t_final, double time_step, int64_t num_samples,
                                            double fraction_vertices) const {
    // 1. the trajectories of a fresh generator
    return aux_seeded(*this, X0, U, t_final, time_step, num_samples, fraction_vertices);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
