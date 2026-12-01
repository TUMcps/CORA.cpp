// simulate_random - runs of a neural network controlled system from random points
//
// As CORA's simulateRandom of type standard: a fraction of the start points are corners of the
// initial set, the others random points of it; every run gets one random constant external
// input of the input set. The runs are those of simulate.
//
// Syntax:
//           x = sys.simulate_random(X0, U, t_final, time_step, points, fraction_vertices, rng);
//
// Inputs:
//           X0 - the initial set, U - the external input set (none without external inputs),
//           points - the number of runs, fraction_vertices - the share that starts at corners
//
// Outputs:
//           x - as simulate
//
// See also: simulate, verify

// Authors:       Claude Sonnet 5.5
// Written:       11-November-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@contDynamics/simulateRandom.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/cont_dynamics/neur_net_contr_sys/neur_net_contr_sys.h"
#include "global/format.h"

#include <cmath>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

// Checks ------------------------------------------------------------------------------------------

/// Raises if there is no point, or the fraction of vertices is not in [0, 1].
void aux_check_inputs(int64_t points, double fraction_vertices) {
    if (!(points >= 1 && fraction_vertices >= 0 && fraction_vertices <= 1))
        CORA_FAIL(Error::wrong_value,
                  "simulate_random: needs at least one point and a fraction in [0, 1], got " +
                      std::to_string(points) + " and " + std::to_string(fraction_vertices));
}

/// Raises if the system has external inputs but no set of them is given.
void aux_check_input_set(const std::optional<Zonotope> &U) {
    if (!(U.has_value()))
        CORA_FAIL(Error::wrong_value,
                  std::string("simulate_random: the system has external inputs; give their set"));
}

} // namespace


// ===========================================  MAIN  =========================================== //

ClosedLoopTrajectories NeurNetContrSys::simulate_random(const Zonotope &X0,
                                                        const std::optional<Zonotope> &U,
                                                        double t_final, double time_step,
                                                        int64_t points, double fraction_vertices,
                                                        Rng &rng) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) aux_check_inputs(points, fraction_vertices);

    // corners first, then inner points
    const int64_t corners = static_cast<int64_t>(std::round(fraction_vertices * double(points)));
    std::vector<Tensor> starts;
    if (corners > 0) starts.push_back(X0.rand_point(corners, rng, "extreme"));
    if (points > corners) starts.push_back(X0.rand_point(points - corners, rng, "standard"));

    // the inputs from their set
    std::optional<Tensor> u;
    if (num_external_inputs() > 0) {
        if (checks.on()) aux_check_input_set(U);
        u = U->rand_point(points, rng, "standard");
    }

    // the points as the rows (N, n) of the simulation
    return simulate(Tensor::concat(starts, -2), u, t_final, time_step);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
