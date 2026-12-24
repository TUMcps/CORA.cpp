// priv_falsify - a simulated run that violates a specification, confirmed by a reach
//
// The first sample of the simulated runs (the steps first, then the specifications, then the runs)
// whose state the specification refuses, in a window up to 1e-9. It is confirmed if the reach from
// its start point does not explode and does not verify the specifications. A sample of a float
// simulation and a reach that fails to verify prove no violation: the verdict falsified carries no
// guarantee, and only verified does.
//
// Syntax:
//           auto [run, sample] = priv_violating_run(specs, traj);
//           bool ok = priv_confirmed(sys, start, U, t_final, options, specs);
//
// Inputs:
//           sys - a plant with n states controlled by a neural network
//           specs - the specifications
//           traj - the simulated runs
//           start - the start of the violating run (n)
//           U - the set of the external inputs, if any
//           t_final - the time horizon
//           options - the options of the reach
//
// Outputs:
//           run - the violating run, -1 if none
//           sample - the sample of the violation
//           ok - whether the violation is confirmed
//
// See also: verify.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       11-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: the falsification of verify, a suggestion with no guarantee
// CORA.cpp: coracpp/neurNetContrSys/falsify_runs

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/neur_net_contr_sys/private/priv_falsify.h"
#include "cora/dynamics/neur_net_contr_sys/neur_net_contr_sys.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/tensor/tensor.h"
#include "cora/specification/specification.h"

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "dynamics/neur_net_contr_sys/private/priv_verified.h"
#include "sets/cont_set/private/priv_check_finite.h"
#include "sets/zonotope/private/priv.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether the state violates the specification: of a set specification up to the tolerance of its
/// points, so that a run within rounding of a set is no witness.
bool aux_violates(const specification::Specification &spec, const Tensor &state) {
    if (spec.type() != specification::SpecType::custom) {
        return !spec.check_points(state.reshape(Shape{1, state.shape()[0]}));
    }
    return !spec.check(Zonotope(state, state.zeros_like({0, state.shape()[0]})));
}

} // namespace


// ===========================================  MAIN  =========================================== //

bool priv_sampled_in_window(const TimedSpecification &spec, double t) {
    // 1. the window, widened by the tolerance of the sampled times
    constexpr double tol = numerics::kTimeStepMatch;
    return !spec.time || (spec.time->first <= t + tol && t <= spec.time->second + tol);
}

std::pair<int64_t, std::size_t> priv_violating_run(const TimedSpecifications &specs,
                                                   const Trajectory &traj) {
    // 1. the samples, the specifications, then the runs
    for (std::size_t k = 0; k < std::size_t(traj.num_steps()); ++k) {
        const Tensor x = traj.points_at(int64_t(k));
        for (const TimedSpecification &spec : specs) {
            if (!priv_sampled_in_window(spec, traj.t()[k])) {
                continue;
            }
            for (int64_t j = 0; j < x.shape()[0]; ++j) {
                const Tensor state = x.slice(0, j, j + 1).squeeze(0);
                // a run that diverged to NaN or infinity is no witness there
                if (priv_all_finite(state) && aux_violates(spec.spec, state)) {
                    return {j, k};
                }
            }
        }
    }
    // 2. no run violates
    return {-1, 0};
}

Tensor priv_inward_starts(const Zonotope &X0, const Tensor &x0) {
    // 1. the initial set on the host
    const sets::HostZonotope Z = sets::priv_host_zonotope(X0);
    // 2. any set but a box: towards the center
    if (!sets::priv_is_axis_box(Z)) {
        const Tensor c = X0.center();
        return c + (x0 - c) * (1.0 - std::ldexp(1.0, -40));
    }
    // 3. a box: its radii, and bounds inside them by the rounding of center, radius and sum
    std::vector<double> lo(Z.c), hi(Z.c);
    for (int64_t i = 0; i < Z.n; ++i) {
        double r = 0;
        for (int64_t k = 0; k < Z.m; ++k) {
            r += std::abs(Z.G[std::size_t(i * Z.m + k)]);
        }
        const double c = Z.c[std::size_t(i)];
        const double margin =
            double(Z.m + 4) * std::numeric_limits<double>::epsilon() * (std::abs(c) + r);
        // a side that is flat up to the margin keeps the center
        if (margin < r) {
            lo[std::size_t(i)] = c - r + margin;
            hi[std::size_t(i)] = c + r - margin;
        }
    }
    // 4. the points clamped
    return x0.maximum(Tensor::like(x0, lo, {Z.n})).minimum(Tensor::like(x0, hi, {Z.n}));
}

bool priv_in_initial_set(const Zonotope &X0, const Tensor &start) {
    // 1. the point as a zonotope without generators
    const sets::HostZonotope point{X0.dim(), 0, start.data(), {}};
    // 2. the exact test of the box or of the facets
    const std::optional<std::vector<double>> inside =
        sets::priv_contains_exactly(X0, {point}, sets::ContainsRoute::exact);
    return inside && inside->front() == 1.0;
}

bool priv_is_its_zonotope(const PolyZonotope &X0) {
    // 1. every dependent generator is one factor, and no factor serves two
    std::vector<bool> used(std::size_t(X0.num_factors()), false);
    for (const std::vector<int> &exponents : X0.exponents()) {
        int factors = 0;
        for (std::size_t j = 0; j < exponents.size(); ++j) {
            if (exponents[j] == 0) {
                continue;
            }
            if (exponents[j] != 1 || used[j] || ++factors > 1) {
                return false;
            }
            used[j] = true;
        }
        // a constant moves the center, which rounds
        if (factors == 0) {
            return false;
        }
    }
    return true;
}

bool priv_confirmed(const NeurNetContrSys &sys, const Tensor &start,
                    const std::optional<Zonotope> &U, double t_final,
                    const ClosedLoopOptions &options, const TimedSpecifications &specs) {
    // 1. the reach from the point
    const PolyZonotope point{Zonotope(start, start.zeros_like({0, sys.dim()}))};
    const ReachSet<PolyZonotope> R = sys.reach(point, U, t_final, options);
    // 2. a reach that exploded shows nothing about the run
    return !priv_verified(sys, specs, R, options, t_final) && !R.exploded;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
