// random_gaussian - the "gaussian" sampling of simulate_random: normal draws inside the sets
//
// The trajectories of simulate_random from start points and inputs drawn from a normal
// distribution fitted to each set: the covariance is that of the set's enclosing ellipsoid divided
// by the p_conf quantile of the chi-squared distribution, so that a draw lies in the ellipsoid with
// probability p_conf; draws outside the set are drawn again. The input is piecewise constant,
// nr_const_inp pieces of equal length, one draw per piece; the system's own simulation algorithm
// runs each piece, sampled every time_step.
//
// Syntax:
//           sys.simulate_random(problem, alg::RandomGaussian{.p_conf = 0.9}, 20, rng);
//
// Options:
//           time_step - the sampling step; 0 or positive and finite; default: 0, every step
//           p_conf - the probability that a draw lies in the enclosing ellipsoid, in (0, 1);
//             default: 0.8
//           nr_const_inp - the number of constant input pieces, at least 1; default: 1
//
// See also: random_standard.h, random_rrt.h, linear_sys.h, nonlinear_sys.h
//
// References:
//    [1] M. Siotani. "Tolerance regions for a multivariate normal population", Annals of the
//        Institute of Statistical Mathematics 16(1), 1964, pp. 135-153.

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@contDynamics/private/priv_simulateGaussian.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/algorithms/common_options.h"
#include "cora/global/options.h"

#include <cstdint>
#include <tuple>

namespace cora::dynamics::alg {
/// The trajectories from normal draws inside the initial and the input set.
struct RandomGaussian {
    double time_step = 0;     ///< the sampling step; 0: every integration step
    double p_conf = 0.8;      ///< the probability of a draw inside the enclosing ellipsoid
    int64_t nr_const_inp = 1; ///< the number of constant pieces of the input

    /// The name of the algorithm, "gaussian".
    static constexpr const char *name = "gaussian";

    /// The name of the struct in the messages that refuse its options.
    static constexpr const char *type = "RandomGaussian";
    /// How a call writes the algorithm, as the examples of the messages show it.
    static constexpr const char *call = "alg::RandomGaussian";

    /// The fields of the options: their names and members, for the checks and the Python keywords.
    static constexpr auto fields() {
        return std::make_tuple(
            field("time_step", &RandomGaussian::time_step, options::sampling_step),
            field("p_conf", &RandomGaussian::p_conf,
                  options::range(0, 1).but(
                      {.doc = "the probability that a draw lies in the enclosing ellipsoid",
                       .min_open = true,
                       .max_open = true,
                       .example = "0.9"})),
            field("nr_const_inp", &RandomGaussian::nr_const_inp,
                  options::at_least(1).but(
                      {.doc = "the number of constant pieces of the input", .example = "4"})));
    }
};

} // namespace cora::dynamics::alg

// ---------------------------------------  END OF CODE  ---------------------------------------- //
