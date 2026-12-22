// benchmark_neur_net_vcas - one step of the VCAS loop of ARCH-COMP
//
// The advisories of the vertical collision avoidance system, its plant and one step of the reach:
// the network of the previous advisory is enclosed over the set of states, the next advisory is
// the one whose score is strictly the largest on the whole set, and the set is stepped with its
// acceleration (the report's compliance rule). The benchmark and the test against CORALean's
// neurNetContrSys.reachSwitched share it.
//
// Syntax:
//           int next = cora::bench::vcas_step(nets, middle, adv, R);
//
// Inputs:
//           nets - the nine networks, one per previous advisory
//           middle - whether the middle acceleration of an advisory is flown, else the worst
//           adv - the advisory of the step before, 1 ... 9
//           R - the set of states (h, hdot, tau), replaced by the one after the step
//           script_rule - whether the script's rule holds (0 whenever hdot complies), not the
//             report's (0 only if the advisory stays)
//
// Outputs:
//           next - the advisory of this step, 1 ... 9, or -1 with R unchanged if none is strictly
//             ahead on the whole set
//
// See also: benchmark_neur_net_contr_reach_vcas.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       11-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contDynamics/neurNetContrSys/example_neuralNet_reach_07_VCAS.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "benchmark_neur_net.h"
#include "cora/cora.h"
#include "cora/nn/neural_network/options/nn_options.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cora::bench {

constexpr double kG = 32.2;
constexpr int kAdvisories = 9, kSteps = 10;

/// The accelerations of an advisory (worst, middle, best) and the climb rates that comply with it.
struct Advisory {
    std::array<double, 3> acc;
    double comply_lo, comply_hi;
};

inline const std::array<Advisory, kAdvisories> &vcas_advisories() {
    static const std::array<Advisory, kAdvisories> table{{
        {{-kG / 8, 0, kG / 8}, -kInf, -kInf},             // COC (nothing complies)
        {{-kG / 3, -7 * kG / 24, -kG / 4}, -kInf, 0},     // DNC
        {{kG / 4, 7 * kG / 24, kG / 3}, 0, kInf},         // DND
        {{-kG / 3, -7 * kG / 24, -kG / 4}, -kInf, -1500}, // DES1500
        {{kG / 4, 7 * kG / 24, kG / 3}, 1500, kInf},      // CL1500
        {{-kG / 3, -kG / 3, -kG / 3}, -kInf, -1500},      // SDES1500
        {{kG / 3, kG / 3, kG / 3}, 1500, kInf},           // SCL1500
        {{-kG / 3, -kG / 3, -kG / 3}, -kInf, -2500},      // SDES2500
        {{kG / 3, kG / 3, kG / 3}, 2500, kInf},           // SCL2500
    }};
    return table;
}

/// The nine networks, one per previous advisory.
inline std::vector<nn::NeuralNetwork> vcas_networks() {
    std::vector<nn::NeuralNetwork> nets;
    for (int i = 1; i <= kAdvisories; ++i) {
        nets.push_back(load_network("vcas_" + std::to_string(i)));
    }
    return nets;
}

/// The state after one step with the acceleration a: h - hdot - a/2, hdot + a, tau - 1.
inline Tensor vcas_step_matrix() { return Tensor::from_data({1, -1, 0, 0, 1, 0, 0, 0, 1}, {3, 3}); }

/// The initial set of an instance: h in [-133, -129], hdot0, tau = 25.
inline sets::PolyZonotope vcas_start(double hdot0) {
    return box_poly({-133, hdot0, 25}, {-129, hdot0, 25});
}

/// The advisory whose score is strictly above every other one on the whole set, else -1: with a
/// tie the network may take another advisory.
inline int vcas_winner(const sets::Interval &scores) {
    const std::vector<double> lo = scores.inf().data(), hi = scores.sup().data();
    for (int j = 0; j < kAdvisories; ++j) {
        bool wins = true;
        for (int i = 0; i < kAdvisories; ++i) {
            wins = wins && (i == j || hi[std::size_t(i)] < lo[std::size_t(j)]);
        }
        if (wins) {
            return j + 1;
        }
    }
    return -1;
}

/// One step of the loop.
inline int vcas_step(const std::vector<nn::NeuralNetwork> &nets, bool middle, int adv,
                     sets::PolyZonotope &R, bool script_rule = false) {
    // the advisory that beats every other one for the whole set
    const int next =
        vcas_winner(nets[std::size_t(adv - 1)].evaluate(R, nn::NnOptions{}).zonotope().interval());
    if (next < 0) {
        return next;
    }
    // the acceleration: 0 where the climb rate complies and the advisory stays (the report)
    const Advisory &a = vcas_advisories()[std::size_t(next - 1)];
    const double choice = a.acc[middle ? 1 : 0];
    const sets::Interval box = R.zonotope().interval();
    const double hl = box.inf().data()[1], hu = box.sup().data()[1];
    const bool contained = a.comply_lo <= hl && hu <= a.comply_hi;
    const bool meets = !(hu < a.comply_lo || hl > a.comply_hi);
    const bool same = script_rule || next == adv;
    R = R.linear_map(vcas_step_matrix());
    if (same && contained) {
        R = R.plus(Tensor::from_data({0.0, 0.0, -1.0}, {3}));
    } else if (same && meets) {
        // the hull of the accelerations 0 and the choice: a segment along (-1/2, 1, 0)
        const double mid = choice / 2, half = std::abs(choice) / 2;
        R = R.plus(sets::Zonotope(Tensor::from_data({-0.5 * mid, mid, -1.0}, {3}),
                                  Tensor::from_data({-0.5 * half, half, 0.0}, {1, 3})));
    } else {
        R = R.plus(Tensor::from_data({-0.5 * choice, choice, -1.0}, {3}));
    }
    return next;
}

} // namespace cora::bench

// ---------------------------------------  END OF CODE  ---------------------------------------- //
