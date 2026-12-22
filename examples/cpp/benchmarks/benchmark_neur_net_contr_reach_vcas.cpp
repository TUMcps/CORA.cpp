// benchmark_neur_net_contr_reach_vcas - the VCAS instances of ARCH-COMP 2026
//
// The vertical collision avoidance system has discrete time steps and nine controllers, which
// CORA's neurNetContrSys does not run; CORA's example_neuralNet_reach_07_VCAS.m is its own loop
// over the nine ReLU networks, the advisory of the previous step choosing the network. This is that
// loop, composed of NeuralNetwork::evaluate on a polynomial zonotope and the affine step of the
// plant (benchmark_neur_net_vcas.h). Random runs first (10; a violation is FALSIFIED), then the
// reach: per step the logits are enclosed, the advisory is the one that is strictly ahead of all
// others on the whole set (else UNKNOWN), the acceleration is the middle or worst one of the
// advisory, or 0 by the report's compliance rule (the advisory is the previous one and hdot
// complies; a set that complies in part takes the hull), CORACPP_VCAS_RULE=script takes the
// script's (0 whenever hdot complies). The unsafe set |h| <= 100 is checked after every step k
// = 1..10, as the report states (the script checks the last only).
//
// Syntax:
//           benchmark_neur_net_contr_reach_vcas [instance ...]
//
// Outputs:
//           one line per instance on stdout
//
// See also: benchmark_neur_net_contr_reach_acc.cpp, benchmark_neur_net.h

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5, Claude Sonnet 5.6
// Written:       11-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contDynamics/neurNetContrSys/example_neuralNet_reach_07_VCAS.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "benchmark_neur_net.h"
#include "benchmark_neur_net_vcas.h"
#include "benchmark_run.h"
#include "cora/cora.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::nn;
using cora::bench::Advisory;
using cora::bench::AinncsInstance;
using cora::bench::kSteps;
using cora::bench::vcas_advisories;
using cora::bench::vcas_networks;
using cora::bench::vcas_start;
using cora::bench::vcas_step;

/// Whether a state (h, hdot, tau) is in the unsafe set of the script.
bool aux_unsafe(double h, double hdot, double tau) {
    return -100 <= h && h <= 100 && -1000 <= hdot && hdot <= 1000 && 25 - kSteps <= tau &&
           tau <= 25;
}

/// The runs from random points of R0: the advisory of the first maximal logit, the acceleration of
/// the report's rule on a point; whether a run reaches the unsafe set (the first one is in out).
bool aux_simulate(bool middle, double hdot0, const std::vector<NeuralNetwork> &nets, Rng &rng,
                  ClosedLoopVerdict &out) {
    const auto &advisories = vcas_advisories();
    std::vector<double> u(10);
    rng.uniform(u.data(), u.size(), 0.0, 1.0);
    for (const double ui : u) {
        // the state, the start of the run, and the advisory of the step before
        double x[3] = {-133 + 4 * ui, hdot0, 25};
        const std::array<double, 3> x0{x[0], x[1], x[2]};
        int adv = 1;
        bool violated = false;
        int k = 0;
        while (k < kSteps && !violated) {
            ++k;
            const std::vector<double> logits =
                nets[std::size_t(adv - 1)]
                    .evaluate(Tensor::from_data({x[0], x[1], x[2]}, {1, 3}))
                    .data();
            const int next =
                int(std::max_element(logits.begin(), logits.end()) - logits.begin()) + 1;
            const Advisory &a = advisories[std::size_t(next - 1)];
            const double choice = a.acc[middle ? 1 : 0];
            // the report's rule: 0 only if the advisory is the previous one and hdot complies
            const bool complies = a.comply_lo <= x[1] && x[1] <= a.comply_hi;
            const double acc =
                (next == adv || cora::bench::env_flag("CORACPP_VCAS_RULE")) && complies ? 0.0
                                                                                        : choice;
            x[0] += -x[1] - 0.5 * acc;
            x[1] += acc;
            x[2] -= 1;
            adv = next;
            violated = aux_unsafe(x[0], x[1], x[2]);
        }
        if (violated) {
            out.violating_start = Tensor::from_data({x0[0], x0[1], x0[2]}, {3});
            out.violating_state = Tensor::from_data({x[0], x[1], x[2]}, {3});
            out.violation_time = k;
            return true;
        }
    }
    return false;
}

/// The reach of the script's loop; the verdict is VERIFIED when all ten steps are done and no set
/// meets the unsafe set, UNKNOWN when the advisory is not determined or a set meets it.
ClosedLoopVerdict aux_reach(bool middle, double hdot0, const std::vector<NeuralNetwork> &nets,
                            bool script_rule) {
    ClosedLoopVerdict out;
    PolyZonotope R = vcas_start(hdot0);
    int adv = 1;
    for (int k = 1; k <= kSteps; ++k) {
        adv = vcas_step(nets, middle, adv, R, script_rule);
        if (adv < 0) {
            std::cerr << "  unable to determine the maximum at step " << k << '\n';
            return out;
        }
        // the unsafe set after step k (the script: the last step only)
        const Interval now = R.zonotope().interval();
        const double h_lo = now.inf().data()[0], h_hi = now.sup().data()[0];
        out.time_reached = k;
        if ((!script_rule || k == kSteps) && !(h_hi < -100 || h_lo > 100)) {
            std::cerr << "  the set at step " << k << " has h in [" << h_lo << ", " << h_hi
                      << "]\n";
            return out;
        }
    }
    out.verdict = Verdict::verified;
    return out;
}

/// One instance: the random runs, then the reach if none violates.
ClosedLoopVerdict aux_vcas(bool middle, double hdot0, Rng &rng) {
    const std::vector<NeuralNetwork> nets = vcas_networks();
    ClosedLoopVerdict out;
    if (aux_simulate(middle, hdot0, nets, rng, out)) {
        out.verdict = Verdict::falsified;
        return out;
    }
    return aux_reach(middle, hdot0, nets, cora::bench::env_flag("CORACPP_VCAS_RULE"));
}

std::vector<AinncsInstance> aux_instances() {
    // CORA's verdicts and times of the report (Table 1)
    struct Row {
        bool middle;
        double hdot0;
        Verdict expected;
        double seconds;
    };
    const Verdict V = Verdict::verified, F = Verdict::falsified;
    const std::vector<Row> rows{{true, -19.5, V, 0.215},  {true, -22.5, V, 0.129},
                                {true, -25.5, F, 0.065},  {true, -28.5, F, 0.064},
                                {false, -19.5, V, 0.118}, {false, -22.5, F, 0.061},
                                {false, -25.5, F, 0.042}, {false, -28.5, F, 0.032}};
    std::vector<AinncsInstance> v;
    for (const Row &r : rows) {
        char label[32];
        std::snprintf(label, sizeof label, "%s-%.1f", r.middle ? "middle" : "worst", -r.hdot0);
        v.push_back({"VCAS", label, r.expected, r.seconds,
                     [=](Rng &rng) { return aux_vcas(r.middle, r.hdot0, rng); }});
    }
    return v;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main(int argc, char **argv) { return cora::bench::run_instances(argc, argv, aux_instances); }

// ---------------------------------------  END OF CODE  ---------------------------------------- //
