// test_trajectory_analyzer_soundness - the Boolean signals of random trajectories, point by point

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl
// CORA: specification/trajectoryAnalyzer.m:trajectoryAnalyzer
// CORA: specification/trajectoryAnalyzer.m:analyze
// PROPERTY: specification/trajectoryAnalyzer.m:trajectoryAnalyzer
// PROPERTY: specification/trajectoryAnalyzer.m:analyze

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/specification/atomic_proposition.h"
#include "cora/specification/finite_signal.h"
#include "cora/specification/trajectory_analyzer.h"
#include "testing.h"

#include <map>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::specification;
using cora::dynamics::Trajectory;
using cora::sets::Polytope;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Property: along every sample of a random trajectory (two runs, increasing random times), the
/// signal of a proposition at a sample time is the value of the proposition at its state, and it
/// keeps that value up to the next sample time; the last sample only ends the last cell (as CORA).
void soundness(const std::string &b) {
    Rng rng(41);
    bool pointwise = true, held = true;
    int flips = 0;
    for (int trial = 0; trial < 30; ++trial) {
        const int K = 12;
        std::vector<double> t = {0};
        for (int k = 1; k < K; ++k) {
            t.push_back(t.back() + rng.uniform(0.1, 1.0));
        }
        // two runs of a random walk in the plane
        std::vector<double> x;
        for (int m = 0; m < 2; ++m) {
            double p = 0, q = 0;
            for (int k = 0; k < K; ++k) {
                const std::vector<double> u = rng.uniform(2, -1.0, 1.0);
                p += u[0];
                q += u[1];
                x.push_back(p);
                x.push_back(q);
            }
        }
        // two random halfspaces a x <= c
        std::vector<std::vector<double>> hs;
        std::map<std::string, AtomicProposition> aps;
        for (int i = 0; i < 2; ++i) {
            const std::vector<double> u = rng.uniform(3, -1.0, 1.0);
            hs.push_back(u);
            aps.emplace("p" + std::to_string(i),
                        AtomicProposition(Polytope(Tensor::from_data({u[0], u[1]}, {1, 2}),
                                                   Tensor::from_data({u[2]}, {1}))));
        }
        const TrajectoryAnalyzer a(
            aps, Trajectory(std::nullopt, Tensor::from_data(x, {2, 1, K, 2}), std::nullopt, t));
        for (int m = 0; m < 2; ++m) {
            const auto s = a.analyze(m, 0);
            for (int i = 0; i < 2; ++i) {
                const FiniteSignal<bool> &sig = s.at("p" + std::to_string(i));
                for (int k = 0; k + 1 < K; ++k) {
                    const double *z = &x[2 * (m * K + k)];
                    const bool v = hs[i][0] * z[0] + hs[i][1] * z[1] <= hs[i][2];
                    pointwise = pointwise && sig.at(t[k]) == v;
                    held = held && sig.at((t[k] + t[k + 1]) / 2) == v;
                    flips += k > 0 && sig.at(t[k]) != sig.at(t[k - 1]);
                }
                // the last sample only closes the last cell, which keeps its value
                held = held && sig.at(t[K - 1]) == sig.at((t[K - 2] + t[K - 1]) / 2);
            }
        }
    }
    check(pointwise, b + ": the signal at a sample time is the proposition at its state");
    check(held, b + ": the value holds up to the next sample");
    check(flips > 20, b + ": the propositions change along the runs");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(soundness);
    return test::finish("test_trajectory_analyzer_soundness");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
