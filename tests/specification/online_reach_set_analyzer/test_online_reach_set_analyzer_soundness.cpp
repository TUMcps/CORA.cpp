// test_online_reach_set_analyzer_soundness - random formulas on the rotation, observed online

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Florian Lercher
// CORA: specification/onlineReachSetAnalyzer.m:onlineReachSetAnalyzer
// CORA: specification/onlineReachSetAnalyzer.m:observeSet
// CORA: specification/onlineReachSetAnalyzer.m:forcePropagation
// CORA: specification/onlineReachSetAnalyzer.m:getVerdict
// CORA: specification/onlineAnalyzerNode.m:onlineAnalyzerNode
// CORA: specification/onlineAnalyzerNode.m:addChild
// CORA: specification/onlineAnalyzerNode.m:addParent
// CORA: specification/onlineAnalyzerNode.m:observeSet
// CORA: specification/onlineAnalyzerNode.m:propagate
// CORA: specification/onlineAnalyzerNode.m:setPropagated
// PROPERTY: specification/onlineReachSetAnalyzer.m:onlineReachSetAnalyzer
// PROPERTY: specification/onlineReachSetAnalyzer.m:observeSet
// PROPERTY: specification/onlineReachSetAnalyzer.m:forcePropagation
// PROPERTY: specification/onlineReachSetAnalyzer.m:getVerdict
// PROPERTY: specification/onlineAnalyzerNode.m:onlineAnalyzerNode
// PROPERTY: specification/onlineAnalyzerNode.m:addChild
// PROPERTY: specification/onlineAnalyzerNode.m:addParent
// PROPERTY: specification/onlineAnalyzerNode.m:observeSet
// PROPERTY: specification/onlineAnalyzerNode.m:propagate
// PROPERTY: specification/onlineAnalyzerNode.m:setPropagated

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/algorithms/standard.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/four_valued.h"
#include "cora/specification/online_reach_set_analyzer.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"
#include "specification/stl/stl_temporal_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::specification;
using cora::dynamics::LinearSys;
namespace alg = cora::dynamics::alg;
using cora::dynamics::ReachSet;
using cora::sets::Set;
using cora::sets::Zonotope;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The rotation x' = (-x2, x1) from the point (0, -1), steps of 0.25 up to t_final.
ReachSet<> rotation(double t_final) {
    const LinearSys sys(Tensor({{0.0, -1.0}, {1.0, 0.0}}));
    const Zonotope X0(test::vec({0, -1}), Tensor::zeros({0, 2}));
    return sys.reach({.initial_set = X0, .t_final = t_final},
                     alg::Standard{.time_step = 0.25, .taylor_terms = 10, .zonotope_order = 10});
}

/// The verdict of phi after observing the steps of R in order, each over [t_k, t_k+1) and the
/// last closed, then a forced propagation; conclusive is set to false if a conclusive verdict
/// changed on the way.
FourValued online(const Stl &phi, const ReachSet<> &R, int64_t freq, bool drop, bool &stable) {
    OnlineReachSetAnalyzer a(phi, freq, drop);
    FourValued seen = FourValued::inconclusive;
    const std::size_t K = R.time_interval.size();
    for (std::size_t k = 0; k < K; ++k) {
        const double lo = static_cast<double>(k) * 0.25;
        a.observe_set(Set(R.time_interval[k]), StlInterval(lo, lo + 0.25, true, k + 1 == K));
        const FourValued v = a.get_verdict();
        if (seen == FourValued::true_ || seen == FourValued::false_) {
            stable = stable && v == seen;
        }
        seen = v;
    }
    a.force_propagation();
    const FourValued v = a.get_verdict();
    if (seen == FourValued::true_ || seen == FourValued::false_) {
        stable = stable && v == seen;
    }
    return v;
}

/// Stated property (Lercher and Althoff 2024, Cor. 1): a verdict true (false) on the reachable
/// set of the rotation holds (fails) for its trajectory, whatever the frequency, with or without
/// dropping, and a conclusive verdict never changes.
void soundness(const std::string &b) {
    // the reachable set of the rotation from (0, -1) and its trajectory (sin t, -cos t)
    const ReachSet<> R = rotation(4.0);
    std::vector<double> t;
    std::vector<double> xs;
    for (int k = 0; k <= 4 * 64; ++k) {
        t.push_back(k / 64.0);
        xs.push_back(std::sin(t.back()));
        xs.push_back(-std::cos(t.back()));
    }
    const Tensor x = Tensor::from_data(xs, {static_cast<int64_t>(t.size()), 2});
    // random formulas within the horizon of the reachable set
    Rng rng(37);
    int decided = 0, tried = 0;
    bool sound = true, same = true, stable = true;
    for (int k = 0; k < 50; ++k) {
        const Stl phi = stl_test::random_temporal(rng, 2).desugar();
        if (phi.maximum_time() > 3.5) {
            continue;
        }
        ++tried;
        const FourValued v = online(phi, R, 1, true, stable);
        for (const int64_t freq : {0, 2, 3}) {
            same = same && online(phi, R, freq, true, stable) == v;
        }
        same = same && online(phi, R, 1, false, stable) == v;
        if (v == FourValued::true_ || v == FourValued::false_) {
            ++decided;
            sound = sound && phi.model_check_trace(x, t) == (v == FourValued::true_);
        }
    }
    check(sound, b + ": a conclusive verdict holds for the trajectory");
    check(same, b + ": the verdict does not depend on the propagation");
    check(stable, b + ": a conclusive verdict never changes");
    check(tried > 20 && decided > 5, b + ": enough formulas are decided");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(soundness);
    return test::finish("test_online_reach_set_analyzer_soundness");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
