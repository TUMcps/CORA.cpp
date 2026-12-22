// test_lean_nncs_vcas - the VCAS loop against the oracle's neurNetContrSys.reachSwitched
//
// The reach of the VCAS benchmark (cora::bench::vcas_step: NeuralNetwork::evaluate on a polynomial
// zonotope, the advisory that is strictly the largest, the affine step of the plant under the
// report's compliance rule) is CORALean's SwitchedNetLoop.reachPolyFloat, bit for bit at nearest:
// the advisory and the set after each of the ten steps, for all eight instances with their
// networks. Where an advisory is not determined the oracle stops at the same step.

// Authors:       Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/neur_net_contr_sys.h"
#include "cora/global/oracle/neural_network.h"
#include "cora/global/oracle/poly_zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/sets/poly_zonotope/poly_zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include "benchmark_neur_net_vcas.h"
#include "benchmark_run.h" // IWYU pragma: keep (CMake gives its reader the data)

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::nn;

namespace bench = cora::bench;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The loop as the oracle takes it, with the middle or the worst acceleration of an advisory.
lean::SwitchedLoop aux_loop(const std::vector<NeuralNetwork> &nets, bool middle) {
    lean::SwitchedLoop loop;
    for (const NeuralNetwork &nn : nets) {
        std::vector<lean::NnLayer> layers;
        for (std::size_t k = 0; k < nn.pairs().layers.size(); ++k) {
            layers.push_back(lean::NnLayer::linear(nn.pairs().layers[k].W, nn.pairs().layers[k].b));
            if (nn.pairs().activations[k] == Activation::relu) {
                layers.push_back(lean::NnLayer::relu());
            }
        }
        loop.nets.push_back(std::move(layers));
    }
    loop.A = bench::vcas_step_matrix();
    loop.d = Tensor::from_data({-0.5, 1.0, 0.0}, {3});
    loop.b = Tensor::from_data({0.0, 0.0, -1.0}, {3});
    std::vector<double> act;
    for (const bench::Advisory &a : bench::vcas_advisories()) {
        act.push_back(a.acc[middle ? 1 : 0]);
        loop.comply.emplace_back();
        // COC has no compliant climb rate
        if (a.comply_lo != a.comply_hi) {
            loop.comply.back() = std::make_pair(a.comply_lo, a.comply_hi);
        }
    }
    loop.act = Tensor::from_data(act, {bench::kAdvisories});
    loop.watch = 1;
    return loop;
}

/// The ten steps of an instance, CORA.cpp's and the oracle's.
void aux_compare(const std::vector<NeuralNetwork> &nets, bool middle, double hdot0) {
    const std::string name =
        std::string(middle ? "middle " : "worst ") + std::to_string(int(-10 * hdot0));
    // CORA.cpp's run, up to the first step without a determined advisory
    PolyZonotope R = bench::vcas_start(hdot0);
    std::vector<PolyZonotope> sets;
    std::vector<int64_t> advisories;
    for (int k = 0, adv = 1; k < bench::kSteps && adv > 0; ++k) {
        adv = bench::vcas_step(nets, middle, adv, R);
        if (adv > 0) {
            sets.push_back(R);
            advisories.push_back(adv - 1);
        }
    }
    // the oracle's run over as many steps, and one more where CORA.cpp stops early
    const lean::SwitchedLoop loop = aux_loop(nets, middle);
    const lean::PolyZonotope X0(bench::vcas_start(hdot0));
    const int steps = int(sets.size());
    if (steps < bench::kSteps) {
        test::check(!lean::reach_switched(loop, X0, 0, steps + 1).has_value(),
                    name + ": the oracle stops at the same step");
    }
    const std::optional<lean::SwitchedReach> theirs = lean::reach_switched(loop, X0, 0, steps);
    test::check(theirs.has_value() && theirs->advisories == advisories &&
                    theirs->time_point.size() == sets.size(),
                name + ": the advisories");
    for (std::size_t k = 0; theirs && k < std::min(sets.size(), theirs->time_point.size()); ++k) {
        oracle::check_renamed(name + " step " + std::to_string(k + 1), sets[k],
                              theirs->time_point[k]);
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    oracle::run("neurNetContrSys.reachSwitched", [&](oracle::Random &) {
        const std::vector<NeuralNetwork> nets = bench::vcas_networks();
        for (const bool middle : {true, false}) {
            for (const double hdot0 : {-19.5, -22.5, -25.5, -28.5}) {
                aux_compare(nets, middle, hdot0);
            }
        }
    });
    return test::finish("lean neurNetContrSys reachSwitched");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
