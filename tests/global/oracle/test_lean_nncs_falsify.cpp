// test_lean_nncs_falsify - the certificate of a falsified closed loop against CORALean
//
// priv_confirmed, the step end at which the reach from a start state lies wholly in violation of a
// specification, against neurNetContrSys.falsifyReach (falsifyTreesFloat, proved by
// falsifyTreesFloat_sound): whether it is shown, and at which time. The unsafe and safe sets are
// half-planes placed at the ends of the box of a step's set, so that one ulp decides. The other
// backends round the sets an ulp apart from the oracle: there the half-planes stand kBeside off the
// ends, within which both decide alike.

// Authors:       Claude Sonnet 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/neurNetContrSys/falsify

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/neur_net_contr_sys/neur_net_contr_sys.h"
#include "cora/dynamics/nonlinear_sys/algorithms/error_bound.h"
#include "cora/global/oracle/neur_net_contr_sys.h"
#include "cora/global/oracle/neural_network.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "dynamics/neur_net_contr_sys/neur_net_contr_sys_fixture.h"
#include "dynamics/neur_net_contr_sys/private/priv_confirmed.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::specification;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kPeriod = 0.125;
constexpr double kStep = 0.03125;
constexpr double kHorizon = 0.5;
/// The distance of the half-planes from a box's end on a backend that is not bit-exact.
constexpr double kBeside = 1e-9;

/// The plant's network in the oracle's layers.
std::vector<lean::NnLayer> aux_layers() {
    const cora::nn::NeuralNetwork nn = fixture::network();
    std::vector<lean::NnLayer> out;
    for (const auto &layer : nn.pairs().layers) {
        out.push_back(lean::NnLayer::linear(layer.W, layer.b));
        out.push_back(lean::NnLayer::tanh());
    }
    return out;
}

ClosedLoopOptions aux_options() {
    ClosedLoopOptions o = fixture::options();
    o.plant.time_step = kStep;
    o.plant.error_bound = alg::ErrorBound::loop;
    return o;
}

/// The half-plane s x_d <= b on a window, unsafe or safe.
struct Bound {
    int64_t dim;
    double s, b;
    bool unsafe;
    std::optional<std::pair<double, double>> window = std::nullopt;
};

/// priv_confirmed against falsifyReach from x0 under the input u; whether it is shown.
bool aux_compare(const std::string &what, const Tensor &x0, const Tensor &u,
                 const std::vector<Bound> &bounds) {
    const NeurNetContrSys sys(fixture::plant(), fixture::network(), kPeriod);
    const ClosedLoopOptions options = aux_options();
    TimedSpecifications mine;
    std::vector<lean::ClosedLoopSpec> theirs;
    for (const Bound &c : bounds) {
        const Tensor A = c.dim == 0 ? Tensor({{c.s, 0.0}}) : Tensor({{0.0, c.s}});
        const Tensor r = Tensor::from_data({c.b}, {1});
        const Polytope P(A, r);
        mine.push_back(
            {c.unsafe ? Specification::unsafe_set(P) : Specification::safe_set(P), c.window});
        theirs.push_back({A, r, c.unsafe ? "unsafeSet" : "safeSet", c.window});
    }
    // the same input and specifications for both, the input box around u
    const std::optional<double> at = priv_confirmed(sys, x0, u, kHorizon, options, mine);
    const lean::NeurNetContrSys loop(fixture::plant(), aux_layers(), 1, kPeriod);
    const Tensor half = x0.full_like(x0.shape(), 0.125);
    const lean::ClosedLoopFalsification proof =
        loop.falsify(x0 - half, x0 + half, x0, u, kHorizon, options.plant, theirs, "singh",
                     std::make_pair(u - 0.001, u + 0.001));
    test::check(at.has_value() == proof.falsified, what + ": shown");
    if (at && proof.falsified) {
        // the oracle's exact sum of the steps, as a double
        const std::size_t cut = proof.time.find('/');
        const double t = std::stod(proof.time.substr(0, cut)) /
                         (cut == std::string::npos ? 1.0 : std::stod(proof.time.substr(cut + 1)));
        test::check(std::abs(t - *at) <= 1e-12, what + ": the time");
    }
    return at.has_value();
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("neurNetContrSys.falsifyReach", [&](oracle::Random &) {
        const Tensor x0({1.4, 2.3}), u({0.005});
        const NeurNetContrSys sys(fixture::plant(), fixture::network(), kPeriod);
        // the sets at the step ends, to place the half-planes at their boxes' ends
        const ReachSet<Zonotope> R =
            sys.reach(Zonotope(x0, Tensor::zeros({0, 2})), Zonotope(u, Tensor::zeros({0, 1})),
                      kHorizon, aux_options());
        // the ends of the boxes least (greatest) so far: there one ulp of b decides the step
        int shown = 0;
        // on lean the end itself and one ulp below it decide, elsewhere kBeside to either side
        const bool exact = oracle::pass() == "lean";
        const auto at_end = [exact](double end) { return exact ? end : end + kBeside; };
        const auto below = [exact](double end) {
            return exact ? std::nextafter(end, -1e30) : end - kBeside;
        };
        for (const int64_t d : {int64_t(0), int64_t(1)}) {
            for (const double s : {1.0, -1.0}) {
                double least = 1e30, greatest = -1e30;
                for (std::size_t k = 1; k < R.time_point.size(); ++k) {
                    const Interval I = R.time_point[k].interval();
                    const auto i = static_cast<std::size_t>(d);
                    const double lo = s > 0 ? I.inf().data()[i] : -I.sup().data()[i],
                                 hi = s > 0 ? I.sup().data()[i] : -I.inf().data()[i];
                    const std::string at = "step " + std::to_string(k) + ", x" + std::to_string(d) +
                                           (s > 0 ? "" : " negated");
                    // unsafe x <= b at the upper end, safe at the lower, and beside each
                    if (hi < least) {
                        least = hi;
                        shown +=
                            aux_compare(at + " unsafe", x0, u, {{d, s, at_end(hi), true}}) ? 1 : 0;
                        aux_compare(at + " unsafe, an ulp less", x0, u, {{d, s, below(hi), true}});
                    }
                    if (lo > greatest) {
                        greatest = lo;
                        aux_compare(at + " safe", x0, u, {{d, s, at_end(lo), false}});
                        aux_compare(at + " safe, an ulp less", x0, u, {{d, s, below(lo), false}});
                    }
                }
            }
        }

        // windows without tolerance: a step end, between two, before the first
        const std::vector<double> t = R.time;
        const std::vector<std::pair<double, double>> windows = {
            {t[4], t[4]},
            {std::nextafter(t[3], 1.0), std::nextafter(t[4], 0.0)},
            {std::nextafter(t[4], 1.0), std::nextafter(t[5], 0.0)},
            {0.0, 0.0}};
        for (const auto &[from, to] : windows) {
            aux_compare("window from " + std::to_string(from) + " to " + std::to_string(to), x0, u,
                        {{0, 1.0, -10.0, false, std::pair<double, double>{from, to}}});
        }
        test::check(shown > 0, "unsafe sets are shown");
        test::check(!aux_compare("never violated", x0, u, {{0, 1.0, 10.0, false}}),
                    "nothing shown where nothing is violated");
    });
    return test::finish("lean neurNetContrSys falsify");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
