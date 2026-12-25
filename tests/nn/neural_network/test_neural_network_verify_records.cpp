// test_neural_network_verify_records - the tests' records do not change a run of verify
//
// Property: a run of NeuralNetwork::verify with every record of the tests set (priv_verify_trace)
// gives the bits of the run without them: the verdict, the counterexample and its output, and the
// statistics that are no times, for zonotack with steps on either slopes and neuron splits,
// crown-bab with affine-bab (in float64 and with its steps in float32), and relu-bab, whose dual
// bound returns its multipliers for the record only.
//
// On the backend torch, in builds that have it. On eigen the order of a vectorised sum depends on
// the alignment of its memory, so the same sum of the same numbers rounds differently from call to
// call: two runs without any record already differ, and there is nothing to compare.

// Authors:       Claude Opus 5.6
// Written:       24-December-2026
// Last update:   ---
// Reviewed:      ---

// PROPERTY: coracpp/neuralNetwork/crown_bab
// PROPERTY: coracpp/neuralNetwork/verify_relu_bab
// PROPERTY: coracpp/neuralNetwork/verify_loop

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/nn_results.h"
#include "cora/nn/neural_network/options/nn_verify_options.h"
#include "cora/nn/neural_network/verify.h"
#include "nn/neural_network/private/priv_verify.h"
#include "testing.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::nn;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A random ReLU network 3 - 8 - 8 - 2.
NeuralNetwork aux_net(Rng &rng) {
    const std::vector<int64_t> sizes{3, 8, 8, 2};
    std::vector<Layer> layers;
    std::vector<Activation> acts;
    for (std::size_t k = 0; k + 1 < sizes.size(); ++k) {
        std::vector<double> W(static_cast<std::size_t>(sizes[k + 1] * sizes[k]));
        std::vector<double> b(static_cast<std::size_t>(sizes[k + 1]));
        rng.normal(W.data(), W.size(), 1.0 / std::sqrt(double(sizes[k])));
        rng.normal(b.data(), b.size(), 0.3);
        layers.push_back(
            {Tensor::from_data(W, {sizes[k + 1], sizes[k]}), Tensor::from_data(b, {sizes[k + 1]})});
        acts.push_back(k + 2 < sizes.size() ? Activation::relu : Activation::identity);
    }
    return {cora::nn::detail::Pairs{}, layers, acts};
}

/// The box [-1, 1]^3 with the unsafe sets y_1 <= t and y_1 <= t - 0.01, y_1 by random points.
NnProperty aux_property(Rng &rng, const NeuralNetwork &net, double share) {
    constexpr int64_t kSamples = 2000;
    std::vector<double> u(std::size_t(kSamples) * 3);
    rng.uniform(u.data(), u.size(), -1.0, 1.0);
    const Tensor y = net.evaluate(Tensor::from_data(u, {kSamples, 3})).slice(1, 0, 1);
    const double lo = y.min().item(), t = lo + share * (y.max().item() - lo);
    NnProperty p;
    p.lo = Tensor::from_data({-1.0, -1.0, -1.0}, {1, 3});
    p.hi = Tensor::from_data({1.0, 1.0, 1.0}, {1, 3});
    p.poly_case = {0, 0};
    p.A = Tensor::from_data({1.0, 0.0, 1.0, 0.0}, {2, 1, 2});
    p.b = Tensor::from_data({t, t - 0.01}, {2, 1});
    return p;
}

/// A setting, and the statistic that shows that its search ran with something to record.
struct Setting {
    std::string name, ran;
    NnVerifyOptions options;
};

std::vector<Setting> aux_settings() {
    NnVerifyOptions base = vnncomp_options("property");
    base.falsification_order = "bound-first";
    base.falsification_method = "center";
    base.max_verif_iter = 6;
    std::vector<Setting> all;
    // the latent-space bounding with a neuron split and steps on either slopes
    for (const std::string slopes : {"crown", "zonotope"}) {
        NnVerifyOptions o = base;
        o.alpha_method = slopes;
        o.num_neuron_splits = 1;
        all.push_back({"zonotack, slopes " + slopes, "alpha_sets", o});
    }
    // crown-bab and affine-bab, their steps in float64 and in float32
    for (const bool search : {false, true}) {
        NnVerifyOptions o = base;
        o.refinement_method = "crown-bab";
        o.crown_bab_search = o.affine_bab_search = search;
        const std::string at = search ? " in float32" : "";
        all.push_back({"crown-bab" + at, "crown_bab_nodes", o});
        o.affine_bab = true;
        all.push_back({"affine-bab" + at, "affine_bab_nodes", o});
    }
    // relu-bab
    base.refinement_method = "relu-bab";
    all.push_back({"relu-bab", "relu_bab_nodes", base});
    return all;
}

/// Whether two numbers have the same bits.
bool aux_same(double a, double b) {
    return std::bit_cast<uint64_t>(a) == std::bit_cast<uint64_t>(b);
}
bool aux_same(const std::vector<double> &a, const std::vector<double> &b) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end(),
                      [](double x, double y) { return aux_same(x, y); });
}

/// The statistics without the times.
std::map<std::string, double> aux_numbers(const NnVerifyResult &r) {
    std::map<std::string, double> kept;
    for (const auto &[key, value] : r.stats) {
        if (key.find("seconds") == std::string::npos) {
            kept[key] = value;
        }
    }
    return kept;
}

/// The runs of one setting and property without and with the records; returns whether the search
/// recorded something.
bool aux_compare(const NeuralNetwork &net, const NnProperty &p, const Setting &s,
                 const std::string &what) {
    // 1. the run without a record
    const NnVerifyResult plain = net.verify(p, 1e6, s.options);
    // 2. the run with all of them
    ZonotackTrace zonotack;
    std::vector<NnVerifyGuide> guides;
    std::vector<NnReluBabGuide> relu_guides;
    std::vector<NnLayerBounds> layers;
    priv_trace_zonotack(&zonotack);
    priv_trace_guides(&guides);
    priv_trace_relu_guides(&relu_guides);
    priv_trace_layer_bounds(&layers);
    const NnVerifyResult recorded = net.verify(p, 1e6, s.options);
    priv_trace_zonotack(nullptr);
    priv_trace_guides(nullptr);
    priv_trace_relu_guides(nullptr);
    priv_trace_layer_bounds(nullptr);
    // 3. the same bits
    check(plain.status == recorded.status, what + ": the verdict " + plain.status);
    check(aux_same(plain.x, recorded.x), what + ": the counterexample");
    check(aux_same(plain.y, recorded.y), what + ": its output");
    const std::map<std::string, double> a = aux_numbers(plain), b = aux_numbers(recorded);
    check(a.size() == b.size(), what + ": the statistics");
    for (const auto &[key, value] : a) {
        const auto it = b.find(key);
        check(it != b.end() && aux_same(value, it->second), what + ": the statistic " + key);
    }
    // 4. the search ran, and the records are not empty
    const auto ran = plain.stats.find(s.ran);
    return ran != plain.stats.end() && ran->second > 0 &&
           (!zonotack.x.empty() || !guides.empty() || !relu_guides.empty());
}

/// Every setting on properties that hold by some margin, that hold narrowly, and that are violated.
void records_change_nothing() {
    Rng rng(4);
    std::map<std::string, int> ran;
    for (int draw = 0; draw < 3; ++draw) {
        const NeuralNetwork net = aux_net(rng);
        for (const double share : {-0.3, -0.03, 0.02}) {
            const NnProperty p = aux_property(rng, net, share);
            for (const Setting &s : aux_settings()) {
                const std::string what =
                    s.name + ", net " + std::to_string(draw) + ", share " + std::to_string(share);
                ran[s.name] += aux_compare(net, p, s, what) ? 1 : 0;
            }
        }
    }
    for (const Setting &s : aux_settings()) {
        check(ran[s.name] > 0, s.name + ": a search with something to record");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        if (b == "torch") {
            records_change_nothing();
        }
    });
    return test::finish("the records of verify");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
