// test_lean_nn_sensitivities - the sensitivities that order verify's splits, against CORALean
//
// Bit for bit on lean: ZonoNet::sensitivity at points of ReLU chains against
// neuralNetwork.sensitivity with a floor: the Jacobian, the largest |S| per input, and the sums and
// the largest of |S| per activation layer. The Jacobian has a theorem; the other numbers only order
// the splits and have none, so this test certifies no row.

// Authors:       Claude Opus 5.6
// Written:       25-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/neuralNetwork/zonotope_gradients

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/request.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/neural_network.h"
#include "nn/neural_network/private/priv_zono_batch.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A tensor (1, n) or (1, m, n), its numbers those of both ends of the oracle's interval.
void aux_check(const std::string &what, const Tensor &mine, const std::string &dtype,
               const Json &interval) {
    const lean::Reply reply(dtype, Json::object().set("I", interval));
    const auto [lo, hi] = reply.get<lean::Interval>("I").gather();
    oracle::check(what + " inf", mine.squeeze(0) + 0.0, lo + 0.0);
    oracle::check(what + " sup", mine.squeeze(0) + 0.0, hi + 0.0);
}

/// The sensitivities of a random chain of the sizes (in, then each layer's outputs) at a point.
void aux_check_chain(oracle::Random &rnd, const std::vector<int64_t> &sizes,
                     const std::vector<Activation> &act) {
    // 1. the network, and its layers for the oracle
    std::vector<Layer> layers;
    Json wire = Json::array();
    std::string what = "chain", dtype;
    for (std::size_t k = 0; k < act.size(); ++k) {
        const Tensor W = rnd.matrix(sizes[k + 1], sizes[k]), b = rnd.point(sizes[k + 1]);
        layers.push_back({W, b});
        const bool relu = act[k] == Activation::relu;
        dtype = lean::Tensor(W).dtype();
        wire.push(Json::object()
                      .set("W", lean::Tensor(W).to_json())
                      .set("b", lean::Tensor(b.expand_dims(-1)).to_json())
                      .set("activation", relu ? "relu" : "identity"));
        what += relu ? " relu" : " id";
    }

    // 2. both at the point
    const NeuralNetwork nn(cora::nn::detail::Pairs{}, layers, act);
    const double inf = std::numeric_limits<double>::infinity();
    const Tensor x = rnd.point(sizes[0]);
    const ZonoSensitivity mine =
        ZonoNet(nn, inf, inf, "singh", "length").sensitivity(x.expand_dims(0));
    const lean::Reply theirs =
        lean::ask("neuralNetwork.sensitivity", {{"layers", lean::Wire(wire, dtype)},
                                                {"x", lean::Tensor(x.expand_dims(-1))},
                                                {"floor", numerics::kSensitivityFloor}});

    // 3. the Jacobian, the inputs' numbers and those of the ReLU layers (the oracle's lists)
    aux_check(what + ": Jacobian", mine.jacobian, dtype, theirs.get<Json>("J"));
    aux_check(what + ": input", mine.input, dtype, theirs.get<Json>("input"));
    const Json sums = theirs.get<Json>("layer_sum"), largest = theirs.get<Json>("layer_max");
    std::size_t at = 0;
    for (std::size_t k = 0; k < act.size(); ++k) {
        if (act[k] == Activation::relu && at < sums.items.size()) {
            const std::string layer = what + ": layer " + std::to_string(k);
            aux_check(layer + " sum", mine.layer_sum[k], dtype, sums.items[at]);
            aux_check(layer + " largest", mine.layer_max[k], dtype, largest.items.at(at));
            ++at;
        }
    }
    test::check(at > 0 && at == sums.items.size(), what + ": every ReLU layer of the oracle");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("neuralNetwork.sensitivity", [&](oracle::Random &rnd) {
        const Activation id = Activation::identity, relu = Activation::relu;
        if (oracle::pass() == "lean") {
            aux_check_chain(rnd, {3, 2}, {relu});
            aux_check_chain(rnd, {4, 5, 2}, {relu, id});
            aux_check_chain(rnd, {3, 4, 3}, {id, relu});
            aux_check_chain(rnd, {2, 3, 2, 2}, {relu, relu, id});
        }
    });
    return test::finish("verify's sensitivities against the oracle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
