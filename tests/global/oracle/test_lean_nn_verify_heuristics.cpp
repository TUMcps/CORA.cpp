// test_lean_nn_verify_heuristics - verify's split heuristics against CORALean
//
// The ten heuristics of priv_compute_heuristic on random bounds against the oracle's
// neuralNetwork.verifyHeuristic: the same candidates and their scores bit for bit. The heuristics
// only choose what verify splits: CORALean's theorems of verify hold for any choice.

// Authors:       Claude Opus 5.5, Claude Sonnet 5.6
// Written:       22-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/neuralNetwork/verify_split_heuristics

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/oracle/neural_network.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/verify.h"
#include "nn/neural_network/private/priv_verify.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A value of CORA.cpp as the oracle prints it: a zero as +0.
Tensor aux_plain(const Tensor &t) { return t + 0.0; }

/// Every heuristic on one row of bounds against the oracle's scores: the candidates and their
/// scores bit for bit.
void aux_check_heuristics(oracle::Random &rnd) {
    const int64_t n = 7;
    std::vector<double> l, u;
    for (int64_t i = 0; i < n; ++i) {
        l.push_back(rnd.uniform(-1.0, 0.6));
        u.push_back(l.back() + rnd.uniform(0.1, 1.5));
    }
    // the errors and sensitivities nonnegative, the gradients of either sign
    const Tensor like = rnd.point(n);
    HeuristicInputs in{Tensor::like(like, l, {1, n}), Tensor::like(like, u, {1, n}),
                       rnd.point(n).abs().reshape({1, n}), rnd.point(n).abs().reshape({1, n}),
                       rnd.point(n).reshape({1, n})};
    for (const std::string &name : heuristic_names()) {
        for (const bool only : {false, true}) {
            const std::vector<int64_t> splits{-12, 14};
            const Tensor mine = priv_compute_heuristic(
                name, in, Tensor::like(like, {-12.0, 14.0}, {1, 2}), 10, only);
            const HeuristicInputs row{in.l.reshape({n}), in.u.reshape({n}), in.er.reshape({n}),
                                      in.sens.reshape({n}), in.grad.reshape({n})};
            const auto [score, candidate] = lean::verify_heuristic(name, row, splits, 10, only);
            // the same candidates, their scores bit for bit
            const std::vector<double> v = mine.data();
            for (int64_t i = 0; i < n; ++i) {
                const std::string at =
                    name + (only ? " unstable" : "") + " neuron " + std::to_string(i);
                test::check(std::isfinite(v[std::size_t(i)]) == candidate[std::size_t(i)],
                            at + ": a candidate as in the oracle");
                if (candidate[std::size_t(i)]) {
                    oracle::check(at, aux_plain(mine.slice(1, i, i + 1).reshape({1})),
                                  score.slice(0, i, i + 1));
                }
            }
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    // CORA's heuristics by name
    oracle::run("neuralNetwork.verifyHeuristic", [&](oracle::Random &rnd) {
        if (oracle::pass() == "lean") {
            aux_check_heuristics(rnd);
        }
    });
    return test::finish("verify's split heuristics against the oracle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
