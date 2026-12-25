// test_lean_nn_verify_memory - verify within a memory budget against CORALean
//
// NeuralNetwork::verify where a set, or crown-bab's root set, does not fit the budget and
// ConZonotopeBounding halves the error slots and then the input generators, bit for bit against
// neuralNetwork.verifyZonotack and verifyCrownBab at the numbers that the halving must reach. The
// oracle's crown-bab has a slot for every error of the root; so a root of fewer slots is compared
// on a network where no error meets another one before the output: there an error in the interval
// center gives the same bounds, exactly so for numbers of few digits. Also CROWN's second round of
// layer bounds for the products' planes, on a network without products, against the bounds at
// that round's number of steps.

// Authors:       Claude Opus 5.6
// Written:       25-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/neuralNetwork/verify_bounding

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "nn_verify_testing.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A budget that no set of a test reaches.
constexpr int64_t kAll = int64_t(1) << 30;

/// The numbers that a set of the network holds per factor: the input's, each layer's outputs and
/// the work of the largest map.
int64_t aux_elements(const NeuralNetwork &nn) {
    int64_t elements = nn.pairs().layers.front().inputs(), work = 0;
    for (const Layer &layer : nn.pairs().layers) {
        elements += layer.outputs();
        work = std::max(work, layer.work());
    }
    return elements + work;
}

/// The bytes of a set of q factors: 4 copies of 8 bytes per factor and element.
int64_t aux_set_bytes(int64_t q, int64_t elements) { return 8 * 4 * q * elements; }

/// Of a result's statistics the count of the name, 0 if it is not there.
double aux_stat(const NnVerifyResult &r, const std::string &name) {
    const auto at = r.stats.find(name);
    return at == r.stats.end() ? 0.0 : at->second;
}


// The sets of the batch ---------------------------------------------------------------------------

/// Sets of 4 generators and 2 times 12 error slots at a budget of fewer factors: the slots halved
/// (12, 6, 3, 1, 0), then the generators (4, 2, 1).
void aux_check_sets(oracle::Random &rnd) {
    const NeuralNetwork nn = aux_net(rnd, {4, 12, 12, 3}, 0.5);
    NnProperty p = aux_property(rnd, 4, 3, 1, 0.5, 1, 0.0);
    p.b = p.b.full_like(p.b.shape(), aux_least_row(rnd, nn, p) - 0.05);
    // the factors of the budget, and the slots per layer and generators that fit
    struct Budget {
        int64_t factors;
        double slots, gens;
    };
    const double every = NnVerifyOptions().num_init_gens;
    const std::vector<Budget> budgets{{27, 6, every}, {16, 6, every}, {15, 3, every}, {9, 1, every},
                                      {5, 0, every},  {3, 0, 2},      {1, 0, 1},      {0, 0, 1}};
    for (const Budget &budget : budgets) {
        NnVerifyOptions o = aux_options();
        o.input_split_heuristic = o.input_generator_heuristic = "zono-norm-gradient";
        o.approx_error_order = "length";
        o.max_verif_iter = 6;
        o.batch_memory_budget = kAll;
        NnVerifyOptions theirs = o;
        theirs.num_approx_err = budget.slots;
        theirs.num_init_gens = budget.gens;
        // a set's elements and the property's one row; at least a byte (0 is the default budget)
        o.memory_budget = std::max<int64_t>(1, aux_set_bytes(budget.factors, aux_elements(nn) + 1));
        aux_check_run("a set of " + std::to_string(budget.factors) + " factors", nn, p, o, &theirs);
    }
}


// The root of crown-bab ---------------------------------------------------------------------------

/// crown-bab in the oracle's scope, the batches of its search bounded by no budget.
NnVerifyOptions aux_crown_options() {
    NnVerifyOptions o = aux_options();
    o.bounding_method = "zonotope-alpha";
    o.backward_bound = true;
    o.refinement_method = "crown-bab";
    o.falsification_method = "center";
    o.relu_bab_crown_iterations = 3;
    o.crown_bab_steps = 5;
    o.crown_bab_root_steps = 10;
    o.crown_bab_batch = 4;
    o.crown_bab_witnesses = 2;
    o.crown_bab_memory_budget = o.relu_bab_frontier_bytes = kAll;
    o.input_split_heuristic = o.input_generator_heuristic = "zono-norm-gradient";
    return o;
}

/// A budget of one pass: the root's generators are halved until a pass fits, and its slots are
/// the crossing neurons at that number.
void aux_check_pass(oracle::Random &rnd) {
    std::map<std::string, int> seen;
    const NeuralNetwork nn = aux_net(rnd, {4, 6, 6, 3}, 0.8);
    NnProperty p = aux_property(rnd, 4, 3, 1, 0.5, 1, 0.0);
    p.b = p.b.full_like(p.b.shape(), aux_least_row(rnd, nn, p) - 0.2);
    for (const int64_t gens : {4, 2, 1}) {
        NnVerifyOptions o = aux_crown_options();
        o.num_init_gens = 1;
        o.relu_bab_init_gens = 4;
        o.relu_bab_memory_budget = kAll;
        NnVerifyOptions theirs = o;
        theirs.relu_bab_init_gens = double(gens);
        // a pass holds half a set
        o.batch_memory_budget = aux_set_bytes(gens, aux_elements(nn)) / 2;
        const std::string what = "a pass of " + std::to_string(gens) + " factors";
        const NnVerifyResult r = aux_check_crown_run(what, nn, p, o, seen, &theirs);
        test::check(aux_stat(r, "relu_bab_init_gens") == double(gens) &&
                        aux_stat(r, "fallback_root_budget") == 1,
                    what + ": the root's generators, less than asked for");
    }
}

/// A budget of the root's set, on a network whose errors do not meet before the output: two ReLU
/// layers of two neurons that cross on [-1, 1]^2, each with one input.
void aux_check_root() {
    const Tensor both({{1.0, 0.0}, {0.0, 0.5}});
    const NeuralNetwork nn(cora::nn::detail::Pairs{},
                           {{both, Tensor({0.0, 0.0})},
                            {Tensor({{1.0, 0.0}, {0.0, 1.0}}), Tensor({-0.25, -0.125})},
                            {Tensor({{1.0, 1.0}}), Tensor({0.0})}},
                           {Activation::relu, Activation::relu, Activation::identity});
    NnProperty p;
    p.lo = Tensor({{-1.0, -1.0}});
    p.hi = Tensor({{1.0, 1.0}});
    p.A = Tensor({1.0}).reshape({1, 1, 1});
    p.b = Tensor({{-0.01}});
    p.poly_case = {0};
    std::map<std::string, int> seen;
    // the factors of the budget; the slots of both layers and the generators that fit
    const std::vector<std::vector<int64_t>> budgets{{6, 4, 2}, {5, 2, 2}, {3, 0, 2}, {1, 0, 1}};
    for (const std::vector<int64_t> &budget : budgets) {
        NnVerifyOptions o = aux_crown_options();
        o.relu_bab_crown_rounds = 0;
        o.num_init_gens = 1;
        o.relu_bab_init_gens = 2;
        o.batch_memory_budget = kAll;
        NnVerifyOptions theirs = o;
        theirs.relu_bab_init_gens = double(budget[2]);
        o.relu_bab_memory_budget = aux_set_bytes(budget[0], aux_elements(nn));
        const std::string what = "a root of " + std::to_string(budget[0]) + " factors";
        const NnVerifyResult r = aux_check_crown_run(what, nn, p, o, seen, &theirs);
        test::check(aux_stat(r, "relu_bab_slots") == double(budget[1]) &&
                        aux_stat(r, "relu_bab_init_gens") == double(budget[2]) &&
                        aux_stat(r, "fallback_root_budget") == (budget[0] < 6 ? 1.0 : 0.0),
                    what + ": the root's slots and generators");
    }
}


// The second round of CROWN's bounds --------------------------------------------------------------

/// The layers' bounds of the round for the products' planes, at its own number of steps; a share
/// of 0 leaves the first round's.
void aux_check_planes(oracle::Random &rnd) {
    std::map<std::string, int> seen;
    const NeuralNetwork nn = aux_net(rnd, {3, 5, 5, 3}, 0.8);
    NnProperty p = aux_property(rnd, 3, 3, 1, 0.5, 1, 0.0);
    p.b = p.b.full_like(p.b.shape(), aux_least_row(rnd, nn, p) - 0.2);
    for (const double share : {0.0, 1.0}) {
        NnVerifyOptions o = aux_crown_options();
        o.crown_product_steps = 1;
        o.crown_product_max_share = share;
        o.relu_bab_crown_iterations = 1;
        o.crown_product_iterations = 4;
        NnVerifyOptions theirs = o;
        theirs.relu_bab_crown_iterations = share > 0 ? 4 : 1;
        const std::string what = share > 0 ? "the planes' round" : "no time for the planes";
        const NnVerifyResult r = aux_check_crown_run(what, nn, p, o, seen, &theirs);
        test::check(aux_stat(r, "crown_product_planes") == share, what + ": in the statistics");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("neuralNetwork.verifyZonotack", [&](oracle::Random &rnd) {
        if (oracle::pass() == "lean") {
            aux_check_sets(rnd);
        }
    });
    oracle::run("neuralNetwork.verifyCrownBab", [&](oracle::Random &rnd) {
        if (oracle::pass() == "lean") {
            aux_check_pass(rnd);
            aux_check_root();
            aux_check_planes(rnd);
        }
    });
    return test::finish("verify within a memory budget against the oracle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
