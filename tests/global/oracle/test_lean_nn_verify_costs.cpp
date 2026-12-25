// test_lean_nn_verify_costs - verify computes nothing that no later step reads: time and memory
//
// What a batch computes without a reader shows in no bound, but it can turn a verdict into
// "unknown" just before the deadline or where the memory ends. The verdicts are the oracle's
// (neuralNetwork.verifyZonotack), at a deadline just behind the last read of a clock that moves one
// second per read (step_clock.h), taken from a run without a sensitivity. In memory (held_memory.h)
// the check of the first batch holds less than a recorded propagation. Linux alone.

// Authors:       Claude Opus 5.6
// Written:       25-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/neuralNetwork/verify_loop

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "testing.h"

#include <cstdio>

#if defined(__linux__)

#include "cora/global/oracle/neural_network.h"
#include "held_memory.h"
#include "nn/neural_network/private/priv_zono_batch.h"
#include "nn_verify_testing.h"
#include "oracle_testing.h"
#include "step_clock.h"

#include <cstdint>
#include <limits>
#include <string>
#include <utility>

using namespace cora;
using namespace cora::nn;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The sensitivity orders the errors of a layer with some slots alone: with none or one for every
/// error the order "sensitivity*length" costs no time. A run whose deadline falls just behind the
/// last read of the clock (step_clock.h) at the order "length" keeps the oracle's verdict.
void aux_check_unread_sensitivity(const NeuralNetwork &nn, const NnProperty &p) {
    for (const double slots : {0.0, std::numeric_limits<double>::infinity()}) {
        const std::string what = "sensitivity, " + std::to_string(slots) + " slots";
        NnVerifyOptions o = aux_options();
        o.num_approx_err = slots;
        o.max_verif_iter = 200;
        // the reads of the run that never needs the sensitivity
        o.approx_error_order = "length";
        const auto run = [&](double timeout) {
            const test::StepClock clock;
            const std::string verdict = nn.verify(p, timeout, o).status;
            return std::pair(verdict, clock.reads());
        };
        const int64_t reads = run(1e6).second;
        // the first read is 1, so this deadline is half a second behind the last one
        o.approx_error_order = "sensitivity*length";
        const auto [verdict, mine] = run(double(reads) - 0.5);
        const std::string theirs = lean::verify_zonotack(nn, p, o, nullptr).status;
        test::check(theirs == "unsat", what + ": the oracle's proof");
        test::check(verdict == theirs, what + ": the verdict " + verdict + " in time");
        test::check(mine == reads,
                    what + ": " + std::to_string(mine) + " reads, not " + std::to_string(reads));
    }
}

/// The first batch of a run without a bound that reads the layers keeps none of them: the proof of
/// four intervals at once holds less than half of what their recorded propagation alone does.
void aux_check_records(oracle::Random &rnd) {
    const NeuralNetwork nn = aux_net(rnd, {3, 12, 12, 12, 12, 12, 12, 12, 12, 3}, 0.4);
    NnProperty p = aux_property(rnd, 3, 3, 4, 0.1, 1, 0.0);
    const NnVerifyOptions o = aux_options();
    const ZonoNet net(nn, o.num_init_gens, o.num_approx_err, o.poly_method, o.approx_error_order);
    const ZonoInput in = net.input_zonotope((p.lo + p.hi) * 0.5, (p.hi - p.lo) * 0.5);
    // an offset that the first check proves
    p.b = p.b.full_like(p.b.shape(), -1e3);
    std::string verdict;
    const int64_t recorded =
        test::peak_bytes([&] { net.forward(in.c, in.dr, in.G, Tensor(), nullptr, true); });
    const int64_t mine = test::peak_bytes([&] { verdict = nn.verify(p, 1e6, o).status; });
    test::check(o.check_crown_rounds == 0 && !o.backward_bound, "records: the default check");
    test::check(lean::verify_zonotack(nn, p, o, nullptr).status == "unsat" && verdict == "unsat",
                "records: the oracle's proof");
    test::check(2 * mine < recorded, "records: " + std::to_string(mine) + " bytes held, a record " +
                                         std::to_string(recorded));
}

} // namespace

#endif


// ===========================================  MAIN  =========================================== //

int main() {
#if defined(__linux__)
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("neuralNetwork.verifyZonotack", [&](oracle::Random &rnd) {
        if (oracle::pass() != "lean") {
            return;
        }
        const NeuralNetwork nn = aux_net(rnd, {2, 8, 8, 3}, 0.6);
        NnProperty p = aux_property(rnd, 2, 3, 1, 0.25, 1, 0.0);
        p.b = p.b.full_like(p.b.shape(), aux_least_row(rnd, nn, p) - 0.3);
        test::run_case("the unread sensitivity", [&] { aux_check_unread_sensitivity(nn, p); });
        test::run_case("no records", [&] { aux_check_records(rnd); });
    });
#else
    printf("skipped outside Linux: the unread sensitivity, no records\n");
#endif
    return test::finish("what verify computes without a reader");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
