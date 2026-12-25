// test_lean_nn_deadlines - the deadlines of verify and of its bounds at every read of the clock
//
// Under a clock that moves one second per read (step_clock.h), on lean. The ascent of CROWN's
// slopes on a chain of ReLUs with its own deadline or the net's at every read, bit for bit against
// CORALean: the best bound after the steps that ended, and none where the net's deadline comes in
// the first pass. NeuralNetwork::verify by every search with the timeout at every read: the verdict
// is the oracle's or "unknown". The clock reaches a deadline d at the read d; the same run with the
// deadline d - 1/2, which no read shows, has the same result after the same number of reads (these
// checks have no oracle number).

// Authors:       Claude Opus 5.6
// Written:       25-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/neuralNetwork/slope_steps
// ORACLE: coracpp/neuralNetwork/crown_bab
// ORACLE: coracpp/neuralNetwork/verify_loop

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/json.h"
#include "cora/global/oracle/neural_network.h"
#include "cora/global/oracle/request.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/verify.h"
#include "nn/neural_network/private/priv_zono_batch.h"
#include "nn_verify_testing.h"
#include "oracle_testing.h"
#include "step_clock.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <string>
#include <vector>

#if defined(__linux__)

using namespace cora;
using namespace cora::nn;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kStep = 0.25; ///< Adam's step


// The ascent of CROWN's slopes --------------------------------------------------------------------

/// The oracle's best bounds (R) of the rows after 0, 1, ..., `steps` steps on the slopes, over the
/// interval of radius r around x and at the bounds of the record.
std::vector<Tensor> aux_ascents(const NeuralNetwork &nn, const ZonoPropagation &out,
                                const Tensor &x, const Tensor &r, const Tensor &rows,
                                int64_t steps) {
    const auto wire = [](const Tensor &t) { return lean::Tensor(t).to_json(); };
    // the layers, a ReLU with the bounds of its input
    Json layers = Json::array();
    std::size_t next = 0;
    for (std::size_t k = 0; k < nn.pairs().layers.size(); ++k) {
        const Layer &layer = nn.pairs().layers[k];
        layers.push(Json::object()
                        .set("kind", "linear")
                        .set("W", wire(layer.W))
                        .set("b", wire(layer.b.expand_dims(-1))));
        if (nn.pairs().activations[k] == Activation::relu) {
            const ZonoLayerRecord &rec = out.layers[next++];
            layers.push(Json::object()
                            .set("kind", "relu")
                            .set("l", wire(rec.l.matrix_transpose()))
                            .set("u", wire(rec.u.matrix_transpose())));
        }
    }
    // the powers of Adam's constants from the first on
    std::vector<double> p1, p2;
    for (int64_t t = 1; t <= steps; ++t) {
        p1.push_back(std::pow(0.9, double(t)));
        p2.push_back(std::pow(0.999, double(t)));
    }
    const std::string dtype = lean::Tensor(x).dtype();
    const std::vector<lean::Operand> start{{"layers", lean::Wire(layers, dtype)},
                                           {"x", lean::Tensor(x.matrix_transpose())},
                                           {"r", lean::Tensor(r.matrix_transpose())},
                                           {"C", lean::Tensor(rows)}};
    std::vector<lean::Operand> args = start;
    args.insert(args.end(), {{"steps", steps},
                             {"step", kStep},
                             {"beta1_pow", lean::Tensor(Tensor::from_data(p1, {steps, 1}))},
                             {"beta2_pow", lean::Tensor(Tensor::from_data(p2, {steps, 1}))},
                             {"adam_floor", numerics::kAdamEpsilon}});
    std::vector<Tensor> best{lean::ask("neuralNetwork.backwardBound", start)
                                 .get<lean::Tensor>("lower")
                                 .gather()
                                 .squeeze(-1)};
    const std::vector<Json> theirs =
        lean::ask("neuralNetwork.backwardBound", args).get<Json>("steps").items;
    // a row's bound after each step, and the best so far
    for (int64_t t = 0; t < steps; ++t) {
        std::vector<double> at;
        for (const Json &row : theirs) {
            at.push_back(lean::Reply(dtype, row.items[std::size_t(t)]).get<double>("lower"));
        }
        best.push_back(best.back().maximum(Tensor::from_data(at, {int64_t(at.size())})));
    }
    return best;
}

/// The end of an ascent: the number of steps whose best bound the oracle has, -1 for a refusal and
/// -2 for another bound; the reads of the clock.
struct End {
    int64_t steps = 0, reads = 0;
    bool operator==(const End &o) const { return steps == o.steps && reads == o.reads; }
};

/// The ascent of three steps with either deadline at every read of the clock.
void aux_check_ascent(oracle::Random &rnd) {
    constexpr int64_t kSteps = 3;
    const NeuralNetwork nn = aux_net(rnd, {3, 5, 5, 3}, 0.8);
    const Tensor x = rnd.matrix(1, 3) * 0.5, r = rnd.matrix(1, 3).abs() * 0.8 + 0.1;
    const Tensor rows = rnd.matrix(3, 3);
    ZonoNet net(nn, kInf, 1, "singh", "length");
    const ZonoInput in = net.input_zonotope(x, r);
    const ZonoPropagation out = net.forward(in.c, in.dr, in.G, Tensor(), nullptr, true);
    const std::vector<Tensor> best = aux_ascents(nn, out, x, r, rows, kSteps);
    test::check(best[0].data() != best[1].data() && best[1].data() != best[2].data(),
                "each step moves the bound");
    const auto ascent = [&](int64_t steps, double net_deadline, double deadline) {
        End end;
        net.deadline = net_deadline;
        const test::StepClock clock;
        try {
            const Tensor bound =
                priv_backward_alpha(out, net, Tensor(), x, r, rows, steps, kStep, deadline);
            const auto at = std::find_if(best.begin(), best.end(), [&](const Tensor &t) {
                return (t + 0.0).data() == (bound.squeeze(0) + 0.0).data();
            });
            end.steps = at == best.end() ? -2 : at - best.begin();
        } catch (const Error &error) {
            end.steps = is_deadline(error) ? -1 : -2;
        }
        end.reads = clock.reads();
        return end;
    };
    for (int64_t steps = 0; steps <= kSteps; ++steps) {
        const std::string what = "the ascent of " + std::to_string(steps) + " steps";
        const End whole = ascent(steps, kInf, kInf);
        test::check(whole.steps == steps, what + ": the oracle's best bound");
        // a pass reads the clock at each of its three layers
        int64_t last = -1;
        for (int64_t d = 1; d <= whole.reads + 1; ++d) {
            const std::string at = what + ", deadline " + std::to_string(d);
            const End own = ascent(steps, kInf, double(d)), its = ascent(steps, double(d), kInf);
            test::check(own.steps >= 0, at + ": the first pass has a bound");
            test::check(its.steps == (d <= 3 ? -1 : own.steps),
                        at + " of the net: none before the first pass ends, then the same bound");
            test::check(own.steps >= last, at + ": the bound of no fewer steps than before");
            last = own.steps;
            // four reads for the first pass, and no work after the read that shows the deadline
            const int64_t stop = std::min(whole.reads, d <= 3 ? 4 : d);
            test::check(own.reads == stop && its.reads == std::min(whole.reads, d),
                        at + ": the read that shows it is the last");
            test::check(own == ascent(steps, kInf, double(d) - 0.5) &&
                            its == ascent(steps, double(d) - 0.5, kInf),
                        at + ": the same end as at a deadline just before the read");
        }
        test::check(last == steps, what + ": all steps within a late deadline");
    }
}


// The runs of verify ------------------------------------------------------------------------------

/// The statistics that hold no time.
std::map<std::string, double> aux_counts(const NnVerifyResult &r) {
    std::map<std::string, double> out;
    for (const auto &[name, value] : r.stats) {
        if (name.find("seconds") == std::string::npos) {
            out[name] = value;
        }
    }
    return out;
}

/// verify with the timeout at every read of the clock up to the last of the whole run, against the
/// same run half a second earlier, and against the verdict of the oracle.
void aux_check_timeouts(const std::string &what, const NeuralNetwork &nn, const NnProperty &p,
                        const NnVerifyOptions &o, const std::string &oracle) {
    // the whole run: its verdict and its reads of the clock
    const auto run = [&](double timeout, int64_t &reads) {
        const test::StepClock clock;
        NnVerifyResult r = nn.verify(p, timeout, o);
        reads = clock.reads();
        return r;
    };
    int64_t reads = 0;
    const std::string status = run(5000, reads).status;
    test::check(status == oracle, what + ": the verdict " + status + " is the oracle's " + oracle);
    test::check(reads < 2000, what + ": the search ends long before the deadline");
    int open = 0;
    for (int64_t d = 1; d <= std::min<int64_t>(reads, 2000); ++d) {
        int64_t at_read = 0, before = 0;
        const NnVerifyResult r = run(double(d), at_read), s = run(double(d) - 0.5, before);
        const std::string at = what + ", timeout " + std::to_string(d);
        test::check(r.status == s.status && aux_counts(r) == aux_counts(s),
                    at + ": the result of a timeout just before the read");
        test::check(at_read == before, at + ": " + std::to_string(at_read) + " reads, " +
                                           std::to_string(before) + " at one just before the read");
        test::check(r.status == oracle || r.status == "unknown",
                    at + ": the verdict is the oracle's or open");
        open += r.status == "unknown" ? 1 : 0;
    }
    test::check(open > 0, what + ": a timeout that leaves the verdict open");
}

/// A small network whose property holds, by every search; few steps, so that a run reads the clock
/// a few hundred times.
void aux_check_searches(oracle::Random &rnd) {
    const NeuralNetwork nn = aux_net(rnd, {2, 4, 4, 3}, 0.8);
    NnProperty p = aux_property(rnd, 2, 3, 1, 0.5, 1, 0.0);
    p.b = p.b.full_like(p.b.shape(), aux_least_row(rnd, nn, p) - 0.05);
    NnVerifyOptions o = aux_options();
    o.bounding_method = "zonotope-alpha";
    o.falsification_method = "center";
    o.relu_bab_crown_iterations = 2;
    o.crown_bab_steps = 2;
    o.crown_bab_root_steps = 3;
    // crown-bab, its affine forms first, half the time each
    o.refinement_method = "crown-bab";
    const std::string crown = lean::verify_crown_bab(nn, p, o, nullptr, 1 << 30).status;
    test::check(crown == "unsat", "the property holds");
    aux_check_timeouts("crown-bab", nn, p, o, crown);
    o.affine_bab = true;
    o.affine_bab_steps = 2;
    o.affine_bab_polyak = 2;
    aux_check_timeouts("affine-bab", nn, p, o, crown);
    // relu-bab with steps on the root's slopes
    o.affine_bab = false;
    o.refinement_method = "relu-bab";
    o.relu_bab_alpha_iterations = 2;
    aux_check_timeouts("relu-bab", nn, p, o, crown);
    // the splits of the input, with either ascent of the slopes and CROWN's bounds in the check
    o = aux_options();
    o.falsification_method = "center";
    o.max_verif_iter = 100;
    o.bounding_method = "zonotope-alpha";
    o.alpha_iterations = 3;
    for (const std::string method : {"zonotope", "crown"}) {
        o.alpha_method = method;
        o.backward_bound = method == "crown";
        o.check_crown_rounds = method == "crown" ? 1 : 0;
        o.check_crown_iterations = 1;
        aux_check_timeouts("zonotack, " + method, nn, p, o, "unsat");
    }
    o.refinement_method = "naive";
    aux_check_timeouts("naive", nn, p, o, "unsat");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    // the clock has to reach the library too, a shared one through the program's symbol
    {
        const test::StepClock clock;
        const double first = now_seconds(), second = now_seconds();
        test::check(first == 1 && second == 2 && clock.reads() == 2,
                    "the library reads the clock of the test");
    }
    oracle::run("neuralNetwork.backwardBound", [&](oracle::Random &rnd) {
        if (oracle::pass() == "lean") {
            aux_check_ascent(rnd);
        }
    });
    oracle::run("neuralNetwork.verifyCrownBab", [&](oracle::Random &rnd) {
        if (oracle::pass() == "lean") {
            aux_check_searches(rnd);
        }
    });
    return test::finish("the deadlines at every read of the clock");
}

#else

#include <iostream>

int main() {
    std::cerr << "skipped: the clock of the C library is replaced on Linux only\n";
    return 0;
}

#endif

// ---------------------------------------  END OF CODE  ---------------------------------------- //
