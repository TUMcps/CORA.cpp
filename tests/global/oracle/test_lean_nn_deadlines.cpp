// test_lean_nn_deadlines - the deadlines of verify and of its bounds at every read of the clock
//
// Under a clock that moves one second per read (step_clock.h), on lean. The ascent of CROWN's
// slopes on a chain of ReLUs with its own deadline or the net's at every read, bit for bit against
// the oracle: the best bound after the steps that ended, and none where the net's deadline comes in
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
    // the steps on the slopes are the oracle's own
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
    // an ascent under both deadlines, and how it ended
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
        // a pass reads the clock at each of its three layers, a step once more and at each layer
        test::check(whole.reads == 7 * steps + 3, what + ": no work after the last bound");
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

/// crown-bab in the oracle's scope with one step a node.
NnVerifyOptions aux_crown_options() {
    NnVerifyOptions o = aux_options();
    o.bounding_method = "zonotope-alpha";
    o.refinement_method = "crown-bab";
    o.falsification_method = "center";
    o.crown_bab_steps = o.crown_bab_root_steps = 1;
    return o;
}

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
    // the timeout at each of these reads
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

/// crown-bab's search of one polytope, called by itself: past its own deadline it is open, though
/// the property holds; the list of its slopes, and the corners it asks the network about.
void aux_check_one_polytope(oracle::Random &rnd) {
    const NeuralNetwork nn = aux_net(rnd, {2, 4, 3}, 0.8);
    const Tensor x = rnd.matrix(1, 2) * 0.5, r = x.full_like({1, 2}, 0.5), row({{1, 0, 0}});
    ZonoNet net(nn, kInf, kInf, "singh", "length");
    const ZonoInput in = net.input_zonotope(x, r);
    const ZonoPropagation out = net.forward(in.c, in.dr, in.G, Tensor(), nullptr, true);
    ZonoBounds bounds;
    bounds.l = {out.layers[0].l, Tensor()};
    bounds.u = {out.layers[0].u, Tensor()};
    // the row's bound over the whole box, and an offset that only the splits can prove
    CrownBabOptions o;
    o.root_steps = 0;
    std::map<std::string, double> stats;
    const Tensor root =
        priv_crown_bab_roots(out, net, bounds, x, r, row, x.zeros_like({1}), o, stats);
    const auto search = [&](double own, double its) {
        o.deadline = own;
        net.deadline = its;
        return priv_crown_bab(
            out, net, bounds, x, r, row, root + 1e-6, o, [](const Tensor &) { return false; },
            stats);
    };
    test::check(search(kInf, kInf) == 1, "in time the search proves the row");
    test::check(search(-kInf, kInf) == 0, "past its own deadline the search is open");
    // the search of the same row by verify, which has the same record, against the oracle's
    NnProperty p;
    p.lo = x - r;
    p.hi = x + r;
    p.A = row.expand_dims(0);
    p.b = (root + 1e-6).expand_dims(0);
    p.poly_case = {0};
    NnVerifyOptions same = aux_crown_options();
    same.crown_bab_root_steps = 0;
    same.relu_bab_crown_rounds = 0;
    std::map<std::string, int> seen;
    aux_check_crown_run("the row in time", nn, p, same, seen);
    test::check(seen["unsat"] == 1, "in time the oracle's search proves the row too");
    // out of reach, without corners of open nodes
    same.verified_margin = 1e3;
    same.crown_bab_witnesses = 0;
    aux_check_crown_run("the row out of reach", nn, p, same, seen);
    // the slopes of the row's affine form: a list with every layer, the ReLUs' given
    const std::vector<Tensor> slopes =
        priv_crown_bab_slopes(out, net, bounds, x, r, row, x.zeros_like({1}), o, stats);
    test::check(slopes.size() == 2 && slopes[0].defined(), "a list of slopes has every layer");
    // without corners of open nodes the network is asked at the root's alone
    int64_t asked = 0;
    o.deadline = kInf;
    o.witnesses = 0;
    o.margin = 1e3;
    priv_crown_bab(
        out, net, bounds, x, r, row, root + 1e-6, o,
        [&](const Tensor &) {
            ++asked;
            return false;
        },
        stats);
    test::check(asked == 1, "no witnesses: the corners of the root alone are checked");
}

/// The rows of a pass over a table's neurons: 32 numbers of 8 bytes per entry of the layers, the
/// inputs too where the net has fewer factors. The clock is read more often one byte below two
/// rows.
void aux_check_table_rows(oracle::Random &rnd) {
    const NeuralNetwork nn = aux_net(rnd, {9, 5, 5, 3}, 0.8);
    const Tensor x = rnd.matrix(1, 9) * 0.3, r = x.full_like({1, 9}, 0.5);
    const ZonoNet net(nn, 1, kInf, "singh", "length");
    const ZonoInput in = net.input_zonotope(x, r);
    const ZonoPropagation out = net.forward(in.c, in.dr, in.G, Tensor(), nullptr, true);
    ZonoBounds bounds;
    for (const ZonoLayerRecord &rec : out.layers) {
        bounds.l.push_back(rec.l);
        bounds.u.push_back(rec.u);
    }
    bounds.l.emplace_back();
    bounds.u.emplace_back();
    // the entries of the layers, and the clock's reads of a table
    int64_t entries = 9;
    for (const Layer &layer : nn.pairs().layers) {
        entries += layer.outputs() + layer.work();
    }
    const auto reads = [&](int64_t bytes) {
        const test::StepClock clock;
        const AffineTable t = priv_affine_table(out, net, bounds, x, r, {}, bytes);
        test::check(t.applicable && t.U > 2, "a table of several neurons");
        return clock.reads();
    };
    const int64_t two = 2 * 8 * 32 * entries;
    // verify with tables of these rows a pass against the oracle
    std::map<std::string, int> seen;
    NnProperty p = aux_property(rnd, 9, 3, 1, 0.5, 1, 0.0);
    p.b = p.b.full_like(p.b.shape(), aux_least_row(rnd, nn, p) - 0.1);
    NnVerifyOptions o = aux_crown_options();
    o.verified_margin = 1e3;
    o.num_init_gens = 1;
    o.affine_bab = true;
    const auto U = int64_t(nn.verify(p, 1e6, o).stats.at("affine_bab_crossing"));
    for (const int64_t bytes : {two, two - 1}) {
        o.crown_bab_memory_budget = bytes;
        const NnVerifyOptions theirs = aux_budget_options(nn, o, U);
        const std::string what = "a table by " + std::to_string(bytes) + " bytes a pass";
        aux_check_crown_run(what, nn, p, o, seen, &theirs);
    }
    test::check(reads(two) < reads(two - 1), "two rows of a pass fit into their bytes, not less");
}

/// Each round of CROWN's bounds in the check reads the clock as often as the one before.
void aux_check_rounds(oracle::Random &rnd) {
    const NeuralNetwork nn = aux_net(rnd, {2, 4, 4, 3}, 0.8);
    const NnProperty p = aux_property(rnd, 2, 3, 1, 0.5, 1, 0.0);
    NnVerifyOptions o = aux_options();
    o.falsification_method = "center";
    o.verified_margin = 1e3;
    o.max_verif_iter = 1;
    o.check_crown_iterations = 1;
    const auto reads = [&](int64_t rounds) {
        o.check_crown_rounds = rounds;
        const test::StepClock clock;
        nn.verify(p, 1e6, o);
        return clock.reads();
    };
    o.check_crown_rounds = 0;
    aux_check_run("no round of CROWN's bounds", nn, p, o);
    // the oracle's check has no round of CROWN's bounds: with one the verdict alone is compared
    o.check_crown_rounds = 1;
    test::check(nn.verify(p, 1e6, o).status == lean::verify_zonotack(nn, p, o, nullptr).status,
                "one round of CROWN's bounds: the oracle's verdict");
    const int64_t none = reads(0), one = reads(1), two = reads(2);
    test::check(one > none && two - one == one - none,
                "as many rounds of CROWN's bounds in the check as asked for");
}

/// One candidate leaves nothing to look ahead for: no pass more than without the look-ahead.
void aux_check_one_candidate(oracle::Random &rnd) {
    const NeuralNetwork nn = aux_net(rnd, {2, 4, 4, 3}, 0.8);
    NnProperty p = aux_property(rnd, 2, 3, 1, 0.5, 1, 0.0);
    p.b = p.b.full_like(p.b.shape(), aux_least_row(rnd, nn, p) - 0.05);
    NnVerifyOptions o = aux_crown_options();
    o.verified_margin = 1e3;
    std::map<std::string, int> seen;
    for (const int64_t candidates : {0, 1}) {
        // without a look-ahead the splits are the oracle's
        o.crown_bab_fsb = candidates;
        aux_check_crown_run(std::to_string(candidates) + " candidates", nn, p, o, seen);
    }
    const auto reads = [&](int64_t candidates) {
        o.crown_bab_fsb = candidates;
        const test::StepClock clock;
        const NnVerifyResult r = nn.verify(p, 1e6, o);
        test::check(r.stats.at("crown_bab_nodes") > 0, "a search that splits");
        return clock.reads();
    };
    const int64_t none = reads(0);
    test::check(reads(1) == none, "one candidate takes no pass");
    test::check(reads(2) > none, "two candidates take passes");
}

/// The nodes that the record's passes hold: where the steps in float32 bound a batch at once, a
/// budget of half of it gives two passes on the record, which read the clock more often than one.
void aux_check_exact_passes(oracle::Random &rnd) {
    const NeuralNetwork nn = aux_net(rnd, {2, 4, 4, 3}, 0.8);
    NnProperty p = aux_property(rnd, 2, 3, 1, 0.5, 1, 0.0);
    p.b = p.b.full_like(p.b.shape(), aux_least_row(rnd, nn, p) - 0.02);
    NnVerifyOptions o = aux_crown_options();
    o.dtype = DType::float32;
    o.crown_bab_search = true;
    o.crown_bab_batch = 8;
    // the bytes of a node in float64: 16 per entry of the layers, 12 per crossing neuron
    int64_t entries = 2;
    for (const Layer &layer : nn.pairs().layers) {
        entries += layer.outputs() + layer.work();
    }
    std::map<std::string, double> counts;
    const auto run = [&](int64_t bytes) {
        o.crown_bab_memory_budget = bytes;
        const test::StepClock clock;
        const NnVerifyResult r = nn.verify(p, 1e6, o);
        counts = aux_counts(r);
        return clock.reads();
    };
    const int64_t whole = run(int64_t(1) << 30);
    const std::map<std::string, double> all = counts;
    const auto node = int64_t(8 * (16 * double(entries) + 12 * all.at("crown_bab_crossing")));
    test::check(all.at("crown_bab_nodes") >= 8, "a search with batches of several nodes");
    // both budgets' nodes against the oracle's at the slopes of the steps in float32
    for (const int64_t nodes : {8, 4}) {
        o.crown_bab_memory_budget = nodes * node;
        aux_check_guided_run(std::to_string(nodes) + " nodes a pass", nn, p, o);
    }
    test::check(run(8 * node) == whole, "a budget of the whole batch takes no other pass");
    const int64_t halves = run(4 * node);
    test::check(counts == all, "the budget changes no number of the search");
    test::check(halves > whole, "a batch beyond the budget in float64 takes more passes");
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
    // the bounds, then the searches
    oracle::run("neuralNetwork.backwardBound", [&](oracle::Random &rnd) {
        if (oracle::pass() == "lean") {
            aux_check_ascent(rnd);
        }
    });
    oracle::run("neuralNetwork.verifyCrownBab", [&](oracle::Random &rnd) {
        if (oracle::pass() == "lean") {
            aux_check_searches(rnd);
            aux_check_one_polytope(rnd);
            aux_check_rounds(rnd);
            aux_check_table_rows(rnd);
            aux_check_one_candidate(rnd);
        } else {
            aux_check_exact_passes(rnd);
        }
    });
    return test::finish("the deadlines at every read of the clock");
}

#else

#include <iostream>

int main() {
    std::cerr
        << "test_lean_nn_deadlines skipped: the clock of the C library is replaced on Linux only\n";
    return 0;
}

#endif

// ---------------------------------------  END OF CODE  ---------------------------------------- //
