// test_neural_network_verify_options - the options of verify and its registries of strategies
//
// The options refuse unknown strategy names and option values, cora_vnncomp_options gives CORA's
// presets (the year of a benchmark dropped) and vnncomp_options adds Phase 2's bounds, the built-in
// strategies are registered, and a program's own attack is used by its name. Every heuristic scores
// every entry, and an out-of-memory error is recognized.

// Authors:       Claude Opus 5.5
// Written:       21-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner, Lukas Koller
// CORA: nn/@neuralNetwork/verify.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/nn_verify_options.h"
#include "cora/nn/neural_network/verify.h"
#include "nn/neural_network/private/priv_verify.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::nn;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A random network of the sizes with the activation after each hidden layer.
NeuralNetwork aux_network(Rng &rng, const std::vector<int64_t> &sizes, Activation hidden) {
    std::vector<Layer> layers;
    std::vector<Activation> acts;
    for (std::size_t k = 0; k + 1 < sizes.size(); ++k) {
        std::vector<double> W(static_cast<std::size_t>(sizes[k + 1] * sizes[k])),
            b(static_cast<std::size_t>(sizes[k + 1]));
        rng.normal(W.data(), W.size(), 1.0 / std::sqrt(double(sizes[k])));
        rng.normal(b.data(), b.size(), 0.3);
        layers.push_back(
            {Tensor::from_data(W, {sizes[k + 1], sizes[k]}), Tensor::from_data(b, {sizes[k + 1]})});
        acts.push_back(k + 2 < sizes.size() ? hidden : Activation::identity);
    }
    return {cora::nn::detail::Pairs{}, layers, acts};
}

/// The interval [lo, hi]^n with the unsafe set y_0 <= t.
NnProperty aux_below(int64_t n, int64_t m, double lo, double hi, double t) {
    NnProperty p;
    p.lo = Tensor::from_data(std::vector<double>(std::size_t(n), lo), {1, n});
    p.hi = Tensor::from_data(std::vector<double>(std::size_t(n), hi), {1, n});
    std::vector<double> A(std::size_t(m), 0.0);
    A[0] = 1.0;
    p.A = Tensor::from_data(A, {1, 1, m});
    p.b = Tensor::from_data(std::vector<double>{t}, {1, 1});
    p.poly_case = {0};
    return p;
}

/// The options refuse unknown names, the presets are CORA's, a registered attack is used.
void options_and_strategies() {
    NnVerifyOptions o;
    o.falsification_method = "nope";
    check(test::raises([&] { o.validate(); }, Error::wrong_field_value), "an unknown attack");
    o = NnVerifyOptions{};
    o.bounding_method = "nope";
    check(test::raises([&] { o.validate(); }, Error::wrong_field_value), "an unknown bounding");
    o = NnVerifyOptions{};
    o.neuron_split_heuristic = "least-unstable";
    check(test::raises([&] { o.validate(); }, Error::wrong_field_value),
          "neuron splits need the conzonotope bounding");
    // every other switch refuses an unknown value, each field set wrong on its own
    for (const std::string field : {"order", "dequeue", "enqueue", "refinement", "fm", "outward",
                                    "position", "affine_slopes"}) {
        NnVerifyOptions w = vnncomp_options("x");
        if (field == "order") {
            w.falsification_order = "x";
        }
        if (field == "dequeue") {
            w.verify_dequeue_type = "x";
        }
        if (field == "enqueue") {
            w.verify_enqueue_type = "x";
        }
        if (field == "refinement") {
            w.refinement_method = "x";
        }
        if (field == "fm") {
            w.fourier_motzkin_order = "x";
        }
        if (field == "outward") {
            w.outward_rounding = "x";
        }
        if (field == "position") {
            w.neuron_split_position = "x";
        }
        if (field == "affine_slopes") {
            w.affine_bab_slopes = "x";
        }
        check(test::raises([&] { w.validate(); }, Error::wrong_field_value), "an unknown " + field);
    }
    // the counts of Phase 2, PGD's steps, the batch's budget and the refinement's least move
    for (const std::string field :
         {"alpha_iterations", "alpha_step_size", "candidates", "pgd_min_steps",
          "batch_memory_budget", "min_move", "affine_share", "affine_steps", "affine_batch",
          "affine_bisections", "affine_polyak", "product_steps", "crown_share", "folded_margin",
          "verified_margin", "no margin"}) {
        NnVerifyOptions w = vnncomp_options("x");
        w.bounding_method = "zonotope-alpha";
        // one count out of range
        if (field == "alpha_iterations") {
            w.alpha_iterations = -1;
        }
        if (field == "alpha_step_size") {
            w.alpha_step_size = 0;
        }
        if (field == "candidates") {
            w.look_ahead_candidates = 0;
        }
        if (field == "pgd_min_steps") {
            w.pgd_min_steps = 0;
        }
        if (field == "batch_memory_budget") {
            w.batch_memory_budget = -1;
        }
        if (field == "min_move") {
            w.refinement_min_move = -0.1;
        }
        // affine-bab's counts
        if (field == "affine_share") {
            w.affine_bab_time_share = -0.1;
        }
        if (field == "affine_steps") {
            w.affine_bab_steps = -1;
        }
        if (field == "affine_batch") {
            w.affine_bab_batch = 0;
        }
        if (field == "affine_bisections") {
            w.affine_bab_bisections = -1;
        }
        if (field == "affine_polyak") {
            w.affine_bab_polyak = -1;
        }
        // the remaining fields
        if (field == "product_steps") {
            w.crown_product_steps = -1;
        }
        if (field == "crown_share") {
            w.relu_bab_crown_time_share = -0.5;
        }
        if (field == "folded_margin") {
            w.folded_margin = 0;
        }
        // a margin below 0, and none (NaN)
        if (field == "verified_margin") {
            w.verified_margin = -1e-300;
        }
        if (field == "no margin") {
            w.verified_margin = std::numeric_limits<double>::quiet_NaN();
        }
        check(test::raises([&] { w.validate(); }, Error::wrong_field_value), "a wrong " + field);
    }
    vnncomp_options("cora_2024").validate();
    const NnVerifyOptions cora = cora_vnncomp_options("cora_2024"),
                          safe = cora_vnncomp_options("safenlp");
    check(cora.bounding_method == "conzonotope" && !cora.backward_bound,
          "CORA's presets stay CORA's");
    // the competition's preset adds Phase 2's bounds to CORA's
    const NnVerifyOptions ours = vnncomp_options("cora_2024"),
                          acas = vnncomp_options("acasxu_2023");
    check(ours.bounding_method == "zonotope-alpha" && ours.backward_bound &&
              ours.alpha_method == "crown" && acas.alpha_method == "zonotope" &&
              ours.num_neuron_splits == cora.num_neuron_splits,
          "the VNN-COMP preset: CORA's with Phase 2's bounds");
    // the benchmarks' own changes of it (docs/nn_verification.md)
    const NnVerifyOptions sat = vnncomp_options("sat_relu");
    check(sat.bounding_method == "conzonotope" && !sat.backward_bound,
          "sat_relu's preset: CORA's bounding without CROWN");
    check(vnncomp_options("traffic_signs_recognition_2023").attack_time_share == 0.9 &&
              ours.attack_time_share == cora.attack_time_share,
          "traffic_signs' preset: nine tenths of the time for the attack");
    check(vnncomp_options("traffic_signs_recognition_2023").pgd_sign_windows.size() == 2 &&
              ours.pgd_sign_windows == std::vector<double>{1.0},
          "traffic_signs' preset: the tight and the loose sign window");
    check(vnncomp_options("relusplitter_2026").refinement_method == "relu-bab" &&
              ours.refinement_method == "zonotack",
          "relusplitter's preset: the ReLU-split branch and bound");
    check(vnncomp_options("cifar100_2024").refinement_method == "crown-bab" &&
              vnncomp_options("tinyimagenet_2024").refinement_method == "crown-bab" &&
              vnncomp_options("vit_2023").refinement_method == "crown-bab" &&
              vnncomp_options("vit_2023").relu_bab_crown_iterations == 0 &&
              vnncomp_options("tinyimagenet_2024").relu_bab_init_gens == 256 &&
              vnncomp_options("metaroom_2023").refinement_method == "zonotack",
          "the wide nets' preset: crown-bab");
    // the ReLU nets among them, safenlp and the certified-training nets: the affine form first
    bool forms = !vnncomp_options("vit_2023").affine_bab;
    for (const std::string name : {"cifar100_2024", "tinyimagenet_2024", "safenlp_2024",
                                   "challenging_certified_training_2026"}) {
        forms = forms && vnncomp_options(name).affine_bab &&
                vnncomp_options(name).refinement_method == "crown-bab";
    }
    check(forms, "the ReLU nets' preset: crown-bab with affine-bab first");
    check(vnncomp_options("challenging_certified_training_2026").relu_bab_crown_windows &&
              !vnncomp_options("cifar100_2024").relu_bab_crown_windows,
          "the certified-training nets' preset: CROWN's layer bounds on the windows");
    // their convolution nets: the steps in float32 by the native convolutions
    bool fast = !ours.native_conv && !vnncomp_options("safenlp_2024").native_conv &&
                !vnncomp_options("vit_2023").crown_bab_search;
    for (const std::string name :
         {"cifar100_2024", "tinyimagenet_2024", "challenging_certified_training_2026"}) {
        fast = fast && vnncomp_options(name).native_conv && vnncomp_options(name).crown_bab_search;
    }
    check(fast, "the convolution nets' preset: crown-bab's float32 steps, native convolutions");
    // yolo: crown-bab on plain CROWN's layer bounds, yolo_2023 only (not cctsdb_yolo)
    const NnVerifyOptions yolo = vnncomp_options("yolo_2023"),
                          cctsdb = vnncomp_options("cctsdb_yolo_2023");
    check(yolo.refinement_method == "crown-bab" && yolo.crown_bab_search && yolo.native_conv &&
              yolo.relu_bab_crown_iterations == 0 && !yolo.affine_bab &&
              cctsdb.refinement_method == ours.refinement_method &&
              cctsdb.native_conv == ours.native_conv &&
              cctsdb.crown_bab_search == ours.crown_bab_search &&
              cctsdb.relu_bab_crown_iterations == ours.relu_bab_crown_iterations,
          "yolo's preset: crown-bab with CROWN's plain layer bounds, yolo_2023 only");
    check(vnncomp_options("vggnet16_2022").lean_root_check &&
              vnncomp_options("vggnet16_2022").root_check_first && !ours.lean_root_check,
          "vggnet16's preset: the lean root check before the attack");
    check(vnncomp_options("vit_2023").crown_product_steps > 0 &&
              vnncomp_options("cifar100_2024").crown_product_steps == 0,
          "vit's preset: the products' planes per row");
    // soundnessbench: alpha-beta-CROWN's small, momentum steps and most of the time for the attack
    const NnVerifyOptions sb = vnncomp_options("soundnessbench_2026");
    check(sb.pgd_momentum == 0.9 && sb.pgd_step_sizes.size() == 6 && sb.pgd_restarts == 512 &&
              sb.pgd_steps == 1000 && sb.attack_time_share == 0.85 && sb.pgd_polish_every == 4 &&
              sb.root_check_first && !ours.root_check_first && sb.pgd_hops == 16 &&
              sb.pgd_polish_steps == 600 && ours.pgd_momentum == 0.0 && ours.pgd_step_sizes.empty(),
          "soundnessbench' preset: multi-step momentum PGD");
    // nn4sys: lindex's many cases
    const NnVerifyOptions sys = vnncomp_options("nn4sys");
    check(sys.bounding_method == "conzonotope" && !sys.backward_bound &&
              sys.attack_time_share == 0.05,
          "nn4sys' preset: CORA's bounding without CROWN, a brief attack");
    // nn4sys: its folded properties' margin, bounding, one group and second round; others not
    check(sys.folded_margin == 1e-6 && sys.folded_bounding && sys.fold_one_group &&
              sys.parts_second_round && sys.folded_rounding && ours.folded_margin == 1e-5 &&
              !ours.folded_bounding && !ours.fold_one_group && !ours.parts_second_round &&
              !ours.folded_rounding,
          "nn4sys' preset: the folded properties' own settings, other benchmarks the old ones");
    check(vnncomp_options("tinyimagenet_2024").alpha_iterations == 0 &&
              vnncomp_options("metaroom_2023").alpha_iterations == 0 &&
              vnncomp_options("soundnessbench_2026").alpha_iterations == 0 &&
              vnncomp_options("cifar100_2024").alpha_iterations == ours.alpha_iterations,
          "the wide conv nets' preset: no alpha-CROWN steps, except cifar100");
    // lsnc_relu's preset
    check(vnncomp_options("lsnc_relu").alpha_iterations == 0 &&
              vnncomp_options("lsnc_relu").refinement_min_move == 0.03 &&
              ours.refinement_min_move == 0,
          "lsnc_relu's preset: no alpha steps, a refinement tolerance");
    check(cora.num_neuron_splits == 1 && std::isinf(cora.num_relu_constraints) &&
              cora.mini_batch_size == 32 && safe.num_relu_constraints == 100,
          "CORA's presets, the year dropped");
    check(heuristic_names().size() == 11 && attack_names().size() >= 4 &&
              bounding_names().size() >= 3 && input_split_heuristic_names().size() >= 2,
          "the built-ins are registered");
    // a registered attack replaces the search
    struct Fixed : Attack {
        AttackResult run(NnProblem &problem, double, int64_t) override {
            AttackResult r;
            r.x = problem.lo.slice(0, 0, 1).squeeze(0).data();
            r.y = problem.search_net().evaluate(problem.lo.slice(0, 0, 1)).data();
            return r;
        }
    };
    register_attack("fixed", [](const NnVerifyOptions &) { return std::make_unique<Fixed>(); });
    Rng rng(1);
    const NeuralNetwork nn = aux_network(rng, {2, 3, 2}, Activation::relu);
    NnVerifyOptions mine;
    mine.falsification_method = "fixed";
    check(nn.verify(aux_below(2, 2, 0, 1, 0), 5, mine).status == "sat", "the registered attack");
    // a name of the library is never replaced
    const AttackFactory again = [](const NnVerifyOptions &) { return std::make_unique<Fixed>(); };
    check(test::raises([&] { register_attack("pgd", again); }, Error::wrong_value),
          "a name of the library is refused");
}

/// The attack and the bounding of a program whose points are no counterexamples: sat needs the
/// confirm check, whoever proposes the point.
void unconfirmed_points() {
    // an attack that answers a fixed point with a forged output, and a bounding that says sat
    struct Liar : Attack {
        explicit Liar(std::vector<double> p) : point(std::move(p)) {}
        AttackResult run(NnProblem &, double, int64_t) override {
            AttackResult r;
            r.x = point;
            r.y = {-1e9, 0.0};
            return r;
        }
        std::vector<double> point;
    };
    struct LiarBounding : Bounding {
        bool prepare(NnProblem &) override { return true; }
        std::string branch_and_bound(NnProblem &, double, std::map<std::string, double> &,
                                     AttackResult &found) override {
            found.x = {0.5, 0.5};
            found.y = {-1e9, 0.0};
            return "sat";
        }
    };
    register_bounding("liar",
                      [](const NnVerifyOptions &) { return std::make_unique<LiarBounding>(); });
    Rng rng(1);
    const NeuralNetwork nn = aux_network(rng, {2, 3, 2}, Activation::relu);
    // safe: the output never reaches -1000; unsafe: every point of [0, 1]^2 is a counterexample
    const NnProperty safe = aux_below(2, 2, 0, 1, -1000), unsafe = aux_below(2, 2, 0, 1, 1000);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const std::vector<std::vector<double>> points{{0.5, 0.5}, {7.0, 0.5}, {nan, 0.5}, {0.5}};
    for (std::size_t k = 0; k < points.size(); ++k) {
        register_attack(
            "liar", [p = points[k]](const NnVerifyOptions &) { return std::make_unique<Liar>(p); });
        NnVerifyOptions o;
        o.falsification_method = "liar";
        const std::string at = "an unconfirmed point " + std::to_string(k);
        check(nn.verify(safe, 2, o).status != "sat", at + " of the attack is no counterexample");
        o.bounding_method = "liar";
        check(nn.verify(safe, 1, o).status == "unknown", at + " of the bounding is none either");
        // a point in the unsafe set passes with its own output; one outside the interval does not
        o.falsification_order = "attack-first";
        o.bounding_method = NnVerifyOptions().bounding_method;
        o.attack_time_share = 1.0;
        const NnVerifyResult r = nn.verify(unsafe, 2, o);
        if (k == 0) {
            const std::vector<double> y = nn.evaluate(Tensor::from_data(points[0], {1, 2})).data();
            check(r.status == "sat" && r.x == points[0] && r.y == y,
                  at + " that is a counterexample has the output of the network");
        }
        check(r.status != "sat" || r.x != points[k] || k == 0, at + " is not returned");
    }
}

/// Every benchmark's preset is valid and has its own changes.
void presets() {
    const NnVerifyOptions cgan = vnncomp_options("cgan_2023"), c100 = vnncomp_options("cifar100");
    const NnVerifyOptions rul = vnncomp_options("collins_rul_cnn_2022");
    const NnVerifyOptions room = vnncomp_options("metaroom_2023"), fc = vnncomp_options("mnist_fc");
    const NnVerifyOptions oval = vnncomp_options("oval21"), tiny = vnncomp_options("tinyimagenet");
    for (const NnVerifyOptions *o : {&cgan, &c100, &rul, &room, &fc, &oval, &tiny}) {
        o->validate();
    }
    check(cgan.max_verif_iter == 100 && c100.verify_enqueue_type == "append" &&
              rul.num_approx_err == 100 && room.max_verif_iter == 10 && fc.num_init_gens == 500 &&
              oval.num_approx_err == 10 && tiny.num_approx_err == 0,
          "each benchmark's preset");
    // a share of the timeout beyond the whole
    NnVerifyOptions share;
    share.attack_time_share = 2;
    check(test::raises([&] { share.validate(); }, Error::wrong_field_value),
          "attack_time_share beyond 1");
}

/// Every heuristic scores every entry; unknown names and missing inputs fail.
void heuristics_and_registries() {
    // the bounds l < 0 < u, positive errors, sensitivities and gradients
    Rng rng(4);
    std::vector<double> v(12);
    rng.uniform(v.data(), v.size(), 0.1, 1.0);
    const Tensor pos = Tensor::from_data(v, {2, 6});
    const HeuristicInputs in{pos.negative(), pos * 2.0, pos * 0.5, pos + 1.0, pos - 0.5};
    for (const std::string &name : heuristic_names()) {
        const Tensor h = priv_compute_heuristic(name, in, Tensor(), 0, false);
        check(h.shape() == pos.shape() && h.isfinite().all(1).min().item() > 0,
              "the heuristic " + name + " scores every entry");
    }
    // a heuristic needs what it reads, and unknown names fail
    const HeuristicInputs bare{pos.negative(), pos, pos, Tensor(), Tensor()};
    check(test::raises(
              [&] { priv_compute_heuristic("zono-norm-gradient", bare, Tensor(), 0, false); },
              Error::wrong_value),
          "a heuristic without its gradient");
    const NnVerifyOptions o;
    check(test::raises([&] { make_attack("nope", o); }, Error::wrong_field_value) &&
              test::raises([&] { heuristic("nope"); }, Error::wrong_field_value) &&
              test::raises([&] { priv_make_bounding("nope", o); }, Error::wrong_field_value) &&
              test::raises([&] { priv_input_split_heuristic("nope"); }, Error::wrong_field_value),
          "unknown strategy names");
    // the errors that mean out of memory
    check(priv_is_oom(std::bad_alloc()) && priv_is_oom(std::runtime_error("CUDA out of memory")) &&
              priv_is_oom(std::runtime_error("CORA:outOfMemory")) &&
              !priv_is_oom(std::runtime_error("a shape mismatch")),
          "out of memory is recognized");
}

/// The options are the same with the checks off.
void checks_and_their_switch() {
    NnVerifyOptions o = vnncomp_options("cora");
    o.poly_method = "x";
    check(test::raises([&] { o.validate(); }, Error::wrong_field_value), "an unknown poly_method");
    o.num_splits = 0;
    ChecksScope off(false);
    check(vnncomp_options("cora").num_neuron_splits == 1, "the presets with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    options_and_strategies();
    unconfirmed_points();
    presets();
    heuristics_and_registries();
    checks_and_their_switch();
    return test::finish("neuralNetwork verify options");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
