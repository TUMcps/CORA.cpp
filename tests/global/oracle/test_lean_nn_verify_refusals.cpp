// test_lean_nn_verify_refusals - what verify refuses, and whether CORALean's oracle does too
//
// Every option of verify at a value just outside its range or at an unknown name is refused by
// CORA.cpp with the name of the option, and accepted at the end of its range. The oracle refuses
// some of them too (neuralNetwork.verifyZonotack); it runs with others, such as no pieces. The
// other refusals have no op: the bounds of crown-bab and affine-bab take one interval, a batch of
// several is an error and not the bound of the first one; a line needs a known method; the property
// has to fit the network.

// Authors:       Claude Opus 5.6
// Written:       25-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA's verify checks none of these
// ORACLE: coracpp/neuralNetwork/verify_bounding

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/oracle/neural_network.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "nn/neural_network/private/priv_verify.h"
#include "nn/neural_network/private/priv_zono_batch.h"
#include "nn_verify_testing.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::nn;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using O = NnVerifyOptions;

/// One option: its name, a refused and an accepted setting, and whether the oracle refuses too.
struct Case {
    std::string name;
    std::function<void(O &)> wrong, right;
    bool oracle = false;
};

/// An option of names: every unknown one is refused, `known` is not.
Case aux_name(const std::string &name, std::string O::*field, const std::string &known,
              bool oracle = false) {
    return {name, [field](O &o) { o.*field = "x"; }, [field, known](O &o) { o.*field = known; },
            oracle};
}

/// A count: one less than `least` is refused.
Case aux_count(const std::string &name, int64_t O::*field, int64_t least, bool oracle = false) {
    return {name, [field, least](O &o) { o.*field = least - 1; },
            [field, least](O &o) { o.*field = least; }, oracle};
}

/// A number: `wrong` is refused, `right` is not.
Case aux_number(const std::string &name, double O::*field, double wrong, double right,
                bool oracle = false) {
    return {name, [field, wrong](O &o) { o.*field = wrong; },
            [field, right](O &o) { o.*field = right; }, oracle};
}

/// A list of numbers: one `wrong` entry is refused.
Case aux_list(const std::string &name, std::vector<double> O::*field, double wrong, double right) {
    return {name, [field, wrong, right](O &o) { o.*field = {right, wrong}; },
            [field, right](O &o) { o.*field = {right}; }};
}


// The options -------------------------------------------------------------------------------------

/// The options of names.
std::vector<Case> aux_names() {
    return {aux_name("falsification_method", &O::falsification_method, "center"),
            aux_name("bounding_method", &O::bounding_method, "conzonotope"),
            aux_name("input_split_heuristic", &O::input_split_heuristic, "input-radius", true),
            aux_name("neuron_split_heuristic", &O::neuron_split_heuristic, "none"),
            aux_name("relu_constraint_heuristic", &O::relu_constraint_heuristic, "none"),
            aux_name("input_generator_heuristic", &O::input_generator_heuristic, "none"),
            aux_name("falsification_order", &O::falsification_order, "bound-first", true),
            aux_name("verify_dequeue_type", &O::verify_dequeue_type, "half-half", true),
            aux_name("verify_enqueue_type", &O::verify_enqueue_type, "append", true),
            // the searches and the lines
            aux_name("refinement_method", &O::refinement_method, "naive"),
            aux_name("relu_bab_order", &O::relu_bab_order, "error"),
            aux_name("affine_bab_slopes", &O::affine_bab_slopes, "chord"),
            aux_name("bab_falsification_method", &O::bab_falsification_method, "center", true),
            // the enclosures and the constraints
            aux_name("approx_error_order", &O::approx_error_order, "length"),
            aux_name("poly_method", &O::poly_method, "singh"),
            aux_name("conzonotope_bounding_method", &O::conzonotope_bounding_method, "dual-iter"),
            aux_name("neuron_split_position", &O::neuron_split_position, "middle"),
            aux_name("fourier_motzkin_order", &O::fourier_motzkin_order, "coralean", true),
            aux_name("alpha_method", &O::alpha_method, "crown", true)};
}

/// The counts and the budgets.
std::vector<Case> aux_counts() {
    return {
        aux_count("num_splits", &O::num_splits, 1),
        aux_count("num_dimensions", &O::num_dimensions, 0, true),
        aux_count("num_neuron_splits", &O::num_neuron_splits, 0),
        aux_count("mini_batch_size", &O::mini_batch_size, 1),
        aux_count("batch_memory_budget", &O::batch_memory_budget, 0),
        aux_count("relu_bab_dual_steps", &O::relu_bab_dual_steps, 0),
        aux_count("relu_bab_witnesses", &O::relu_bab_witnesses, 0),
        aux_count("relu_bab_frontier_bytes", &O::relu_bab_frontier_bytes, 0),
        aux_count("relu_bab_memory_budget", &O::relu_bab_memory_budget, 0),
        aux_count("relu_bab_faces", &O::relu_bab_faces, 0),
        aux_count("relu_bab_root_steps", &O::relu_bab_root_steps, 0),
        aux_count("relu_bab_farkas_steps", &O::relu_bab_farkas_steps, 0),
        aux_count("relu_bab_alpha_iterations", &O::relu_bab_alpha_iterations, 0),
        // the steps and batches of crown-bab and affine-bab
        aux_count("crown_bab_steps", &O::crown_bab_steps, 0),
        aux_count("crown_bab_root_steps", &O::crown_bab_root_steps, 0),
        aux_count("crown_bab_batch", &O::crown_bab_batch, 1),
        aux_count("crown_bab_witnesses", &O::crown_bab_witnesses, 0),
        aux_count("crown_bab_fsb", &O::crown_bab_fsb, 0),
        aux_count("crown_bab_memory_budget", &O::crown_bab_memory_budget, 0),
        aux_count("crown_product_steps", &O::crown_product_steps, 0),
        aux_count("crown_product_iterations", &O::crown_product_iterations, 0),
        aux_count("affine_bab_steps", &O::affine_bab_steps, 0),
        aux_count("affine_bab_batch", &O::affine_bab_batch, 1),
        aux_count("affine_bab_bisections", &O::affine_bab_bisections, 0),
        aux_count("affine_bab_polyak", &O::affine_bab_polyak, 0),
        // the rounds of CROWN's bounds, the refinement and the attack's points
        aux_count("relu_bab_crown_rounds", &O::relu_bab_crown_rounds, 0),
        aux_count("relu_bab_crown_iterations", &O::relu_bab_crown_iterations, 0),
        aux_count("check_crown_rounds", &O::check_crown_rounds, 0),
        aux_count("check_crown_iterations", &O::check_crown_iterations, 0),
        aux_count("refinement_max_iter", &O::refinement_max_iter, 1),
        aux_count("polytope_bound_approx_max_iter", &O::polytope_bound_approx_max_iter, 0, true),
        aux_count("max_candidates", &O::max_candidates, 1),
        aux_count("pgd_min_steps", &O::pgd_min_steps, 1), aux_count("pgd_steps", &O::pgd_steps, 1),
        aux_count("pgd_restarts", &O::pgd_restarts, 1),
        // the slopes, the dual bound and the attack
        aux_count("alpha_iterations", &O::alpha_iterations, 0),
        aux_count("look_ahead_candidates", &O::look_ahead_candidates, 1),
        aux_count("alpha_patience", &O::alpha_patience, 1),
        aux_count("dual_iterations", &O::dual_iterations, 0),
        aux_count("dual_relu_rows", &O::dual_relu_rows, 0), aux_count("pgd_hops", &O::pgd_hops, 0),
        aux_count("pgd_hop_steps", &O::pgd_hop_steps, 1),
        aux_count("pgd_hop_keep", &O::pgd_hop_keep, 1),
        aux_count("pgd_polish_steps", &O::pgd_polish_steps, 0),
        aux_count("pgd_polish_keep", &O::pgd_polish_keep, 1),
        aux_count("pgd_polish_every", &O::pgd_polish_every, 1)};
}

/// The steps, shares and margins.
std::vector<Case> aux_numbers() {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    return {aux_number("num_relu_constraints", &O::num_relu_constraints, -1, 0),
            aux_number("num_init_gens", &O::num_init_gens, 0, 1),
            aux_number("num_approx_err", &O::num_approx_err, -1, 0),
            aux_number("relu_bab_init_gens", &O::relu_bab_init_gens, 0.5, 1),
            aux_number("crown_bab_alpha_step", &O::crown_bab_alpha_step, -0.1, 0),
            aux_number("crown_bab_beta_step", &O::crown_bab_beta_step, -0.1, 0),
            aux_number("relu_bab_crown_time_share", &O::relu_bab_crown_time_share, -0.1, 0),
            aux_number("crown_product_max_share", &O::crown_product_max_share, -0.1, 0),
            aux_number("crown_product_step", &O::crown_product_step, -0.1, 0),
            aux_number("affine_bab_time_share", &O::affine_bab_time_share, -0.1, 0),
            aux_number("relu_bab_crown_step", &O::relu_bab_crown_step, -0.1, 0),
            // those of the refinement and the attack
            aux_number("refinement_min_move", &O::refinement_min_move, nan, 0),
            aux_number("optimize_gap", &O::optimize_gap, -0.1, 0),
            aux_number("pgd_step_decay", &O::pgd_step_decay, 1.1, 1),
            aux_number("pgd_step_decay", &O::pgd_step_decay, 0, 0.1),
            aux_number("pgd_momentum", &O::pgd_momentum, 1, 0.9),
            aux_number("pgd_momentum", &O::pgd_momentum, -0.1, 0),
            aux_number("pgd_polish_step", &O::pgd_polish_step, 0, 0.1),
            aux_number("verified_margin", &O::verified_margin, -0.1, 0),
            aux_number("verified_margin", &O::verified_margin, nan, 0),
            aux_number("folded_margin", &O::folded_margin, 0, 0.1),
            aux_number("dual_step_size", &O::dual_step_size, 0, 0.1),
            aux_number("alpha_step_size", &O::alpha_step_size, 0, 0.1),
            aux_number("attack_time_share", &O::attack_time_share, 1.1, 1),
            aux_number("attack_time_share", &O::attack_time_share, -0.1, 0),
            aux_list("pgd_step_sizes", &O::pgd_step_sizes, 0, 0.1),
            aux_list("pgd_hop_jumps", &O::pgd_hop_jumps, 0, 0.1),
            aux_list("pgd_sign_windows", &O::pgd_sign_windows, 0, 0.1)};
}

/// Each option at its wrong value is refused by verify and, where it reads it, by the oracle, and
/// taken at the right one.
void aux_check_options(const NeuralNetwork &nn, const NnProperty &p, const std::vector<Case> &all) {
    for (const Case &c : all) {
        O o = aux_options();
        o.bounding_method = "zonotope-alpha";
        o.max_verif_iter = 1;
        O wrong = o, right = o;
        c.wrong(wrong);
        c.right(right);
        test::check(
            test::raises([&] { nn.verify(p, 1.0, wrong); }, Error::wrong_field_value, c.name),
            c.name + " outside its range is refused");
        right.validate();
        if (c.oracle) {
            test::check(test::raises([&] { lean::verify_zonotack(nn, p, wrong, nullptr); },
                                     Error::special_error, c.name),
                        c.name + " outside its range is refused by the oracle");
        }
    }
    // "back" and neuron splits: an option of another bounding
    O back = aux_options();
    back.verify_dequeue_type = "back";
    test::check(test::raises([&] { nn.verify(p, 1.0, back); }, Error::wrong_field_value,
                             "verify_dequeue_type"),
                "the queue's back is the interval bounding's");
    O split = aux_options();
    split.bounding_method = "zonotope";
    split.input_split_heuristic = "largest-radius";
    split.neuron_split_heuristic = "least-unstable";
    test::check(test::raises([&] { nn.verify(p, 1.0, split); }, Error::wrong_field_value,
                             "neuron splits need the latent-space verifier"),
                "neuron splits of intervals");
}


// The property ------------------------------------------------------------------------------------

/// A property that does not fit the network, a case that does not exist, a wrong timeout and a
/// layer the verifier has not.
void aux_check_property(const NeuralNetwork &nn, const NnProperty &p) {
    const auto refuses = [&](const std::string &what, Error::Id id,
                             const std::function<void(NnProperty &)> &change) {
        NnProperty q = p;
        change(q);
        test::check(test::raises([&] { nn.verify(q, 1.0, aux_options()); }, id), what);
    };
    const int64_t C = p.lo.shape()[0], n = p.lo.shape()[1], P = p.A.shape()[0], K = p.A.shape()[1],
                  m = p.A.shape()[2];
    const Error::Id shape = Error::dimension_mismatch;
    refuses("the intervals as a vector", shape, [&](NnProperty &q) {
        q.lo = q.lo.reshape({C * n});
        q.hi = q.hi.reshape({C * n});
    });
    refuses("other numbers of ends", shape, [&](NnProperty &q) { q.hi = q.hi.slice(0, 0, 1); });
    refuses("intervals of another dimension", shape, [&](NnProperty &q) {
        q.lo = q.lo.slice(1, 0, n - 1);
        q.hi = q.hi.slice(1, 0, n - 1);
    });
    refuses("no interval", shape, [&](NnProperty &q) {
        q.lo = q.lo.slice(0, 0, 0);
        q.hi = q.hi.slice(0, 0, 0);
    });
    // the polytopes
    refuses("rows as a matrix", shape, [&](NnProperty &q) { q.A = q.A.reshape({P * K, m}); });
    refuses("rows of another dimension", shape,
            [&](NnProperty &q) { q.A = q.A.slice(2, 0, m - 1); });
    refuses("offsets as a vector", shape, [&](NnProperty &q) { q.b = q.b.reshape({P * K}); });
    refuses("offsets of fewer polytopes", shape, [&](NnProperty &q) { q.b = q.b.slice(0, 0, 1); });
    refuses("offsets of fewer rows", shape, [&](NnProperty &q) { q.b = q.b.slice(1, 0, K - 1); });
    refuses("a polytope without a case", shape, [&](NnProperty &q) { q.poly_case.pop_back(); });
    refuses("the case after the last", Error::wrong_value,
            [&](NnProperty &q) { q.poly_case.back() = C; });
    refuses("a negative case", Error::wrong_value, [&](NnProperty &q) { q.poly_case[0] = -1; });
    for (const double timeout : {-1.0, std::numeric_limits<double>::quiet_NaN()}) {
        test::check(test::raises([&] { nn.verify(p, timeout, aux_options()); }, Error::wrong_value),
                    "a timeout that is no duration");
    }
    // the layers of sets and points alone
    for (const Activation a : {Activation::softplus, Activation::root, Activation::inv_sqrt_root,
                               Activation::group_sort}) {
        std::vector<Activation> acts = nn.pairs().activations;
        acts[0] = a;
        const NeuralNetwork other(cora::nn::detail::Pairs{}, nn.pairs().layers, acts);
        test::check(
            test::raises([&] { other.verify(p, 1.0, aux_options()); }, Error::not_supported),
            "a layer that verify has not");
    }
}


// The bounds of one interval ----------------------------------------------------------------------

/// The root bounds of priv_crown_bab_slopes on the interval (x, r) against the oracle's backward
/// bound at the slopes it returns. The oracle refuses two intervals too.
void aux_check_root_slopes(const NeuralNetwork &nn, const ZonoPropagation &out,
                           const std::vector<Tensor> &slopes, const Tensor &root, const Tensor &x,
                           const Tensor &r, const Tensor &rows) {
    const int64_t K = rows.shape()[0];
    for (int64_t k = 0; k < K; ++k) {
        // the layers with row k's slopes; -1 (a chord) stands where no lower line is read
        std::vector<lean::CrownLayer> layers;
        for (std::size_t i = 0; i < nn.pairs().layers.size(); ++i) {
            const Layer &map = nn.pairs().layers[i];
            layers.push_back(lean::CrownLayer::linear(map.W, map.b.expand_dims(-1)));
            if (nn.pairs().activations[i] == Activation::relu) {
                const Tensor a = slopes.at(i).slice(0, k, k + 1).matrix_transpose();
                layers.push_back(lean::CrownLayer::relu(out.layers[i].l.matrix_transpose(),
                                                        out.layers[i].u.matrix_transpose(),
                                                        a.maximum(a.zeros_like())));
            }
        }
        const Tensor row = rows.slice(0, k, k + 1), xc = x.matrix_transpose(),
                     rc = r.matrix_transpose();
        oracle::check("the root at the returned slopes, row " + std::to_string(k),
                      root.reshape({K, 1}).slice(0, k, k + 1),
                      lean::backward_bound(layers, xc, rc, row));
        test::check(test::raises(
                        [&] {
                            lean::backward_bound(layers, Tensor::concat({xc, xc}, 1),
                                                 Tensor::concat({rc, rc}, 1), row);
                        },
                        Error::special_error),
                    "the oracle refuses two intervals");
    }
}

/// crown-bab and affine-bab on two intervals and on none: refused, on one of them not.
void aux_check_intervals(const NeuralNetwork &nn, const NnProperty &p) {
    const double inf = std::numeric_limits<double>::infinity();
    const ZonoNet net(nn, inf, inf, "bounds", "length");
    const Tensor rows = p.A.slice(0, 0, 1).squeeze(0), offsets = p.b.slice(0, 0, 1).squeeze(0);
    CrownBabOptions o;
    o.root_steps = o.steps = 1;
    std::map<std::string, double> stats;
    for (const int64_t sets : {1, 2, 0}) {
        const Tensor lo = p.lo.slice(0, 0, 1), hi = p.hi.slice(0, 0, 1);
        const auto stack = [&](const Tensor &t) {
            return sets == 0 ? t.slice(0, 0, 0) : sets == 1 ? t : Tensor::concat({t, t}, 0);
        };
        const Tensor x = stack((lo + hi) * 0.5), r = stack((hi - lo) * 0.5);
        // the record is of one interval: the number of intervals alone is wrong
        const Tensor x1 = (lo + hi) * 0.5, r1 = (hi - lo) * 0.5;
        const ZonoInput in = net.input_zonotope(x1, r1);
        const ZonoPropagation out =
            net.forward(in.c, in.dr, in.G, x1.zeros_like({1, 0}), nullptr, true);
        const ZonoBounds bounds;
        const auto none = [](const Tensor &) { return false; };
        // every entry of the two searches
        const std::map<std::string, std::function<void()>> calls{
            {"priv_crown_bab",
             [&] { priv_crown_bab(out, net, bounds, x, r, rows, offsets, o, none, stats); }},
            {"priv_crown_bab_roots",
             [&] { priv_crown_bab_roots(out, net, bounds, x, r, rows, offsets, o, stats); }},
            {"priv_crown_bab_slopes",
             [&] { priv_crown_bab_slopes(out, net, bounds, x, r, rows, offsets, o, stats); }},
            {"priv_affine_table", [&] {
                 const std::vector<Tensor> slopes =
                     priv_crown_bab_slopes(out, net, bounds, x1, r1, rows.slice(0, 0, 1),
                                           offsets.slice(0, 0, 1), o, stats);
                 priv_affine_table(out, net, bounds, x, r, slopes, int64_t(1) << 30);
             }}};
        // the valid interval: the slopes' bound is the oracle's
        if (sets == 1) {
            Tensor root;
            const std::vector<Tensor> slopes = priv_crown_bab_slopes(
                out, net, bounds, x, r, rows, offsets.zeros_like(), o, stats, &root);
            aux_check_root_slopes(nn, out, slopes, root, x, r, rows);
        }
        for (const auto &[name, call] : calls) {
            const std::string what = name + " of " + std::to_string(sets) + " intervals";
            if (sets == 1) {
                test::run_case(what, call);
            } else {
                test::check(test::raises(call, Error::wrong_value, "bounds one interval"), what);
            }
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("neuralNetwork.verifyZonotack", [](test::oracle::Random &rnd) {
        if (test::oracle::pass() != "lean") {
            return;
        }
        const NeuralNetwork nn = aux_net(rnd, {3, 4, 3}, 0.5);
        const NnProperty p = aux_property(rnd, 3, 3, 2, 0.2, 2, -9.0);
        aux_check_options(nn, p, aux_names());
        aux_check_options(nn, p, aux_counts());
        aux_check_options(nn, p, aux_numbers());
        aux_check_property(nn, p);
        aux_check_intervals(nn, p);
    });
    return test::finish("what verify refuses, against the oracle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
