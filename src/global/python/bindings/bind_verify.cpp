// bind_verify - the Python binding of verify
//
// See also: bindings/bindings.h, bindings.cpp

// Authors:       Claude Sonnet 5.5, Claude Opus 5.5
// Written:       01-October-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA.cpp only: the Python package has no CORA counterpart.

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/neural_network/options/nn_verify_options.h"
#include "cora/nn/neural_network/verify.h"
#include "global/python/bindings/bindings.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::python;
using namespace cora::nn;

// NOLINTBEGIN(backend,clones): numpy and torch arrays are converted to Tensor; .def rows repeat

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The verify options from keywords: each keyword one field of NnVerifyOptions.
NnVerifyOptions verify_options_of(const NnVerifyOptions &o, const py::kwargs &kwargs) {
    py::object holder = py::cast(o);
    for (const auto &[key, value] : kwargs) {
        const std::string name = py::cast<std::string>(key);
        if (!py::hasattr(holder, name.c_str())) {
            CORA_FAIL(Error::wrong_field_value, "no option '" + name + "'");
        }
        py::setattr(holder, name.c_str(), value);
    }
    return py::cast<NnVerifyOptions>(holder);
}

} // namespace


// ===========================================  MAIN  =========================================== //

void bind_verify(py::module_ &m) {
    // the options of verify, CORA's names, as attributes and keywords
    py::class_<NnVerifyOptions> cls(m, "NnVerifyOptions", docs::NnVerifyOptions);
    cls.def(py::init([](const py::kwargs &kwargs) {
                return verify_options_of(NnVerifyOptions{}, kwargs);
            }),
            "The defaults, with any field given as a keyword")
        .def("validate", &NnVerifyOptions::validate, docs::validate_MethodOptions)
        .def_property(
            "dtype",
            [](const NnVerifyOptions &o) {
                return o.dtype ? std::optional<std::string>(dtype_name(*o.dtype)) : std::nullopt;
            },
            [](NnVerifyOptions &o, const std::optional<std::string> &name) {
                if (name && *name != "float32" && *name != "float64") {
                    CORA_FAIL(Error::wrong_field_value,
                              "dtype must be 'float32', 'float64' or None (not set)");
                }
                o.dtype.reset();
                if (name) {
                    o.dtype = *name == "float32" ? DType::float32 : DType::float64;
                }
            },
            docs::NnVerifyOptions_dtype);
#define CORA_VERIFY_FIELD(name, doc) cls.def_readwrite(#name, &NnVerifyOptions::name, doc)
    // the attacks and their order
    CORA_VERIFY_FIELD(falsification_method, "The attack: 'pgd', 'fgsm', 'center', 'zonotack'");
    CORA_VERIFY_FIELD(falsification_order, "'attack-first' or 'bound-first'");
    CORA_VERIFY_FIELD(attack_time_share, "The share of the timeout of the first attack");
    CORA_VERIFY_FIELD(attack_first_rounds, "The rounds of the first attack at most");
    CORA_VERIFY_FIELD(pgd_steps, "PGD: the steps per round");
    CORA_VERIFY_FIELD(pgd_restarts,
                      "PGD: the restarts per interval (per target with pgd_targeted)");
    CORA_VERIFY_FIELD(pgd_targeted, "PGD: restarts per polytope of the case, each toward its own");
    CORA_VERIFY_FIELD(pgd_step_size, "PGD: the step as a share of the interval radius");
    CORA_VERIFY_FIELD(pgd_decay, "PGD: the factor of the step at each decay point");
    CORA_VERIFY_FIELD(pgd_decay_at, "PGD: the decay points as shares of the steps");
    // the PGD steps, hops and polish
    CORA_VERIFY_FIELD(pgd_step_sizes,
                      "PGD: the steps of the restarts as shares of the radius, cycled");
    CORA_VERIFY_FIELD(pgd_step_decay, "PGD: the factor of the step at every step");
    CORA_VERIFY_FIELD(pgd_momentum, "PGD: the momentum of the gradient whose sign is the step");
    // PGD's hops and polish
    CORA_VERIFY_FIELD(pgd_hops, "PGD: the hops of the best points after each round");
    CORA_VERIFY_FIELD(pgd_hop_steps, "PGD: the steps of a hop");
    CORA_VERIFY_FIELD(pgd_hop_keep, "PGD: the best points that hop");
    CORA_VERIFY_FIELD(pgd_hop_jumps, "PGD: the jumps of the hops as shares of the radius, in turn");
    CORA_VERIFY_FIELD(pgd_polish_steps,
                      "PGD: the Adam steps polishing the best points near a basin");
    CORA_VERIFY_FIELD(pgd_polish_step, "PGD: the polish's step as a share of the radius");
    CORA_VERIFY_FIELD(pgd_polish_every, "PGD: the hops between polishes");
    CORA_VERIFY_FIELD(pgd_polish_keep, "PGD: the best points that are polished");
    CORA_VERIFY_FIELD(pgd_sign_windows,
                      "PGD: the half-width of the sign's straight-through gradient, per round");
    CORA_VERIFY_FIELD(lean_root_check,
                      "Each interval first by one unrecorded zonotope of all its factors");
    CORA_VERIFY_FIELD(native_conv, "The convolutions by the tensors' own operation (cuDNN)");
    CORA_VERIFY_FIELD(root_check_first, "The bounding's first batch before the first attack");
    CORA_VERIFY_FIELD(max_candidates, "The confirm checks per attack step at most");
    CORA_VERIFY_FIELD(pgd_min_steps, "The PGD steps that the shrunk restarts fit in the time");
    CORA_VERIFY_FIELD(seed, "The seed of the restarts");
    // the bounding and its splits
    CORA_VERIFY_FIELD(bounding_method, "'zonotope', 'conzonotope' or 'zonotope-alpha'");
    CORA_VERIFY_FIELD(input_split_heuristic, "CORA's input_split_heuristic");
    CORA_VERIFY_FIELD(neuron_split_heuristic, "CORA's neuron_split_heuristic, or 'none'");
    CORA_VERIFY_FIELD(num_splits, "The pieces per split");
    CORA_VERIFY_FIELD(num_dimensions, "The input dimensions split per set");
    CORA_VERIFY_FIELD(verify_dequeue_type, "'front', 'back' (zonotope) or 'half-half'");
    CORA_VERIFY_FIELD(verify_enqueue_type, "'prepend' or 'append'");
    CORA_VERIFY_FIELD(max_verif_iter, "The batches of the branch and bound at most");
    CORA_VERIFY_FIELD(verified_margin, "The margin of a verified row");
    CORA_VERIFY_FIELD(outward_rounding, "'auto' (on for lean alone), 'on' or 'off'");
    CORA_VERIFY_FIELD(folded_margin, "A folded property's verified_margin at most");
    CORA_VERIFY_FIELD(folded_bounding, "A folded property: cora.nn.verify's FOLDED_BOUNDING");
    CORA_VERIFY_FIELD(fold_one_group, "A property folded in one group is folded as well");
    CORA_VERIFY_FIELD(parts_second_round, "The parts left open by their share: once more");
    CORA_VERIFY_FIELD(folded_rounding, "folded_margin plus the bounds' float64 rounding bound");
    CORA_VERIFY_FIELD(memory_budget, "Bytes per set; 0: 1 GiB");
    CORA_VERIFY_FIELD(batch_memory_budget, "Bytes per batch of sets; 0: memory_budget");
    CORA_VERIFY_FIELD(device, "Where the network goes ('cpu', 'cuda'); empty: its own");
    // CORA's verify
    CORA_VERIFY_FIELD(refinement_method, "'zonotack' or 'naive'");
    CORA_VERIFY_FIELD(bab_falsification_method, "CORA's falsification_method in the search");
    CORA_VERIFY_FIELD(num_init_gens, "The input generators (inf: all)");
    CORA_VERIFY_FIELD(num_approx_err, "The error generators per layer (inf: all)");
    CORA_VERIFY_FIELD(approx_error_order, "'sensitivity*length', 'length' or 'sequential'");
    CORA_VERIFY_FIELD(poly_method, "'bounds' or 'singh'");
    CORA_VERIFY_FIELD(conzonotope_bounding_method, "'fourier-motzkin' or 'dual-iter'");
    CORA_VERIFY_FIELD(polytope_bound_approx_max_iter, "The Fourier-Motzkin passes");
    CORA_VERIFY_FIELD(refinement_max_iter, "The propagations of Prop. 2 per set, plus one");
    CORA_VERIFY_FIELD(
        refinement_min_move,
        "A child leaves Prop. 2's passes once its interval moves by at most this; 0: none");
    CORA_VERIFY_FIELD(num_neuron_splits, "The neurons split per set");
    // the neuron splits, the ReLU rows, the batches and the repairs
    CORA_VERIFY_FIELD(neuron_split_position, "'zero' or 'middle'");
    CORA_VERIFY_FIELD(num_relu_constraints, "The ReLU rows per set (inf: all)");
    CORA_VERIFY_FIELD(relu_constraint_heuristic, "CORA's relu_constraint_heuristic");
    CORA_VERIFY_FIELD(input_generator_heuristic, "CORA's input_generator_heuristic");
    CORA_VERIFY_FIELD(mini_batch_size, "The sets per batch at most");
    CORA_VERIFY_FIELD(exact_backprop, "CORA's exact_backprop: the gradient through the lines");
    CORA_VERIFY_FIELD(fourier_motzkin_order, "'cora' (fast) or 'coralean' (the oracle's)");
    // Phase 2: the backward bound, the dual certificate, the slopes
    CORA_VERIFY_FIELD(backward_bound, "The check also takes CROWN's backward bound");
    CORA_VERIFY_FIELD(dual_certificate, "The check also takes the Lagrangian bound of the rows");
    CORA_VERIFY_FIELD(dual_iterations, "dual_certificate: Adam steps on the multipliers");
    CORA_VERIFY_FIELD(dual_step_size, "dual_certificate: Adam's step on the multipliers");
    CORA_VERIFY_FIELD(dual_relu_rows, "dual_certificate: crossing ReLUs whose faces are rows");
    // relu-bab: the root and the nodes
    CORA_VERIFY_FIELD(relu_bab_dual_steps, "relu-bab: dual steps per node from its parent's");
    CORA_VERIFY_FIELD(relu_bab_witnesses, "relu-bab: nodes per depth whose factors are candidates");
    CORA_VERIFY_FIELD(relu_bab_frontier_bytes,
                      "relu-bab: open nodes' bytes at most; 0: 1/4 budget");
    CORA_VERIFY_FIELD(relu_bab_memory_budget,
                      "relu-bab: the root set's bytes; 0: 3/4 of the batch budget");
    CORA_VERIFY_FIELD(relu_bab_init_gens, "relu-bab: the root's input generators at most");
    CORA_VERIFY_FIELD(relu_bab_order, "relu-bab: the split order, 'output' or 'error'");
    CORA_VERIFY_FIELD(relu_bab_faces, "relu-bab: the next unsplit neurons' faces per node");
    CORA_VERIFY_FIELD(relu_bab_root_steps, "relu-bab: dual steps of the root's faces");
    CORA_VERIFY_FIELD(relu_bab_farkas_steps,
                      "relu-bab: dual steps of Farkas' certificate; 0: none");
    CORA_VERIFY_FIELD(relu_bab_alpha_iterations, "relu-bab: the root's slope steps, no patience");
    CORA_VERIFY_FIELD(relu_bab_crown_rounds,
                      "relu-bab: rounds of CROWN's bounds of the root's layers");
    CORA_VERIFY_FIELD(relu_bab_crown_iterations, "relu-bab: alpha-CROWN steps of those bounds");
    CORA_VERIFY_FIELD(relu_bab_crown_step, "relu-bab: Adam's step of those slopes");
    CORA_VERIFY_FIELD(relu_bab_crown_time_share,
                      "relu-bab: the slope steps' share of the time left");
    CORA_VERIFY_FIELD(relu_bab_crown_windows, "relu-bab: CROWN's bounds on receptive windows");
    // crown-bab: CROWN's node bound with the splits' multipliers
    CORA_VERIFY_FIELD(crown_bab_steps, "crown-bab: Adam steps on a node's slopes and multipliers");
    CORA_VERIFY_FIELD(crown_bab_root_steps, "crown-bab: the root's steps");
    CORA_VERIFY_FIELD(crown_bab_alpha_step, "crown-bab: Adam's step on the lower slopes");
    CORA_VERIFY_FIELD(crown_bab_beta_step, "crown-bab: Adam's step on the multipliers");
    CORA_VERIFY_FIELD(crown_bab_batch, "crown-bab: nodes bounded at once at most");
    CORA_VERIFY_FIELD(crown_bab_fsb, "crown-bab: look-ahead candidates per node; <= 1: BaBSR");
    CORA_VERIFY_FIELD(crown_bab_search,
                      "crown-bab: the steps in the search dtype, else in float64, which decides");
    CORA_VERIFY_FIELD(crown_bab_memory_budget,
                      "crown-bab: bytes of one batch's passes; 0: half the batch budget");
    CORA_VERIFY_FIELD(crown_bab_witnesses,
                      "crown-bab: open nodes per batch whose corners are checked");
    // crown-bab: a product's planes per row
    CORA_VERIFY_FIELD(crown_product_steps, "crown-bab: root steps on the products' planes");
    CORA_VERIFY_FIELD(crown_product_step, "crown-bab: Adam's step on the products' planes");
    CORA_VERIFY_FIELD(crown_product_start, "crown-bab: the planes' mix the steps start at");
    CORA_VERIFY_FIELD(crown_product_iterations, "crown-bab: the layer bounds' steps with planes");
    CORA_VERIFY_FIELD(crown_product_max_share, "crown-bab: planes if a plain round is this cheap");
    CORA_VERIFY_FIELD(affine_bab, "crown-bab: first the branch and bound on the affine form");
    CORA_VERIFY_FIELD(affine_bab_slopes, "affine-bab: the ReLUs' slopes, 'crown' or 'chord'");
    CORA_VERIFY_FIELD(affine_bab_time_share, "affine-bab: its share of the time left at most");
    CORA_VERIFY_FIELD(affine_bab_search,
                      "affine-bab: the steps in the search dtype, else in float64, which decides");
    CORA_VERIFY_FIELD(affine_bab_bisections, "affine-bab: bisections of a step's line search");
    CORA_VERIFY_FIELD(affine_bab_polyak, "affine-bab: Polyak steps toward the margin first");
    CORA_VERIFY_FIELD(affine_bab_steps, "affine-bab: ascent steps on a node's multipliers");
    CORA_VERIFY_FIELD(affine_bab_batch, "affine-bab: nodes bounded at once at most");
    // CROWN's bounds of the layer inputs in the check
    CORA_VERIFY_FIELD(check_crown_rounds, "the check's rounds of CROWN's bounds of the layers");
    CORA_VERIFY_FIELD(check_crown_iterations, "the check's alpha-CROWN steps of those bounds");
    CORA_VERIFY_FIELD(crown_softmax_lse, "CROWN bounds a softmax above by its log-sum-exp");
    CORA_VERIFY_FIELD(look_ahead_candidates, "The candidates of the look-ahead heuristic fsb");
    CORA_VERIFY_FIELD(alpha_iterations, "zonotope-alpha: Adam steps on the ReLU slopes");
    CORA_VERIFY_FIELD(alpha_patience, "zonotope-alpha: steps without progress before it stops");
    CORA_VERIFY_FIELD(alpha_method, "zonotope-alpha: 'zonotope' (the lines) or 'crown' (backward)");
    // which sets Phase 2 optimizes, Adam's step, then the repairs
    CORA_VERIFY_FIELD(
        optimize_gap,
        "zonotope-alpha and dual_certificate: the largest gap of a set they optimize");
    CORA_VERIFY_FIELD(alpha_step_size, "zonotope-alpha: Adam's step on the slopes");
    CORA_VERIFY_FIELD(remember_point_splits_only,
                      "A split's side is remembered at a point center only; False: under an "
                      "interval center too, its rows raised by the error radius (both sound)");
// CORA's presets and the registered names
#undef CORA_VERIFY_FIELD
    // the preset of the competition, and CORA's own
    m.def(
        "vnncomp_options",
        [](const std::string &category, const py::kwargs &kwargs) {
            return verify_options_of(vnncomp_options(category), kwargs);
        },
        py::arg("category"), docs::vnncomp_options);
    m.def(
        "cora_vnncomp_options",
        [](const std::string &category, const py::kwargs &kwargs) {
            return verify_options_of(cora_vnncomp_options(category), kwargs);
        },
        py::arg("category"), docs::cora_vnncomp_options);
    // the registered names of the strategies
    m.def(
        "verify_strategies",
        [] {
            py::dict out;
            out["attacks"] = attack_names();
            out["boundings"] = bounding_names();
            out["heuristics"] = heuristic_names();
            out["input_split_heuristics"] = input_split_heuristic_names();
            return py::object(std::move(out)); // Any in the stubs, as reach
        },
        "The registered strategy names of verify, by kind");
    // the verdict on a property, with the confirm check from Python
    auto nn = py::reinterpret_borrow<py::class_<NeuralNetwork>>(m.attr("NeuralNetwork"));
    nn.def(
        "verify",
        [](const NeuralNetwork &net, const py::object &lo, const py::object &hi,
           const std::vector<int64_t> &poly_case, const py::object &A, const py::object &b,
           double timeout, const std::optional<NnVerifyOptions> &verify_options,
           const py::object &confirm) {
            NnProperty property{tensor_of(lo, "lo"), tensor_of(hi, "hi"), poly_case,
                                tensor_of(A, "A"), tensor_of(b, "b")};
            // the Python check, called back for each candidate
            ConfirmFn check;
            if (!confirm.is_none()) {
                check =
                    [confirm](const std::vector<double> &x) -> std::optional<std::vector<double>> {
                    const py::object y =
                        confirm(py::array_t<double>(py::ssize_t(x.size()), x.data()));
                    if (y.is_none()) {
                        return std::nullopt;
                    }
                    return py::cast<std::vector<double>>(y);
                };
            }
            const NnVerifyResult r =
                net.verify(property, timeout, verify_options.value_or(NnVerifyOptions{}), check);
            py::dict out;
            // the verdict, the counterexample and the counts as a dict
            out["status"] = r.status;
            out["x"] = r.x;
            out["y"] = r.y;
            out["stats"] = r.stats;
            out["note"] = r.note;
            out["trusted"] = r.trusted;
            // the methods that others replaced, a dict each
            py::list fallbacks;
            for (const NnFallback &f : r.fallbacks) {
                fallbacks.append(py::dict(py::arg("replaced") = f.replaced, py::arg("by") = f.by,
                                          py::arg("why") = f.why, py::arg("count") = f.count));
            }
            out["fallbacks"] = std::move(fallbacks);
            return py::object(std::move(out)); // Any in the stubs, as reach
        },
        py::arg("lo"), py::arg("hi"), py::arg("poly_case"), py::arg("A"), py::arg("b"),
        py::arg("timeout"), py::arg("options") = py::none(), py::arg("confirm") = py::none(),
        "CORA's verify of the property: the input intervals lo, hi (C, n), the unsafe polytopes "
        "A (P, K, m) y <= b (P, K) of the cases poly_case (P); confirm(x) returns the output of a "
        "counterexample or None (default: x, moved into the interval of a case, has its float64 "
        "output in a polytope of that case). A dict: status ('sat', "
        "'unsat', 'unknown'), x, y, stats, note, trusted (the own bounding whose 'unsat' it is), "
        "fallbacks (the methods that others replaced: replaced, by, why, count)");
}

// NOLINTEND(backend,clones)

// ---------------------------------------  END OF CODE  ---------------------------------------- //
