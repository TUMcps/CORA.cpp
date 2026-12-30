// priv_verify_options - the check of verify's options, and the VNN-COMP preset of each benchmark
//
// validate refuses an unknown strategy name (the registries' names) or option value.
// cora_vnncomp_options is the preset of the examples (examples/nn/vnncomp): the bounding
// "conzonotope" with zonotack falsification, input splits by zono-norm-gradient and the refinement
// of Prop. 2, then the benchmark's own changes (generator slots, neuron splits, ReLU rows, batch
// sizes); vnncomp_options adds the bounds of the competition. conzonotope_bounding_method
// "dual-iter" tightens the interval of the inputs only, which the refinement does not read, so the
// factor box of Fourier-Motzkin decides alone.
//
// Syntax:
//           NnVerifyOptions o = vnncomp_options("cora_2024");
//           o.validate();
//
// See also: cora/nn/neural_network/verify.h, verify.cpp
//
// References:
//    [1] L. Koller, T. Ladner, M. Althoff. "Out of the shadows: exploring a latent space for
//        neural network verification", ICLR 2026 (arXiv:2505.17854).

// Authors:       Claude Opus 5.5
// Written:       21-November-2026
// Last update:   03-December-2026
// Reviewed:      ---

// CORA.cpp only: option checks and presets (CORA's validateNNoptions, getDefaultVNNCOMPoptions)

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/nn/neural_network/options/nn_verify_options.h"
#include "cora/nn/neural_network/verify.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <regex>
#include <string>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// Checks ------------------------------------------------------------------------------------------

/// Fails unless value is one of the known ones.
void aux_one_of(const std::string &field, const std::string &value,
                const std::vector<std::string> &known) {
    if (std::find(known.begin(), known.end(), value) != known.end()) {
        return;
    }
    std::string list;
    for (const std::string &k : known) {
        list += (list.empty() ? "" : ", ") + k;
    }
    CORA_FAIL(Error::wrong_field_value,
              "the " + field + " '" + value + "' is unknown; known: " + list);
}

/// Fails unless the count is at least `least`.
void aux_at_least(const std::string &field, double value, double least) {
    if (!(value >= least)) {
        CORA_FAIL(Error::wrong_field_value, field + " must be at least " + std::to_string(least));
    }
}

/// The names of the strategies must be those of the registries.
void aux_check_strategies(const NnVerifyOptions &o) {
    // the strategies by the registries' names
    aux_one_of("falsification_method", o.falsification_method, attack_names());
    aux_one_of("bounding_method", o.bounding_method, bounding_names());
    const bool latent = o.bounding_method != "zonotope";
    aux_one_of("input_split_heuristic", o.input_split_heuristic,
               latent ? heuristic_names() : input_split_heuristic_names());
    std::vector<std::string> neuron = heuristic_names();
    neuron.emplace_back("none");
    if (latent) {
        aux_one_of("neuron_split_heuristic", o.neuron_split_heuristic, neuron);
        aux_one_of("relu_constraint_heuristic", o.relu_constraint_heuristic, neuron);
        aux_one_of("input_generator_heuristic", o.input_generator_heuristic, neuron);
    } else {
        if (o.neuron_split_heuristic != "none") {
            CORA_FAIL(Error::wrong_field_value, "neuron splits need the latent-space verifier "
                                                "(bounding_method 'conzonotope')");
        }
    }
}

/// The values of the switches must be among the known ones.
void aux_check_switches(const NnVerifyOptions &o) {
    // the values of the other switches
    aux_one_of("falsification_order", o.falsification_order, {"attack-first", "bound-first"});
    aux_one_of("verify_dequeue_type", o.verify_dequeue_type, {"front", "back", "half-half"});
    aux_one_of("verify_enqueue_type", o.verify_enqueue_type, {"prepend", "append"});
    aux_one_of("refinement_method", o.refinement_method,
               {"zonotack", "naive", "relu-bab", "crown-bab"});
    aux_one_of("relu_bab_order", o.relu_bab_order, {"output", "error"});
    aux_one_of("affine_bab_slopes", o.affine_bab_slopes, {"crown", "chord"});
    aux_one_of("bab_falsification_method", o.bab_falsification_method,
               {"zonotack", "center", "fgsm"});
    aux_one_of("approx_error_order", o.approx_error_order,
               {"sensitivity*length", "length", "sequential"});
    aux_one_of("poly_method", o.poly_method, {"bounds", "singh"});
    aux_one_of("conzonotope_bounding_method", o.conzonotope_bounding_method,
               {"fourier-motzkin", "dual-iter"});
    // the switches of the splits, the rows and Phase 2's bounds
    aux_one_of("neuron_split_position", o.neuron_split_position, {"zero", "middle"});
    aux_one_of("fourier_motzkin_order", o.fourier_motzkin_order, {"cora", "coralean"});
    aux_one_of("alpha_method", o.alpha_method, {"zonotope", "crown"});
    aux_one_of("outward_rounding", o.outward_rounding, {"auto", "on", "off"});
}

/// The counts and the budgets must be at least their least.
void aux_check_counts(const NnVerifyOptions &o) {
    // the counts
    aux_at_least("num_splits", double(o.num_splits), 1);
    aux_at_least("num_dimensions", double(o.num_dimensions), 0);
    aux_at_least("num_neuron_splits", double(o.num_neuron_splits), 0);
    aux_at_least("num_relu_constraints", o.num_relu_constraints, 0);
    aux_at_least("num_init_gens", o.num_init_gens, 1);
    aux_at_least("num_approx_err", o.num_approx_err, 0);
    aux_at_least("mini_batch_size", double(o.mini_batch_size), 1);
    aux_at_least("batch_memory_budget", double(o.batch_memory_budget), 0);
    // relu-bab's
    aux_at_least("relu_bab_dual_steps", double(o.relu_bab_dual_steps), 0);
    aux_at_least("relu_bab_witnesses", double(o.relu_bab_witnesses), 0);
    aux_at_least("relu_bab_frontier_bytes", double(o.relu_bab_frontier_bytes), 0);
    aux_at_least("relu_bab_memory_budget", double(o.relu_bab_memory_budget), 0);
    aux_at_least("relu_bab_init_gens", o.relu_bab_init_gens, 1);
    aux_at_least("relu_bab_faces", double(o.relu_bab_faces), 0);
    aux_at_least("relu_bab_root_steps", double(o.relu_bab_root_steps), 0);
    aux_at_least("relu_bab_farkas_steps", double(o.relu_bab_farkas_steps), 0);
    aux_at_least("relu_bab_alpha_iterations", double(o.relu_bab_alpha_iterations), 0);
    // crown-bab's
    aux_at_least("crown_bab_steps", double(o.crown_bab_steps), 0);
    aux_at_least("crown_bab_root_steps", double(o.crown_bab_root_steps), 0);
    aux_at_least("crown_bab_alpha_step", o.crown_bab_alpha_step, 0);
    aux_at_least("crown_bab_beta_step", o.crown_bab_beta_step, 0);
    aux_at_least("crown_bab_batch", double(o.crown_bab_batch), 1);
    aux_at_least("crown_bab_witnesses", double(o.crown_bab_witnesses), 0);
    aux_at_least("crown_bab_fsb", double(o.crown_bab_fsb), 0);
    aux_at_least("crown_bab_memory_budget", double(o.crown_bab_memory_budget), 0);
    aux_at_least("crown_product_steps", double(o.crown_product_steps), 0);
    aux_at_least("relu_bab_crown_time_share", o.relu_bab_crown_time_share, 0);
    aux_at_least("crown_product_iterations", double(o.crown_product_iterations), 0);
    aux_at_least("crown_product_max_share", o.crown_product_max_share, 0);
    aux_at_least("crown_product_step", o.crown_product_step, 0);
    aux_at_least("affine_bab_time_share", o.affine_bab_time_share, 0);
    aux_at_least("affine_bab_steps", double(o.affine_bab_steps), 0);
    aux_at_least("affine_bab_batch", double(o.affine_bab_batch), 1);
    aux_at_least("affine_bab_bisections", double(o.affine_bab_bisections), 0);
    aux_at_least("affine_bab_polyak", double(o.affine_bab_polyak), 0);
    // CROWN's bounds of the layer inputs: relu-bab's root and the check
    aux_at_least("relu_bab_crown_rounds", double(o.relu_bab_crown_rounds), 0);
    aux_at_least("relu_bab_crown_iterations", double(o.relu_bab_crown_iterations), 0);
    aux_at_least("relu_bab_crown_step", o.relu_bab_crown_step, 0);
    aux_at_least("check_crown_rounds", double(o.check_crown_rounds), 0);
    aux_at_least("check_crown_iterations", double(o.check_crown_iterations), 0);
    aux_at_least("refinement_max_iter", double(o.refinement_max_iter), 1);
    aux_at_least("refinement_min_move", o.refinement_min_move, 0);
    aux_at_least("polytope_bound_approx_max_iter", double(o.polytope_bound_approx_max_iter), 0);
    aux_at_least("max_candidates", double(o.max_candidates), 1);
    aux_at_least("pgd_min_steps", double(o.pgd_min_steps), 1);
    aux_at_least("pgd_steps", double(o.pgd_steps), 1);
    aux_at_least("pgd_restarts", double(o.pgd_restarts), 1);
    // the counts of Phase 2's steps
    aux_at_least("alpha_iterations", double(o.alpha_iterations), 0);
    aux_at_least("look_ahead_candidates", double(o.look_ahead_candidates), 1);
    aux_at_least("alpha_patience", double(o.alpha_patience), 1);
    aux_at_least("optimize_gap", o.optimize_gap, 0);
    aux_at_least("dual_iterations", double(o.dual_iterations), 0);
    aux_at_least("dual_relu_rows", double(o.dual_relu_rows), 0);
}

/// The step sizes, decay and momentum of PGD, and its hops and polish.
void aux_check_pgd(const NnVerifyOptions &o) {
    // PGD's step sizes, decay and momentum
    for (const double f : o.pgd_step_sizes) {
        if (!(f > 0)) {
            CORA_FAIL(Error::wrong_field_value, "pgd_step_sizes must be positive");
        }
    }
    if (!(o.pgd_step_decay > 0 && o.pgd_step_decay <= 1)) {
        CORA_FAIL(Error::wrong_field_value, "pgd_step_decay must be in (0, 1]");
    }
    if (!(o.pgd_momentum >= 0 && o.pgd_momentum < 1)) {
        CORA_FAIL(Error::wrong_field_value, "pgd_momentum must be in [0, 1)");
    }
    // PGD's hops and polish
    aux_at_least("pgd_hops", double(o.pgd_hops), 0);
    aux_at_least("pgd_hop_steps", double(o.pgd_hop_steps), 1);
    aux_at_least("pgd_hop_keep", double(o.pgd_hop_keep), 1);
    // each jump positive
    for (const double j : o.pgd_hop_jumps) {
        if (!(j > 0)) {
            CORA_FAIL(Error::wrong_field_value, "pgd_hop_jumps must be positive");
        }
    }
    aux_at_least("pgd_polish_steps", double(o.pgd_polish_steps), 0);
    aux_at_least("pgd_polish_keep", double(o.pgd_polish_keep), 1);
    aux_at_least("pgd_polish_every", double(o.pgd_polish_every), 1);
    if (!(o.pgd_polish_step > 0)) {
        CORA_FAIL(Error::wrong_field_value, "pgd_polish_step must be positive");
    }
    for (const double w : o.pgd_sign_windows) {
        if (!(w > 0)) {
            CORA_FAIL(Error::wrong_field_value, "pgd_sign_windows must be positive");
        }
    }
}

/// The margins and step sizes must be positive, the time share a fraction.
void aux_check_margins(const NnVerifyOptions &o) {
    // a row's margin: below 0 (or NaN) a violated row would count as verified
    if (!(o.verified_margin >= 0)) {
        CORA_FAIL(Error::wrong_field_value, "verified_margin must be at least 0");
    }
    // the folded properties' margin
    if (!(o.folded_margin > 0)) {
        CORA_FAIL(Error::wrong_field_value, "folded_margin must be positive");
    }
    if (!(o.dual_step_size > 0)) {
        CORA_FAIL(Error::wrong_field_value, "dual_step_size must be positive");
    }
    if (!(o.alpha_step_size > 0)) {
        CORA_FAIL(Error::wrong_field_value, "alpha_step_size must be positive");
    }
    if (!(o.attack_time_share >= 0 && o.attack_time_share <= 1)) {
        CORA_FAIL(Error::wrong_field_value, "attack_time_share must be in [0, 1]");
    }
}


// The presets -------------------------------------------------------------------------------------

/// The defaults of the presets: the latent-space bounding with zonotack falsification.
void aux_cora_defaults(NnVerifyOptions &o) {
    o.bounding_method = "conzonotope";
    o.refinement_method = "zonotack";
    o.bab_falsification_method = "zonotack";
    o.approx_error_order = "sensitivity*length";
    o.conzonotope_bounding_method = "dual-iter";
    o.polytope_bound_approx_max_iter = 3;
    o.input_generator_heuristic = o.input_split_heuristic = o.neuron_split_heuristic =
        o.relu_constraint_heuristic = "zono-norm-gradient";
    o.verify_dequeue_type = "half-half";
}

/// The benchmark's own changes of the defaults.
void aux_cora_benchmark(NnVerifyOptions &o, const std::string &name) {
    const double inf = std::numeric_limits<double>::infinity();
    if (name == "cgan") {
        o.num_neuron_splits = 1;
        o.mini_batch_size = 4;
        o.max_verif_iter = 100;
        o.neuron_split_heuristic = "least-unstable";
    } else if (name == "cifar100") {
        o.mini_batch_size = 8;
        o.neuron_split_heuristic = "least-unstable";
        o.bab_falsification_method = "fgsm";
        o.num_neuron_splits = 1;
        o.num_relu_constraints = 100;
        o.num_init_gens = 250;
        o.num_approx_err = 25;
        o.max_verif_iter = 1000;
        o.verify_enqueue_type = "append";
        // the benchmarks with fewer error slots or more splits
    } else if (name == "collins_rul_cnn") {
        o.num_approx_err = 100;
    } else if (name == "cora") {
        o.num_relu_constraints = inf;
        o.mini_batch_size = 32;
        o.num_neuron_splits = 1;
    } else if (name == "metaroom") {
        o.num_init_gens = 500;
        o.num_approx_err = 100;
        o.mini_batch_size = 4;
        o.max_verif_iter = 10;
        // the image benchmarks: fewer input generators
    } else if (name == "mnist_fc") {
        o.num_init_gens = 500;
        o.num_approx_err = 100;
    } else if (name == "oval21") {
        o.num_init_gens = 100;
        o.num_approx_err = 10;
    } else if (name == "safenlp") {
        o.num_neuron_splits = 1;
        o.num_relu_constraints = 100;
    } else if (name == "tinyimagenet") {
        o.num_init_gens = 500;
        o.num_approx_err = 0;
        o.num_neuron_splits = 1;
        o.mini_batch_size = 32;
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The check of the options ------------------------------------------------------------------------

void NnVerifyOptions::validate() const {
    // check inputs
    InputChecks checks;

    // 1. the strategies by the registries' names
    aux_check_strategies(*this);
    // 2. the values of the other switches
    aux_check_switches(*this);
    // 3. the counts and the budgets
    aux_check_counts(*this);
    // 4. PGD's step sizes, decay, momentum, hops and polish
    aux_check_pgd(*this);
    // 5. the margin of the folded properties, the step sizes and the time share
    aux_check_margins(*this);
}

// The preset of the latent-space verifier ---------------------------------------------------------

NnVerifyOptions cora_vnncomp_options(const std::string &category) {
    // check inputs
    InputChecks checks;

    // 1. the benchmark's name without its year
    const std::string name = std::regex_replace(category, std::regex("[_-](20[0-9][0-9])$"), "");
    // 2. the defaults of the latent-space verifier
    NnVerifyOptions o;
    aux_cora_defaults(o);
    // 3. the benchmark's own changes
    aux_cora_benchmark(o, name);
    // 4. the options
    return o;
}


// The competition preset --------------------------------------------------------------------------

// NOLINT(length): one adjustment per benchmark, as the competition preset's table
NnVerifyOptions vnncomp_options(const std::string &category) {
    // check inputs
    InputChecks checks;

    // 1. the benchmark's name without its year
    const std::string name = std::regex_replace(category, std::regex("[_-](20[0-9][0-9])$"), "");
    // 2. the preset of the latent-space verifier, then Phase 2's bounds as measured on the dev sets
    NnVerifyOptions o = cora_vnncomp_options(category);
    o.bounding_method = "zonotope-alpha";
    o.backward_bound = true;
    // 3. acasxu's few inputs: the zonotope's slopes, which move every later bound; else alpha-CROWN
    o.alpha_method = name == "acasxu" ? "zonotope" : "crown";
    // 4. sat_relu: CORA's bounding alone (docs/nn_verification.md, the dev seeds' scores)
    if (name == "sat_relu") {
        o.bounding_method = "conzonotope";
        o.backward_bound = false;
    }
    // 5. the wide conv nets whose alpha-CROWN steps cost more than they decide (the dev sets)
    if (name == "metaroom" || name == "soundnessbench" || name == "tinyimagenet") {
        o.alpha_iterations = 0;
    }
    // 6. lsnc_relu: the refinement decides its intervals, the slopes none (children leave 0.03)
    if (name == "lsnc_relu") {
        o.alpha_iterations = 0;
        o.refinement_min_move = 0.03;
    }
    // 7. traffic_signs' binarized nets: more attack, alpha-beta-CROWN's sign windows
    if (name == "traffic_signs_recognition") {
        o.attack_time_share = 0.9;
        o.attack_first_rounds = 1000000; // the share, not three rounds
        o.pgd_sign_windows = {0.1, 5.0};
    }
    // 8. relusplitter: the ReLU-split branch and bound (seed 213: 7 unsat of 12 against 5)
    if (name == "relusplitter") {
        o.refinement_method = "relu-bab";
    }
    // 9. soundnessbench: planted thin basins, alpha-beta-CROWN's small momentum steps
    if (name == "soundnessbench") {
        o.attack_time_share = 0.85;
        o.attack_first_rounds = 1000000; // the share, not three rounds
        o.pgd_hops = 16;
        o.pgd_polish_every = 4;
        o.root_check_first = true;
        o.pgd_polish_steps = 600;
        o.pgd_steps = 1000;
        o.pgd_restarts = 512;
        o.pgd_step_sizes = {0.0035, 0.005, 0.0075, 0.01, 0.015, 0.025};
        o.pgd_step_decay = 0.997;
        o.pgd_decay_at = {};
        o.pgd_momentum = 0.9;
    }
    // 10. nn4sys: the plain bounding of lindex' many small cases, the attack only briefly
    if (name == "nn4sys") {
        o.bounding_method = "conzonotope";
        o.backward_bound = false;
        o.attack_time_share = 0.05;
        // mscn's folded properties: outputs within 1.04e-5 of the bounds (mscn_2048d_dual)
        o.folded_margin = numerics::kFoldedMarginTight;
        o.folded_bounding = o.fold_one_group = o.parts_second_round = o.folded_rounding = true;
    }
    // 11. vit: all 3072 inputs a generator (32 GiB), no slope steps (docs/nn_verification.md)
    if (name == "vit") {
        o.memory_budget = int64_t(32) << 30;
        o.alpha_iterations = 0;
        o.crown_softmax_lse = true;
        // the products' planes per row where the layer bounds are cheap (dev seed 1001)
        o.crown_product_steps = 40;
        o.relu_bab_crown_step = 0.5;
        o.relu_bab_crown_time_share = 0.1;
    }
    // 12. vggnet16: a few moved pixels of a large net, each interval first by its lean zonotope
    if (name == "vggnet16") {
        o.lean_root_check = true;
        o.root_check_first = true;
    }
    // 13. the wide nets that crown-bab closes (dev seed 1001): ReLU splits under CROWN's node bound
    const bool affine = name == "safenlp" || name == "challenging_certified_training";

    // 14. crown-bab for the nets of the wide benchmarks
    if (name == "cifar100" || name == "tinyimagenet" || name == "vit" || affine) {
        o.refinement_method = "crown-bab";
    }
    // 15. their ReLU nets: each open row first on the root's affine form (dev seed 1001)
    if (name == "cifar100" || name == "tinyimagenet" || affine) {
        o.affine_bab = true;
    }
    // 16. the certified-training nets: the root's layer bounds on the windows, 5 slope steps
    if (name == "challenging_certified_training") {
        o.relu_bab_crown_windows = true;
        o.relu_bab_crown_iterations = 5;
        o.affine_bab_time_share = 0.2; // most of the time for crown-bab's stronger node bound
    }
    // 17. their convolution nets: crown-bab's steps in float32 by native convolutions
    if (name == "cifar100" || name == "tinyimagenet" || name == "challenging_certified_training") {
        o.crown_bab_search = true;
        o.native_conv = true;
    }
    // 18. yolo: crown-bab on plain CROWN's layer bounds (input splits keep too few generators)
    if (name == "yolo") {
        o.refinement_method = "crown-bab";
        o.crown_bab_search = true;
        o.native_conv = true;
        o.relu_bab_crown_iterations = 0;
    }

    // 19. vit: plain CROWN's layer bounds at the root
    if (name == "vit") {
        o.relu_bab_crown_iterations = 0; // plain CROWN's layer bounds at the root
    }

    // 20. tinyimagenet: the root net within the GPU's memory
    if (name == "tinyimagenet") {
        o.relu_bab_init_gens = 256; // the root net within the GPU's memory
    }

    // 21. the options of the benchmark
    return o;
}

bool priv_moving_slopes(const NnVerifyOptions &o) {
    // 1. steps on the open sets, but CROWN's, which keep the bounds, or at relu-bab's root
    return o.bounding_method == "zonotope-alpha" &&
           ((o.alpha_method != "crown" && o.alpha_iterations > 0) ||
            o.relu_bab_alpha_iterations > 0);
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
