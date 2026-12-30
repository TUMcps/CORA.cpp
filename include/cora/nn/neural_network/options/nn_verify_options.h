// nn_verify_options - the options and the result of NeuralNetwork::verify
//
// The options of verify: the strategies by name (a falsification method, a bounding method, their
// order), the parameters of the attack and of the search, the repairs of unsound steps and the
// memory budgets. The preset of a VNN-COMP benchmark is cora_vnncomp_options(category) or
// vnncomp_options(category). The result, an NnVerifyResult, is the verdict "sat" (with the
// counterexample), "unsat" or "unknown", and the statistics of the run. validate() fails with
// wrong_field_value for an unknown name of a strategy or an option.
//
// Syntax:
//           NnVerifyOptions options = vnncomp_options("acasxu_2023");
//           options.pgd_steps = 200;
//           NnVerifyResult r = nn.verify(property, timeout, options);
//
// Options:
//           every member of NnVerifyOptions has its meaning, range and default in the comment
//             beside it; the
//           members are grouped: falsification (falsification_*, attack_*, pgd_*), folded
//             properties
//           (folded_*), repairs of unsound steps (on by default) and the bounding and memory
//
// See also: verify.h, neural_network.h
//
// References:
//    [1] L. Koller, T. Ladner, M. Althoff. "Out of the shadows: exploring a latent space for neural
//        network verification", ICLR 2026 (arXiv:2505.17854).

// Authors:       Claude Opus 5.5
// Written:       11-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Lukas Koller, Tobias Ladner
// CORA: nn/@neuralNetwork/verify.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tolerance.h"

#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace cora::nn {
// The options -------------------------------------------------------------------------------------

/// The options of verify: the strategies by name, the search and the bounds, the memory.
struct NnVerifyOptions {
    // the order and the falsification around the branch and bound
    std::string falsification_method = "pgd";         ///< or "fgsm", "center", "zonotack"
    std::string falsification_order = "attack-first"; ///< or "bound-first"
    double attack_time_share = 0.3;                   ///< of the timeout at most, for attack-first
    int64_t attack_first_rounds = 3; ///< rounds of restarts at most, for attack-first
    /// The number of steps of the gradient attack.
    int64_t pgd_steps = 100;
    /// The number of restarts of the gradient attack.
    int64_t pgd_restarts = 64;
    bool pgd_targeted = false;   ///< restarts per polytope of the case, each toward its own one
    double pgd_step_size = 0.25; ///< times the interval radius
    /// The decay of the step of the gradient attack.
    double pgd_decay = 0.5;
    std::vector<double> pgd_decay_at = {0.5, 0.75}; ///< fractions of the steps
    /// The step of each restart as a share of the interval radius, cycled over an interval's
    /// restarts (a basin only a certain step reaches, alpha-beta-CROWN's multi-alpha PGD); empty:
    /// pgd_step_size.
    std::vector<double> pgd_step_sizes = {};
    /// The factor of the step at every step (alpha-beta-CROWN's pgd_lr_decay), besides pgd_decay.
    double pgd_step_decay = 1.0;
    /// The sign step takes the sign of the running mean of the gradients with this momentum (the
    /// sign of Adam's step, alpha-beta-CROWN's attack): 0 is the sign of the gradient itself.
    double pgd_momentum = 0.0;
    /// Hops after each round (alpha-beta-CROWN's iterated local search): the pgd_hop_keep best
    /// points jump by a random share of the radius (pgd_hop_jumps, in turn) and descend again for
    /// pgd_hop_steps steps, a decoy basin's way out; 0: none.
    int64_t pgd_hops = 0;
    /// The number of steps of the hop of the gradient attack.
    int64_t pgd_hop_steps = 800;
    /// The number of candidates that the hop keeps.
    int64_t pgd_hop_keep = 128;

    /// The jumps of the hop.
    std::vector<double> pgd_hop_jumps = {0.1, 0.2, 0.4, 0.6};
    /// The polish after each round and hop that comes within 1e-4 of the unsafe set: Adam's steps
    /// of pgd_polish_step times the radius (decaying 0.999 a step) from the pgd_polish_keep best
    /// points, which settle a point into the basin that the sign steps oscillate around; 0: none.
    int64_t pgd_polish_steps = 0;
    /// The step of the polish of the gradient attack.
    double pgd_polish_step = 0.0006;
    /// The number of candidates that the polish keeps.
    int64_t pgd_polish_keep = 8;
    int64_t pgd_polish_every = 1; ///< the hops between polishes (after each round, always)
    /// The half-widths of the sign activation's straight-through gradient (1 on |z| <= w), one per
    /// round of restarts in turn (alpha-beta-CROWN's tight 0.1 and loose 5 SignMerge on
    /// traffic_signs); the candidates are always checked on the true network.
    std::vector<double> pgd_sign_windows = {1.0};
    /// attack-first: the bounding's first batch over the root intervals comes before the attack (an
    /// unsat the bounds decide at once is not left to a long attack).
    bool root_check_first = false;
    /// The convolutions by the tensors' own operation (Tensor::conv2d, conv_transpose2d: torch's,
    /// cuDNN's on CUDA) instead of the patches' products: faster and lighter, other rounding
    /// (nn_verification.md, "Native convolutions").
    bool native_conv = false;
    /// Before the branch and bound, every interval by one unrecorded zonotope with a generator per
    /// moved input and a slot per neuron with an error (few moved inputs of a large net).
    bool lean_root_check = false;
    int64_t max_candidates = 8; ///< confirm checks per attack step
    /// PGD's restarts shrink until this many steps fit in the attack's time (a slow, wide network).
    int64_t pgd_min_steps = 10;
    /// The seed of the random choices.
    uint64_t seed = 0;
    // the bounding and its splits
    std::string bounding_method = "zonotope"; ///< "conzonotope", "zonotope-alpha"
    /// The heuristic that splits the input.
    std::string input_split_heuristic = "most-sensitive-input-radius";
    /// The heuristic that splits the neurons.
    std::string neuron_split_heuristic = "none";
    int64_t num_splits = 2;                      ///< pieces per split
    int64_t num_dimensions = 1;                  ///< input dimensions split per set
    std::string verify_dequeue_type = "front";   ///< "front", "back" (zonotope) or "half-half"
    std::string verify_enqueue_type = "prepend"; ///< or "append"

    /// The largest number of iterations of the verification.
    int64_t max_verif_iter = std::numeric_limits<int64_t>::max();
    double verified_margin = numerics::kVerifiedMargin; ///< float32 net vs float64 bounds
    /// Whether the bounds round outward, every step's rounding counted against "unsat": "on",
    /// "off" or "auto": on for a network on the lean backend alone (slower), off with the reason
    /// in the result's fallbacks where a step has no formula; "on" refuses those.
    std::string outward_rounding = "auto";
    int64_t memory_budget = 0;       ///< bytes per set; 0: 1 GiB
    int64_t batch_memory_budget = 0; ///< bytes per batch of sets; 0: memory_budget
    std::string device;              ///< where the network goes ("cpu", "cuda"); empty: its own
    /// The search dtype, taken as it is or refused. Not set: float32, on the lean backend float64
    /// (it has no float32).
    std::optional<DType> dtype;
    // the bounding "conzonotope" and its names
    std::string refinement_method = "zonotack";        ///< or "naive"
    std::string bab_falsification_method = "zonotack"; ///< or "center", "fgsm"

    /// The number of initial generators.
    double num_init_gens = std::numeric_limits<double>::infinity();

    /// The number of approximation errors that are kept.
    double num_approx_err = std::numeric_limits<double>::infinity();
    std::string approx_error_order = "sensitivity*length";       ///< or "length", "sequential"
    std::string poly_method = "bounds";                          ///< or "singh"
    std::string conzonotope_bounding_method = "fourier-motzkin"; ///< or "dual-iter" (the same)
    int64_t polytope_bound_approx_max_iter = 8;                  ///< Fourier-Motzkin passes
    int64_t refinement_max_iter = 8; ///< propagations of Prop. 2 per set, plus one
    /// A child leaves Prop. 2's passes once its input interval moves by at most this much in a
    /// pass, in the factors' [-1, 1] (0: only an interval that did not move).
    double refinement_min_move = 0;
    /// The number of neurons that are split.
    int64_t num_neuron_splits = 0;
    std::string neuron_split_position = "zero"; ///< or "middle"
    /// The number of ReLU constraints (each ReLU(x) >= 0 and ReLU(x) >= x).
    double num_relu_constraints = 0;
    /// The heuristic that picks the ReLU constraints.
    std::string relu_constraint_heuristic = "most-sensitive-approx-error";
    /// The heuristic that picks the generators of the input.
    std::string input_generator_heuristic = "most-sensitive-input-radius";
    /// The size of the mini-batch.
    int64_t mini_batch_size = 1024;
    /// The heuristics' F-radius gradient through the slopes, offsets and errors of the lines
    /// (exact backpropagation); false holds the slopes.
    bool exact_backprop = true;
    /// "cora": a row's bound of a factor is the row's sum minus its term (fast); "coralean": the
    /// sum of the other terms in the order of the oracle's contractHalfspace (bit-exact on lean).
    std::string fourier_motzkin_order = "cora";
    /// The check also takes CROWN's backward bound over the same relaxation, the better of the two.
    bool backward_bound = false;
    /// The check also takes the dual certificate: per row a Lagrangian bound under the splits'
    /// rows and the three faces of dual_relu_rows crossing ReLUs (beta-CROWN's multipliers).
    bool dual_certificate = false;
    int64_t dual_iterations = 20; ///< projected Adam steps on the multipliers
    double dual_step_size = 0.1;  ///< Adam's step, times the row's largest coefficient
    int64_t dual_relu_rows = 32;  ///< crossing ReLUs whose faces are rows, by their error
    // refinement_method "relu-bab": ReLU splits on the frozen root zonotope (nn_verification.md)
    int64_t relu_bab_dual_steps = 20;    ///< dual steps per node, from its parent's multipliers
    int64_t relu_bab_witnesses = 32;     ///< nodes per depth whose factors are confirm candidates
    int64_t relu_bab_frontier_bytes = 0; ///< the open nodes' bytes at most; 0: 1/4 batch budget
    int64_t relu_bab_memory_budget = 0;  ///< the root set's bytes; 0: 3/4 of the batch budget
    double relu_bab_init_gens = std::numeric_limits<double>::infinity(); ///< the root's at most
    std::string relu_bab_order = "output"; ///< the splits: "output" (|w| at the slot), "error"
    int64_t relu_bab_faces = 64; ///< the next unsplit neurons' triangle faces as rows of a node
    int64_t relu_bab_root_steps = 100;     ///< dual steps of the root's faces
    int64_t relu_bab_farkas_steps = 0;     ///< dual steps of Farkas' certificate per node (0: none)
    int64_t relu_bab_alpha_iterations = 0; ///< the root's slope steps (no patience)
    /// Rounds of CROWN's bounds of the root's layer inputs, intersected with the zonotope's before
    /// its lines (0: the zonotope's bounds alone).
    int64_t relu_bab_crown_rounds = 1;
    /// The number of iterations of the CROWN bound in the ReLU branch and bound.
    int64_t relu_bab_crown_iterations = 20;
    double relu_bab_crown_step = 0.25; ///< Adam's step on those slopes in [0, 1]
    /// The share of the time that the CROWN bound in the ReLU branch and bound gets.
    double relu_bab_crown_time_share = 1.0;
    /// A convolution chain's layer bounds on the window of each neuron's receptive field (the
    /// same bounds as on the whole layers, nn_verification.md, "CROWN's windows").
    bool relu_bab_crown_windows = false;
    // refinement_method "crown-bab": beta-CROWN's ReLU splits (nn_verification.md)
    int64_t crown_bab_steps = 20;       ///< projected Adam steps on a node's slopes and multipliers
    int64_t crown_bab_root_steps = 100; ///< the root's steps
    double crown_bab_alpha_step = 0.1;  ///< Adam's step on the lower slopes in [0, 1]
    double crown_bab_beta_step = 0.05;  ///< Adam's step on the multipliers >= 0
    int64_t crown_bab_batch = 1024;     ///< nodes bounded at once at most (fewer if memory asks)
    /// Look-ahead branching: the children of a node's best crown_bab_fsb neurons by BaBSR's score
    /// are bounded by one pass each, the neuron of the best worse child taken (<= 1: BaBSR's).
    int64_t crown_bab_fsb = 0;
    /// The steps in the search dtype (dtype); false: in float64. Either way each batch's best
    /// slopes and multipliers are evaluated once more in float64, and only those bounds decide.
    bool crown_bab_search = false;
    int64_t crown_bab_memory_budget = 0; ///< the bytes of one batch's passes; 0: half the batch's
    /// The number of witnesses of the CROWN branch and bound.
    int64_t crown_bab_witnesses = 16;
    /// crown-bab: root steps on a product layer's planes per row, McCormick's planes mixed into
    /// the set's line (nn_verification.md, "A product's planes"; 0: the set's line alone).
    int64_t crown_product_steps = 0;
    double crown_product_step = 0.2;      ///< Adam's step on the planes' mix and side in [0, 1]
    double crown_product_start = 1.0;     ///< the mix the steps start at (0: the set's line)
    int64_t crown_product_iterations = 5; ///< the layer bounds' steps per row with the planes
    /// The planes only where a plain round of the root's layer bounds takes at most this share
    /// of the time left (the operands' bounds cost several such rounds).
    double crown_product_max_share = 0.02;
    /// crown-bab on a ReLU net: first the ReLU-split branch and bound on the root's affine form
    /// (one slope per crossing ReLU, nn_verification.md, affine-bab) of each open one-row polytope.
    bool affine_bab = false;
    /// The form's slope per crossing ReLU: "crown", the row's optimized lower slope at the root
    /// where its Lambda is not below 0 (the form's root bound is CROWN's), or "chord".
    std::string affine_bab_slopes = "crown";
    double affine_bab_time_share = 0.5; ///< of the time left, at most, per polytope
    int64_t affine_bab_steps = 0;       ///< then steps by a line search on a node's multipliers
    /// The steps in the search dtype; false: in float64, whose bound decides either way.
    bool affine_bab_search = true;
    int64_t affine_bab_bisections = 8; ///< of a step's line search
    int64_t affine_bab_polyak = 2; ///< steps of Polyak's size toward the margin, from the parent's
    int64_t affine_bab_batch = 16384; ///< nodes bounded at once at most (fewer if memory asks)
    /// The check's rounds of CROWN's bounds of the layer inputs (0: none), as relu-bab's root.
    int64_t check_crown_rounds = 0;
    int64_t check_crown_iterations = 0; ///< their alpha-CROWN steps per row
    /// CROWN's passes take a softmax's upper bound by its exps' log-sum-exp (nn_verification.md),
    /// not by its exp and reciprocal lines (the check, CROWN's layer bounds, relu-bab's root).
    bool crown_softmax_lse = false;
    /// The candidates of a look-ahead neuron split heuristic ("fsb") per set.
    int64_t look_ahead_candidates = 8;
    // the bounding "zonotope-alpha": the conzonotope bounding whose check optimizes the ReLU slopes
    int64_t alpha_iterations = 10; ///< projected Adam steps on the open sets' margins
    double alpha_step_size = 0.3;  ///< Adam's step on the slopes in [0, 1]
    int64_t alpha_patience = 3;    ///< steps without a newly excluded polytope before it stops
    /// "zonotope": the slopes of the zonotope's lines, every later bound moves; "crown": CROWN's
    /// lower slopes per row in the backward pass (alpha-CROWN), the zonotope's bounds held.
    std::string alpha_method = "zonotope";
    /// The open sets whose slopes or multipliers are optimized: their worst polytope's best row is
    /// below 0 by at most this share of the row's width (inf: all).
    double optimize_gap = std::numeric_limits<double>::infinity();
    // the front end's folded properties (cora.nn.verify, nn_verification.md "Fixed inputs")
    double folded_margin = numerics::kFoldedMargin; ///< a folded property's margin at most
    bool folded_bounding = false;    ///< a folded property: cora.nn.verify's FOLDED_BOUNDING
    bool fold_one_group = false;     ///< a property folded in one group is folded as well
    bool parts_second_round = false; ///< the parts left open by their share: once more
    bool folded_rounding = false;    ///< folded_margin plus the bounds' float64 rounding bound
    /// A child of a split neuron remembers its side of zero at a point center only; false: under an
    /// interval center too, its rows raised by the neuron's error radius. Both are sound; a set
    /// beyond a side it holds is dropped as empty.
    bool remember_point_splits_only = true;

    /// Fails with wrong_field_value for an unknown name of a strategy or an option.
    void validate() const;
};


// The presets of the benchmarks -------------------------------------------------------------------

/// The default VNN-COMP options of a benchmark (a year suffix _2024 is dropped): the
/// conzonotope bounding with zonotack, the PGD attack around it.
NnVerifyOptions cora_vnncomp_options(const std::string &category);

/// The VNN-COMP preset: the default options, with Phase 2's bounds chosen on the dev sets
/// (zonotope-alpha, backward_bound, alpha_method by benchmark).
NnVerifyOptions vnncomp_options(const std::string &category);


// The result --------------------------------------------------------------------------------------

/// A method of verify that another one replaced in a run, against the options.
struct NnFallback {
    std::string replaced; ///< the method of the options
    std::string by;       ///< what ran instead
    std::string why;      ///< the reason
    int64_t count = 1;    ///< how often
};

/// The verdict ("sat", "unsat", "unknown"), for sat the counterexample (x, y), and the counts.
struct NnVerifyResult {
    /// The status of the result.
    std::string status;
    /// The input of the counterexample.
    std::vector<double> x;
    /// The output of the counterexample.
    std::vector<double> y;
    /// The statistics of the run.
    std::map<std::string, double> stats;
    std::string note; ///< why the bounding was not used, if it was not
    /// The methods that others replaced in the run (empty: it ran as the options say).
    std::vector<NnFallback> fallbacks;
    /// The registered bounding whose "unsat" this is: nothing checks it. Empty if the library
    /// decided.
    std::string trusted;
};

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
