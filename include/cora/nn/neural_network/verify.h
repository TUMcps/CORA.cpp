// verify - the options, the property, the result and the strategies of NeuralNetwork::verify
//
// A VNN-COMP instance is a network and a property: per case an input interval and an unsafe union
// of polytopes A y <= b. verify answers "sat" (a counterexample the confirm check accepts), "unsat"
// (every interval verified) or "unknown" (the deadline). It runs a falsification method and a
// bounding method in the order of falsification_order; every strategy is chosen by name from a
// registry (the options of NnVerifyOptions), and a program may register its own: an Attack, a
// Bounding (its own branch and bound), a neuron heuristic (a score per neuron) or an input split
// heuristic. The search runs in NnVerifyOptions::dtype (float32) inside the float32 intervals, the
// bounds in float64 over the outer intervals; an interval is verified when, for every polytope of
// its case, some row's lower bound exceeds verified_margin. One set fits memory_budget (bytes:
// fewer error slots and input generators otherwise), and a batch of sets batch_memory_budget.
//
// Syntax:
//           NnVerifyResult r = nn.verify(property, timeout);
//           NnVerifyResult r = nn.verify(property, timeout, options);
//           NnVerifyResult r = nn.verify(property, timeout, options, confirm);
//           NnVerifyOptions options = vnncomp_options(category);
//           register_attack(name, factory);
//           register_bounding(name, factory);
//           register_heuristic(name, heuristic);
//           register_input_split_heuristic(name, heuristic);
//
// Inputs:
//           nn - the network to verify
//           property - the cases of the property: per case an input interval and the unsafe
//             polytopes
//           timeout - the time budget in seconds
//           options - the strategies and parameters, default NnVerifyOptions()
//           confirm - the check that accepts a counterexample, x (in) to its output (out) or none;
//             default: the float64 output check
//           category - the VNN-COMP benchmark, e.g. "acasxu_2023" (a year suffix is dropped)
//           name - the name under which the strategy is registered
//           factory - makes the attack or the bounding of a problem
//           heuristic - scores the neurons, or splits the input
//
// Outputs:
//           r - the status "sat" (with the counterexample x and its output y), "unsat" or
//             "unknown", and the statistics of the run
//           options - the VNN-COMP preset of the benchmark
//
// See also: cora/nn/neural_network/neural_network.h, docs/nn_verification.md
//
// References:
//    [1] L. Koller, T. Ladner, M. Althoff. "Out of the shadows: exploring a latent space for
//        neural network verification", ICLR 2026 (arXiv:2505.17854).

// Authors:       Claude Opus 5.5
// Written:       21-November-2026
// Last update:   23-November-2026
// Reviewed:      ---

// CORA authors: Lukas Koller, Tobias Ladner
// CORA: nn/@neuralNetwork/verify.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"

#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace cora::nn {

class NeuralNetwork;


// The property ------------------------------------------------------------------------------------

/// The property of an instance, its polytopes stacked: case k has the input interval [lo_k, hi_k],
/// and polytope p (of case poly_case[p]) is the unsafe set A_p y <= b_p; a padding row is 0 <=
/// +inf.
struct NnProperty {
    Tensor lo, hi;                  ///< (C, n), float64
    std::vector<int64_t> poly_case; ///< (P)
    Tensor A, b;                    ///< (P, K, m) and (P, K), float64
};

/// The check of a counterexample: its output if the point x (a float32 input as float64 values)
/// passes it, else nothing. Unset: the network's float64 output lies in a polytope of a case.
using ConfirmFn = std::function<std::optional<std::vector<double>>(const std::vector<double> &x)>;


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
    int64_t memory_budget = 0;                          ///< bytes per set; 0: 1 GiB
    int64_t batch_memory_budget = 0; ///< bytes per batch of sets; 0: memory_budget
    std::string device;              ///< where the network goes ("cpu", "cuda"); empty: its own
    /// The search dtype, an option of verify.
    // NOLINTNEXTLINE(backend): the search dtype is an option of verify
    DType dtype = DType::float32;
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
    /// The number of ReLU constraints.
    double num_relu_constraints = 0;
    /// The heuristic that picks the ReLU constraints.
    std::string relu_constraint_heuristic = "most-sensitive-approx-error";
    /// The faces of a ReLU row: "cora" (ReLU(x) >= 0, >= x) or "triangle" (also <= its chord).
    std::string relu_constraint_faces = "cora";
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
    /// The steps in the search dtype (dtype), each batch's best slopes and multipliers evaluated
    /// once more in float64 (only those bounds decide); false: every step in float64.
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
    bool affine_bab_search = true;      ///< the steps in the search dtype, float64 decides
    int64_t affine_bab_bisections = 8;  ///< of a step's line search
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
    // the repairs of unsound steps (docs/nn_verification.md), on by default
    bool project_stale_factors = true; ///< the split rows keep the input factors after one pass
    bool drop_dummy_duplicates = true; ///< a dummy split drops its duplicate child only
    bool remember_point_splits_only = true; ///< a split bound is remembered at a point center only

    /// Fails with wrong_field_value for an unknown name of a strategy or an option.
    void validate() const;
};

// Defaults of VNN-COMP ----------------------------------------------------------------------------

/// The default VNN-COMP options of a benchmark (a year suffix _2024 is dropped): the
/// conzonotope bounding with zonotack, the PGD attack around it.
NnVerifyOptions cora_vnncomp_options(const std::string &category);

/// The VNN-COMP preset: the default options, with Phase 2's bounds chosen on the dev sets
/// (zonotope-alpha, backward_bound, alpha_method by benchmark).
NnVerifyOptions vnncomp_options(const std::string &category);


// The result --------------------------------------------------------------------------------------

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
};


// The problem -------------------------------------------------------------------------------------

/// An instance prepared once for the strategies: the network in the search dtype and in float64,
/// the intervals (float32 inside the property's, float64 around them) and the polytopes as tensors.
class NnProblem {
  public:
    /// The problem of a network, a property and the options.
    NnProblem(const NeuralNetwork &net, const NnProperty &property, const NnVerifyOptions &options,
              ConfirmFn confirm);

    /// The network in double precision.
    const NeuralNetwork &net() const { return *net_; }

    /// The network in the precision of the search.
    const NeuralNetwork &search_net() const { return *net32_; }

    /// The options of the verification.
    const NnVerifyOptions &options() const { return options_; }

    /// The property to verify.
    const NnProperty &property() const { return property_; }

    /// The number of intervals of the problem.
    int64_t num_boxes() const { return lo.shape()[0]; }

    /// Per row of y (S, m): the least over the polytopes of its case (case (S)) of the largest row
    /// A_k y - b_k; at most 0 inside the unsafe set.
    Tensor loss(const Tensor &y, const Tensor &cases) const;

    /// The gradient at x (S, n) of the attack's objective: per polytope the violated rows' excess
    /// plus a tenth of the worst row, of the case's best polytope or the sample's target (S, 1);
    /// loss gets loss() at x; a sign's gradient is 1 on |z| <= sign_window.
    Tensor objective_gradient(const Tensor &x, const Tensor &cases, Tensor *loss = nullptr,
                              const Tensor *targets = nullptr, double sign_window = 1.0) const;

    /// The confirm check of one point; the output if it is a counterexample.
    std::optional<std::vector<double>> confirm(const Tensor &x);

    /// How many points of the search fit into the memory budget.
    int64_t attack_batch() const;

    /// Many cases of few polytopes each (nn4sys' lindex): the cases in chunks of at most max_rows
    /// rows of polytopes, in order; none when all the rows are at most max_rows.
    std::vector<std::vector<int64_t>> case_chunks(int64_t max_rows) const;

    /// The problem of some cases only: their intervals and polytopes, the same networks and check.
    NnProblem subproblem(const std::vector<int64_t> &cases) const;

    /// The search intervals (float32 inside the property's) and the outer float64 ones (C, n).
    Tensor lo, hi, outer_lo, outer_hi;
    Tensor box_case;    ///< (C): 0, 1, ..., the case of each interval, float64
    Tensor search_case; ///< the same in the search dtype
    Tensor A, b;        ///< the polytopes in float64
    Tensor poly_case;   ///< (P), float64
    /// The memory budget of the verification.
    int64_t memory_budget = 0;
    int64_t batch_memory_budget = 0; ///< the intervals of one batch (options, else memory_budget)
    int64_t confirm_calls = 0;       ///< confirm calls
    /// The deadline of the step that runs (verify sets it): objective_gradient and the bounding's
    /// passes check it once per layer (check_deadline).
    double deadline = std::numeric_limits<double>::infinity();

  private:
    std::shared_ptr<const NeuralNetwork> net_, net32_;
    NnProperty property_;
    NnVerifyOptions options_;
    ConfirmFn confirm_;
    Tensor A32_, b32_, poly_case32_;
    /// Many cases of few polytopes each (nn4sys' lindex: thousands of intervals): each row's
    /// margins over its own case's polytopes only, not over all of them (memory S P K otherwise).
    bool per_case_ = false;
    std::vector<std::vector<int64_t>> case_polys_; ///< the polytopes of each case
    int64_t max_polys_ = 0;                        ///< the most polytopes of a case
    struct CaseMargins {
        Tensor margin;             ///< (S, Q, K): the rows of the case's polytopes, Q = max_polys_
        std::vector<int64_t> poly; ///< (S Q): the polytope of each slot (0 for a padding slot)
        Tensor valid;              ///< (S, Q): 1 for a polytope of the case, 0 for a padding slot
    };
    CaseMargins aux_case_margins(const Tensor &y, const Tensor &cases) const;
    /// The property's values on the host, for subproblem (filled once).
    struct HostProperty {
        std::vector<double> lo, hi, A, b;
    };
    mutable std::shared_ptr<const HostProperty> host_;
    /// The problem of the property with the parent's networks, options and check (subproblem).
    NnProblem(const NnProblem &parent, const NnProperty &property);
    /// The intervals and the polytopes as tensors (the constructor and subproblem).
    void aux_set_property(const NnProperty &property);
};


// The strategies ----------------------------------------------------------------------------------

/// What an attack found: x and y (empty if nothing) and the effort.
struct AttackResult {
    /// The input of the best candidate.
    std::vector<double> x;
    /// The output of the best candidate.
    std::vector<double> y;
    /// The number of iterations.
    int64_t iterations = 0;
    /// The number of evaluations of the network.
    int64_t evaluations = 0;
    /// The number of candidates.
    int64_t candidates = 0;
};


// Attacks -----------------------------------------------------------------------------------------

/// A falsification method: run searches until now_seconds() reaches the deadline, or for `rounds`
/// rounds of restarts (negative: no limit) where the method has rounds.
class Attack {
  public:
    /// Deletes an attack through a pointer to the base.
    virtual ~Attack() = default;

    /// Runs the attack on a problem until the deadline.
    virtual AttackResult run(NnProblem &problem, double deadline, int64_t rounds) = 0;
};

/// A bounding method with its own branch and bound: prepare once (false: it cannot bound this
/// network, with the reason in why), then the verdict "unsat", "sat" (found) or "unknown".
class Bounding {
  public:
    /// Deletes a bounding through a pointer to the base.
    virtual ~Bounding() = default;

    /// Prepares the bounding for a problem.
    virtual bool prepare(NnProblem &problem) = 0;

    /// The branch and bound of the bounding on a problem, until the deadline.
    virtual std::string branch_and_bound(NnProblem &problem, double deadline,
                                         std::map<std::string, double> &stats,
                                         AttackResult &found) = 0;
    /// Why the bounding stopped.
    std::string why;
};

/// The inputs of a neuron heuristic per entry (B, n): the bounds, the approximation errors, the
/// sensitivity and the gradient of the output's F-radius (undefined when not needed).
struct HeuristicInputs {
    /// The lower bounds of the input.
    Tensor l;
    /// The upper bounds of the input.
    Tensor u;
    /// The approximation errors.
    Tensor er;
    /// The sensitivities.
    Tensor sens;
    /// The gradients.
    Tensor grad;
};

/// A neuron heuristic: the score of every entry; `sens` and `grad` say
/// what it reads.
struct Heuristic {
    /// The score of a candidate split.
    std::function<Tensor(const HeuristicInputs &)> score;
    /// Whether the heuristic needs the sensitivities.
    bool sens = false;
    /// Whether the heuristic needs the gradients.
    bool grad = false;
    /// As a neuron split heuristic: the score filters look_ahead_candidates neurons, and the one
    /// whose two children have the best backward bound is split (FSB, filtered smart branching).
    bool look_ahead = false;
};

/// An input split heuristic of the zonotope bounding: the dimension to split per interval (B, n).
using InputSplitHeuristic = std::function<std::vector<int64_t>(
    NnProblem &, const Tensor &lo, const Tensor &hi, const Tensor &cases)>;

/// A function that makes an attack from the options.
using AttackFactory = std::function<std::unique_ptr<Attack>(const NnVerifyOptions &)>;

/// A function that makes a bounding from the options.
using BoundingFactory = std::function<std::unique_ptr<Bounding>(const NnVerifyOptions &)>;

/// Registers a strategy under its option name (a name registered again is replaced).
void register_attack(const std::string &name, AttackFactory factory);

/// Registers a bounding by its name.
void register_bounding(const std::string &name, BoundingFactory factory);

/// Registers a heuristic by its name.
void register_heuristic(const std::string &name, Heuristic heuristic);

/// Registers an input split heuristic by its name.
void register_input_split_heuristic(const std::string &name, InputSplitHeuristic heuristic);

/// The registered names of each kind, sorted.
std::vector<std::string> attack_names();

/// The names of the bounding methods.
std::vector<std::string> bounding_names();

/// The names of the heuristics.
std::vector<std::string> heuristic_names();

/// The names of the input split heuristics.
std::vector<std::string> input_split_heuristic_names();

/// The attack of a name, the heuristic of a name; unknown names fail with wrong_field_value.
std::unique_ptr<Attack> make_attack(const std::string &name, const NnVerifyOptions &options);

/// The heuristic of a name.
const Heuristic &heuristic(const std::string &name);

/// The seconds of a steady clock, the time base of the deadlines.
double now_seconds();

/// Raises Error::deadline ("verify: the deadline passed") once now_seconds() reaches the
/// deadline: one clock read, cheap enough for once per layer of a pass. verify then answers with
/// what it has, "unknown" if nothing is decided.
void check_deadline(double deadline);

/// Whether the error is check_deadline's.
bool is_deadline(const std::exception &error);

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
