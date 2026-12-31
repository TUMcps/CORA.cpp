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
//             default: the point moved into a case's [lo, hi] has its float64 output in a polytope
//             of that case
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
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Lukas Koller, Tobias Ladner
// CORA: nn/@neuralNetwork/verify.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/nn/neural_network/options/nn_verify_options.h"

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
/// passes it, else nothing. Unset: x, moved into the interval [lo, hi] of a case, has its float64
/// output in a polytope of that case, and the moved point is the counterexample.
using ConfirmFn = std::function<std::optional<std::vector<double>>(const std::vector<double> &x)>;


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

    /// The dtype of the search: the options' or, not set there, the default of the net's backend.
    DType search_dtype() const { return *options_.dtype; }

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

    /// The confirm check of one point; the output if it is a counterexample, which is `confirmed`.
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
    double rounding = 0;             ///< the bounds' rounding error, at most verified_margin
    std::string not_outward;         ///< why "auto" left outward rounding off (else empty)
    int64_t confirm_calls = 0;       ///< confirm calls
    std::vector<double> confirmed;   ///< the last point that passed the confirm check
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

/// Registers an attack under its option name. A name registered again is replaced; a name of the
/// library is refused, here and below. verify checks every counterexample itself.
void register_attack(const std::string &name, AttackFactory factory);

/// Registers a bounding by its name. Its "unsat" is not checked and carries no certificate: the
/// result names the bounding in `trusted`.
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
