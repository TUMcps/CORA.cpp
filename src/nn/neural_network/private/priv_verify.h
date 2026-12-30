// priv_verify - the shared steps of verify's strategies: candidates, heuristics, the registries
//
// The built-in strategies register themselves when a registry is first read (attacks: center,
// pgd, fgsm, zonotack; boundings: zonotope, conzonotope; CORA's ten neuron heuristics; the input
// split heuristics of the zonotope bounding). A candidate point is checked in the search dtype,
// clamped into its case's float32 interval: those in the closed unsafe set, the least loss first
// and at most max_candidates of them, go to the problem's confirm check.
//
// Syntax:
//           priv_register_builtins();
//           bool found = priv_confirm_rows(problem, x, loss, result);
//
// See also: cora/nn/neural_network/verify.h
//
// References:
//    [1] L. Koller, T. Ladner, M. Althoff. "Out of the shadows: exploring a latent space for
//        neural network verification", ICLR 2026 (arXiv:2505.17854).

// Authors:       Claude Opus 5.5
// Written:       21-November-2026
// Last update:   25-December-2026
// Reviewed:      ---

// CORA authors: Lukas Koller, Tobias Ladner
// CORA: nn/@neuralNetwork/verify.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/nn/neural_network/nn_results.h"
#include "cora/nn/neural_network/options/nn_verify_options.h"
#include "cora/nn/neural_network/verify.h"

#include <cstdint>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace cora::nn {

class ZonoNet;
struct ZonoBounds;
struct ZonoPropagation;
struct PrivSplitTable;


// The strategies and the parts of the verifier ----------------------------------------------------

/// Registers the built-in strategies of each file (called once by the registries).
void priv_register_attacks();
void priv_register_heuristics();
void priv_register_zonotack();
void priv_register_naive();

/// The methods of the options that others replaced, by the counts of a run's statistics.
std::vector<NnFallback> priv_fallbacks(const std::map<std::string, double> &stats);

/// The bounding of a name and the input split heuristic of a name (wrong_field_value if unknown).
std::unique_ptr<Bounding> priv_make_bounding(const std::string &name,
                                             const NnVerifyOptions &options);
const InputSplitHeuristic &priv_input_split_heuristic(const std::string &name);

/// Whether the program registered the bounding, not the library.
bool priv_is_own_bounding(const std::string &name);

/// Whether the error is an allocation that failed (CORA's catch of out-of-memory errors).
bool priv_is_oom(const std::exception &error);

/// A point where the verifier may run out of memory: Error::out_of_memory where priv_inject_oom
/// armed `site`, else nothing (one relaxed load while none is armed).
void priv_oom_site(const char *site);

/// The tests' out of memory: the calls of priv_oom_site(site) after the next `skip` throw, `count`
/// of them (0: disarmed).
void priv_inject_oom(const std::string &site, int64_t skip, int64_t count);

/// The rows of x with loss <= 0, the least first and at most max_candidates, through the confirm
/// check; the first that passes goes into result (true).
bool priv_confirm_rows(NnProblem &problem, const Tensor &x, const Tensor &loss,
                       AttackResult &result);

/// The largest rounding error of a row A y - b on the intervals of the problem's cases, in the
/// double precision of verify's bounds; inf where a value may leave the float range.
double priv_rounding_margin(const NnProblem &problem);

/// Whether the search optimizes the slopes of the zonotope's lines, which moves every later bound:
/// a neuron that is off at the usual slopes may cross 0 at others.
bool priv_moving_slopes(const NnVerifyOptions &o);

/// The rounding error of the input of every neuron of the table (U), on interval i of the problem.
Tensor priv_table_rounding(const NnProblem &problem, int64_t i, const ZonoPropagation &out,
                           const ZonoNet &net, const PrivSplitTable &table);

/// The rows of polytopes per chunk of cases at most (NnProblem::case_chunks).
inline constexpr int64_t kCaseChunkRows = 256;

/// The branch and bound of the cases chunk by chunk: sat if one chunk is, unsat if every case of
/// the problem was in an unsat chunk, else unknown.
std::string priv_verify_chunks(NnProblem &problem, const std::vector<std::vector<int64_t>> &chunks,
                               double deadline, std::map<std::string, double> &stats,
                               AttackResult &found);

/// One sign step of size alpha (broadcast to x) against the gradient g: x - alpha sign(g). PGD
/// and FGSM of verify take it, and so does NeuralNetwork::compute_fgsm_attack (alpha < 0 ascends).
Tensor priv_sign_step(const Tensor &x, const Tensor &g, const Tensor &alpha);

/// The candidates x (S, n) of the cases (S), clamped into their search intervals, checked: the
/// least losses of all of them first, at most max_candidates.
bool priv_check_points(NnProblem &problem, const Tensor &x, const Tensor &cases,
                       AttackResult &result);

/// CORA's computeHeuristic: the scores; -inf for a stable neuron (only_unstable) and for a neuron
/// split before (its id in splits (B, s), the layer's ids from first_id; undefined: none).
Tensor priv_compute_heuristic(const std::string &name, const HeuristicInputs &in,
                              const Tensor &splits, int64_t first_id, bool only_unstable);


// The records of the tests ------------------------------------------------------------------------

/// The batches of the bounding "conzonotope", as its check saw them: per batch the centers x,
/// radii r and cases of its sets, the lower bounds (B, P, K) of the polytopes' rows and which
/// polytopes these exclude (B, P); the count of CORA's ReLU rows.
struct ZonotackTrace {
    /// The centers, radii, cases, lower bounds and excluded polytopes of each batch.
    std::vector<Tensor> x, r, cases, lower, excluded;
    /// The heuristics' choices of the last branch and bound, batch by batch.
    NnVerifyChoices choices;
    /// The ReLU rows of the last prepare.
    int64_t relu_rows = 0;
    /// One step on the slopes (zonotope-alpha): the sets of the batch still open (N) and the lower
    /// bounds (N, P, K) of the polytopes' rows.
    struct AlphaStep {
        /// The sets, as indices into the batch.
        std::vector<int64_t> sets;
        /// Their lower bounds.
        Tensor lower;
    };
    /// Per batch the steps on the slopes.
    std::vector<std::vector<AlphaStep>> alpha;
    /// The first check of the root: per box its case, and the lower bounds (1, P, K) of all rows.
    std::vector<int64_t> lean_root_cases;
    std::vector<Tensor> lean_root;
};

/// The tests' record of the batches: every batch of the bounding "conzonotope" goes into trace
/// from here on (nullptr: none).
void priv_trace_zonotack(ZonotackTrace *trace);
/// The record of priv_trace_zonotack.
ZonotackTrace *priv_zonotack_trace();
/// The lower bounds (N, P, K) of a step on the slopes into the last batch of that record.
void priv_record_alpha(const std::vector<int64_t> &sets, const Tensor &lower);
/// The case of a box and the lower bounds (1, P, K) of its first check into that record.
void priv_record_lean_root(const Tensor &box_case, const Tensor &lower);

/// The tests' record of the searches of crown-bab and affine-bab: the numbers at which the steps in
/// the search dtype end go into guides from here on (nullptr: none).
void priv_trace_guides(std::vector<NnVerifyGuide> *guides);
/// The record of priv_trace_guides.
std::vector<NnVerifyGuide> *priv_guide_trace();
/// The bounds of the root's rows, and of a batch of nodes (N, K), into the last search of it.
void priv_record_root(const std::vector<double> &bounds, const std::vector<int64_t> &polytopes);
void priv_record_bounds(const Tensor &bounds);

/// The tests' record of relu-bab's searches: one guide each, from here on (nullptr: none).
void priv_trace_relu_guides(std::vector<NnReluBabGuide> *guides);
/// The record of priv_trace_relu_guides.
std::vector<NnReluBabGuide> *priv_relu_guide_trace();

/// The tests' record of the bounds of the layers' inputs that crown-bab and relu-bab start from:
/// one entry an interval, from here on (nullptr: none).
void priv_trace_layer_bounds(std::vector<NnLayerBounds> *boxes);
/// The bounds in the ReLU layers of out into that record, as a new entry of the case; with cut
/// (after CROWN's rounds) into the last entry: cut's bounds, a layer without any those of out.
void priv_record_layer_bounds(const Tensor &box_case, const ZonoPropagation &out,
                              const ZonoNet &net, const ZonoBounds *cut = nullptr);


// The attacks -------------------------------------------------------------------------------------

/// The polish of the attack "pgd": Adam's floor of the second moment's root, and the best loss
/// within which it starts.
inline const double kPgdAdamFloor = 5.0e7 * machine_eps(), kPgdPolishGate = 5.0e11 * machine_eps();

// With a deadline at infinity and a number of rounds the attack is then a function of its inputs.
/// The deterministic mode of the attacks "pgd" and "fgsm" for the tests: the uniform draws from
/// `draw` (values in [lo, hi]), and per descent each row's last point, best point and best loss.
struct PgdTrace {
    /// The draws of the attack in the order it takes them.
    std::function<void(std::vector<double> &values, double lo, double hi)> draw;
    /// The last points, best points and best losses of each descent.
    std::vector<Tensor> x, best_x, best_loss;
    /// The points each hop starts from (before the jump) and the rows of the problem they are
    /// taken as (their intervals, cases and radii).
    std::vector<Tensor> hop_start, hop_rows;
};

/// The tests' hook of the attacks "pgd" and "fgsm": from here on through trace (nullptr: none).
void priv_trace_pgd(PgdTrace *trace);

/// The rows (..., S) of the indices of the flat positions in `flat` of a (rows, cols) grid.
std::vector<int64_t> priv_rows_of(const std::vector<int64_t> &flat, int64_t cols);

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
