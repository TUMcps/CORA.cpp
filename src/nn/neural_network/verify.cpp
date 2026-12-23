// verify - the verdict of a network on a VNN-COMP property: falsification and branch and bound
//
// verify decides whether the network's output can reach an unsafe polytope for an input in an
// interval. Two methods work on it: a falsification method (options.falsification_method: "pgd",
// "fgsm", "center" or "zonotack") that searches for a counterexample, and the branch and bound of
// the bounding method (options.bounding_method: "zonotope", "conzonotope" or "zonotope-alpha"),
// which splits the input intervals until the bounds prove the output safe.
// options.falsification_order sets which comes first. With "attack-first" the attack runs for at
// most attack_time_share of the timeout (at most attack_first_rounds rounds) before the branch and
// bound; with "bound-first" the branch and bound starts at once. In both an open verdict gets the
// attack again until the deadline. A network that the bounding cannot take gets the attack alone,
// and result.note says why. The verdict "sat" needs the confirm check of the counterexample. Out of
// memory ends a step without a verdict, so the verdict stays open.
//
// Syntax:
//           NnVerifyResult r = nn.verify(property, timeout);
//           NnVerifyResult r = nn.verify(property, timeout, vnncomp_options("acasxu"));
//           NnVerifyResult r = nn.verify(property, timeout, vnncomp_options("acasxu"), confirm);
//
// Inputs:
//           nn - the network to verify
//           property - the input intervals and the unsafe polytopes (NnProperty)
//           timeout - seconds of wall time from the call
//           options - the strategies and their options (NnVerifyOptions): the methods and their
//             order, the attack's steps and restarts, the splitting heuristics, the memory budget;
//             optional
//           confirm - the check of a counterexample: it returns the output of the point if the
//             point passes (optional; unset: the network's float64 output must lie in an unsafe
//             polytope)
//
// Outputs:
//           r - r.status is "sat" (a counterexample is found: r.x its input, r.y its output),
//             "unsat" (no input of any interval reaches an unsafe polytope) or "unknown" (the
//             deadline or an error ended the search); r.stats holds the counts, r.note the reason
//             that the bounding was not used
//
// See also: cora/nn/neural_network/verify.h, docs/nn_verification.md
//
// References:
//    [1] L. Koller, T. Ladner, M. Althoff. "Out of the shadows: exploring a latent space for
//        neural network verification", ICLR 2026 (arXiv:2505.17854).

// Authors:       Claude Opus 5.5
// Written:       21-November-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Lukas Koller, Tobias Ladner
// CORA: nn/@neuralNetwork/verify.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/nn/neural_network/verify.h"
#include "cora/global/error.h"
#include "cora/global/progress.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/nn/layer/layer.h"
#include "cora/nn/neural_network/neural_network.h"
#include "cora/nn/neural_network/options/nn_verify_options.h"
#include "global/format.h"
#include "global/tensor/device_memory.h"
#include "nn/neural_network/private/priv_layers.h"
#include "nn/neural_network/private/priv_verify.h"

#include <cmath>
#include <cstdint>
#include <exception>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace cora::nn {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The chunks of cases -----------------------------------------------------------------------------

/// The rows of polytopes per chunk of cases at most (NnProblem::case_chunks).
constexpr int64_t kCaseChunkRows = 256;

/// The branch and bound of the cases chunk by chunk: unsat if every chunk is, sat if one is.
std::string aux_chunks(NnProblem &problem, const std::vector<std::vector<int64_t>> &chunks,
                       double deadline, std::map<std::string, double> &stats, AttackResult &found) {
    const NnVerifyOptions &o = problem.options();
    for (const std::vector<int64_t> &chunk : progress(chunks, "chunks")) {
        check_deadline(deadline);
        NnProblem sub = problem.subproblem(chunk);
        sub.deadline = deadline;
        const std::unique_ptr<Bounding> bounding = priv_make_bounding(o.bounding_method, o);
        if (!bounding->prepare(sub)) {
            return "unknown";
        }
        const std::string status = bounding->branch_and_bound(sub, deadline, stats, found);
        problem.confirm_calls += sub.confirm_calls;
        problem.confirmed = sub.confirmed;
        stats["case_chunks"] += 1;
        if (status != "unsat") {
            return status;
        }
    }
    return "unsat";
}


// The confirm check -------------------------------------------------------------------------------

/// Whether the counterexample passed the confirm check. The built-in strategies return no other;
/// the point of a registered one that did not check it is checked here, and dropped if it fails.
bool aux_confirmed(NnProblem &problem, AttackResult &found) {
    if (found.x.empty()) {
        return false;
    }
    if (found.x == problem.confirmed) {
        return true;
    }
    // a point of another dimension is none
    const int64_t n = problem.net().input_dim();
    if (int64_t(found.x.size()) == n) {
        if (const auto y = problem.confirm(Tensor::like(problem.outer_lo, found.x, {n}))) {
            found.x = problem.confirmed;
            found.y = *y;
            return true;
        }
    }
    found.x.clear();
    found.y.clear();
    return false;
}


// Out of memory -----------------------------------------------------------------------------------

/// Whether error is out of memory: then the device's cache freed and the count of `what` in stats.
bool aux_out_of_memory(const NnProblem &problem, const std::exception &error,
                       std::map<std::string, double> &stats, const char *what) {
    if (!priv_is_oom(error)) {
        return false;
    }
    free_device_cache(problem.A.device_id());
    stats[what] += 1;
    return true;
}


// The order of the strategies ---------------------------------------------------------------------

/// The verdict of the problem within the deadline, for checked inputs.
NnVerifyResult aux_verify(NnProblem &problem, double start, double timeout) {
    const NnVerifyOptions &o = problem.options();
    const double deadline = start + timeout;
    NnVerifyResult result;
    std::unique_ptr<Attack> attack = make_attack(o.falsification_method, o);
    std::unique_ptr<Bounding> bounding = priv_make_bounding(o.bounding_method, o);
    bool can_bound = false;
    // many cases (lindex): chunk by chunk, the first one tells whether the bounding takes the net
    const std::vector<std::vector<int64_t>> chunks = problem.case_chunks(kCaseChunkRows);
    try {
        if (chunks.empty()) {
            can_bound = bounding->prepare(problem);
        } else {
            NnProblem first = problem.subproblem(chunks.front());
            can_bound = bounding->prepare(first);
        }
        if (!can_bound) {
            result.note = bounding->why;
            result.stats["fallback_attack_alone"] += 1;
        }
    } catch (const std::exception &error) {
        // a bound beyond the float range (an exp), or out of memory: the attack alone
        if (!priv_is_out_of_range(error) && !priv_is_oom(error)) {
            std::rethrow_exception(std::current_exception());
        }
        if (!aux_out_of_memory(problem, error, result.stats, "prepare_oom")) {
            result.stats["fallback_out_of_range"] += 1;
        }
        // the note is read by the user of the result: a CORA error without its identifier
        const auto *cora_error = dynamic_cast<const Error *>(&error);
        result.note = cora_error ? std::string(cora_error->message()) : std::string(error.what());
    }
    // the result of a confirmed counterexample, and an attack with its time
    const auto sat = [&](const AttackResult &found) {
        result.status = "sat";
        result.x = found.x;
        result.y = found.y;
        result.stats["checks"] = double(problem.confirm_calls);
        return result;
    };
    const auto run_attack = [&](double until, int64_t rounds) {
        const double t = now_seconds();
        // a step the deadline cuts short finds nothing
        AttackResult found;
        problem.deadline = until;
        try {
            found = attack->run(problem, until, rounds);
            aux_confirmed(problem, found);
        } catch (const std::exception &error) {
            // the deadline, or out of memory: no counterexample from this step
            if (!is_deadline(error) && !priv_is_oom(error)) {
                std::rethrow_exception(std::current_exception());
            }
            if (!aux_out_of_memory(problem, error, result.stats, "attack_oom")) {
                result.stats["attack_cut"] += 1;
            }
            found = AttackResult();
        }
        // its time and steps
        result.stats["attack_seconds"] += now_seconds() - t;
        result.stats["attack_iterations"] += double(found.iterations);
        return found;
    };
    // a long attack first: the bounding's first batch over the root intervals may decide it already
    if (o.root_check_first && o.falsification_order == "attack-first" && can_bound &&
        chunks.empty()) {
        NnVerifyOptions root = o;
        root.max_verif_iter = 1;
        const std::unique_ptr<Bounding> first = priv_make_bounding(root.bounding_method, root);
        AttackResult found;
        problem.deadline = deadline;
        std::string status = "unknown";
        try {
            if (first->prepare(problem)) {
                status = first->branch_and_bound(problem, deadline, result.stats, found);
            }
            if (status == "sat" && !aux_confirmed(problem, found)) {
                status = "unknown";
            }
        } catch (const std::exception &error) {
            // the deadline, a bound beyond the float range or out of memory: the attack goes on
            if (!is_deadline(error) && !priv_is_out_of_range(error) && !priv_is_oom(error)) {
                std::rethrow_exception(std::current_exception());
            }
            aux_out_of_memory(problem, error, result.stats, "root_check_oom");
            status = "unknown";
        }
        if (status == "sat") {
            return sat(found);
        }
        if (status == "unsat") {
            result.status = "unsat";
            result.stats["checks"] = double(problem.confirm_calls);
            return result;
        }
    }
    // the attack first, within its share of the time
    if (o.falsification_order == "attack-first") {
        const AttackResult found =
            can_bound ? run_attack(start + o.attack_time_share * timeout, o.attack_first_rounds)
                      : run_attack(deadline, -1);
        if (!found.x.empty()) {
            return sat(found);
        }
    }
    // the branch and bound, then the attack in the time that is left
    if (can_bound) {
        // a deadline part-way through leaves the verdict open
        const double t = now_seconds();
        AttackResult found;
        problem.deadline = deadline;
        std::string status = "unknown";
        try {
            if (chunks.empty()) {
                status = bounding->branch_and_bound(problem, deadline, result.stats, found);
            } else {
                status = aux_chunks(problem, chunks, deadline, result.stats, found);
            }
            // no counterexample without the check
            if (status == "sat" && !aux_confirmed(problem, found)) {
                status = "unknown";
            }
        } catch (const std::exception &error) {
            // the deadline, a bound beyond the float range or out of memory: the verdict stays open
            if (!is_deadline(error) && !priv_is_out_of_range(error) && !priv_is_oom(error)) {
                std::rethrow_exception(std::current_exception());
            }
            if (!aux_out_of_memory(problem, error, result.stats, "bab_oom")) {
                result.stats[is_deadline(error) ? "bab_cut" : "bab_out_of_range"] += 1;
            }
            status = "unknown";
        }
        result.stats["bab_seconds"] = now_seconds() - t;
        if (status == "sat") {
            return sat(found);
        }
        if (status == "unsat") {
            result.status = "unsat";
            result.stats["checks"] = double(problem.confirm_calls);
            return result;
        }
    }
    // the attack in the time that is left
    const AttackResult found = run_attack(deadline, -1);
    if (!found.x.empty()) {
        return sat(found);
    }
    result.status = "unknown";
    result.stats["checks"] = double(problem.confirm_calls);
    return result;
}

/// The input checks of verify: the activations the verifier knows, the shapes of the property and
/// the timeout; n_in and n_out are the input and output dimensions of the network.
void aux_check_inputs(const std::vector<Activation> &activations, const NnProperty &property,
                      double timeout, int64_t n_in, int64_t n_out) {
    // the activations of this port's layers beyond VNN-COMP's: sets and points only
    for (const Activation a : activations) {
        if (!(a != Activation::softplus && a != Activation::root &&
              a != Activation::inv_sqrt_root && a != Activation::group_sort)) {
            CORA_FAIL(Error::not_supported,
                      std::string("softplus, root, inv_sqrt_root and group_sort "
                                  "layers are not in the verifier's activations"));
        }
    }

    // the intervals have the input dimension, the polytopes the output dimension
    if (!(property.lo.ndim() == 2 && property.lo.shape() == property.hi.shape() &&
          property.lo.shape()[1] == n_in && property.lo.shape()[0] > 0)) {
        CORA_FAIL(Error::dimension_mismatch, "the intervals must be (C, " + std::to_string(n_in) +
                                                 "), got " + shape_text(property.lo.shape()) +
                                                 " and " + shape_text(property.hi.shape()));
    }

    if (!(property.A.ndim() == 3 && property.A.shape()[2] == n_out && property.b.ndim() == 2 &&
          property.b.shape()[0] == property.A.shape()[0] &&
          property.b.shape()[1] == property.A.shape()[1] &&
          int64_t(property.poly_case.size()) == property.A.shape()[0])) {
        CORA_FAIL(Error::dimension_mismatch,
                  "the polytopes must be A (P, K, " + std::to_string(n_out) +
                      ") and b (P, K) with a case each, got " + shape_text(property.A.shape()) +
                      " and " + shape_text(property.b.shape()));
    }

    // every polytope belongs to a case, and the timeout is a duration
    const int64_t C = property.lo.shape()[0];

    for (const int64_t k : property.poly_case) {
        if (!(k >= 0 && k < C)) {
            CORA_FAIL(Error::wrong_value, "a polytope of the case " + std::to_string(k) + " of " +
                                              std::to_string(C) + " cases");
        }
    }

    if (!(timeout >= 0 && !std::isnan(timeout))) {
        CORA_FAIL(Error::wrong_value, std::string("the timeout must not be negative"));
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

// The entry ---------------------------------------------------------------------------------------

NnVerifyResult NeuralNetwork::verify(const NnProperty &property, double timeout,
                                     const NnVerifyOptions &options,
                                     const ConfirmFn &confirm) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(pairs_.activations, property, timeout, input_dim(), output_dim());
    }

    // 1. the start time
    const double start = now_seconds();

    // 2. validate the options
    options.validate();
    // 3. the problem
    NnProblem problem(*this, property, options, confirm);
    // 4. the verification
    NnVerifyResult result = aux_verify(problem, start, timeout);
    // 5. what the options asked for and another method replaced
    result.fallbacks = priv_fallbacks(result.stats);
    return result;
}

} // namespace cora::nn

// ---------------------------------------  END OF CODE  ---------------------------------------- //
