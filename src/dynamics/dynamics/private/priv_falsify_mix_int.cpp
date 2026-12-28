// priv_falsify_mix_int - falsification of a hybrid automaton through its mixed-integer encoding
//
// The encoding of N equal steps has the states and locations of all runs that jump on the steps.
// Each specification is minimized over it, a set at each time of its window and a formula over
// all times; the run of a negative minimum is simulated and counts if the simulation violates it.
// N starts at 5 and doubles until a violation is found, the least simulated robustness has
// converged, max_time has passed, or N reaches 80.
//
// Syntax:
//           FalsifyResult r = priv_falsify_mix_int(HA, problem, specs, options, start, model);
//
// See also: priv_falsify_mix_int.h

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: hybridDynamics/@hybridAutomaton/falsify.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/dynamics/private/priv_falsify_mix_int.h"
#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/linear_sys/falsify.h"
#include "cora/global/tensor/tolerance.h"
#include "dynamics/linear_sys/falsify/private/priv_falsify.h"
#include "global/priv_milp_builder.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The encoding ------------------------------------------------------------------------------------

/// The most steps of an encoding.
constexpr int64_t kMostSteps = 80;

/// The encoding of N steps and its outputs, the states.
HybridMilp aux_encode(const HybridAutomaton &HA, const FalsifyProblem &p, int64_t start,
                      int64_t N) {
    HybridMilpProblem q;
    for (int64_t i = 0; i <= N; ++i) {
        q.t.push_back(p.t_start + (p.t_final - p.t_start) * double(i) / double(N));
    }
    q.initial_set = p.initial_set;
    q.start_location = start;
    if (p.input_set && HA.locations().front().input_dim() > 0) {
        q.input_set = {*p.input_set};
    }
    if (p.input && HA.locations().front().input_dim() > 0) {
        q.input = {*p.input};
    }
    return HA.dynamics_encoding_milp(q);
}

/// The states of the encoding as outputs of the program's variables.
FalsifyGrid aux_states(const HybridMilp &E, const FalsifyProblem &p, int64_t N) {
    const int64_t n = int64_t(E.states.front().size()), vars = E.program.lp.n;
    FalsifyGrid grid{{}, vars, (p.t_final - p.t_start) / double(N)};
    for (int64_t k = 0; k <= N; ++k) {
        FalsifyMat P(n, vars);
        for (int64_t i = 0; i < n; ++i) {
            P.at(i, E.states[std::size_t(k)][std::size_t(i)]) = 1.0;
        }
        grid.outputs.push_back({p.t_start + double(k) * grid.step, std::move(P),
                                std::vector<double>(std::size_t(n), 0.0)});
    }
    return grid;
}

/// The unknowns (x0, w_0, ..., w_{N-1}) of a point of the encoding.
std::vector<double> aux_unknowns(const HybridMilp &E, const std::vector<double> &x) {
    std::vector<double> z;
    for (const int j : E.states.front()) {
        z.push_back(x[std::size_t(j)]);
    }
    for (const std::vector<int> &w : E.inputs) {
        for (const int j : w) {
            z.push_back(x[std::size_t(j)]);
        }
    }
    return z;
}


// The search --------------------------------------------------------------------------------------

/// The candidates of the encoding of N steps, keeping the best, until one violates.
bool aux_steps_of(const HybridAutomaton &HA, const FalsifyProblem &p,
                  const std::vector<FalsifySpec> &specs, int64_t start, int64_t N,
                  const std::function<FalsifyModel(int64_t)> &model,
                  const std::function<double()> &left, FalsifyCandidate &best) {
    const HybridMilp E = aux_encode(HA, p, start, N);
    const FalsifyGrid grid = aux_states(E, p, N);
    cora::detail::MilpBuilder base = cora::detail::MilpBuilder::from(E.program);
    const FalsifyModel judge = model(N);
    const double eps = numerics::kStepCount * (p.t_final - p.t_start);
    for (const FalsifySpec &spec : specs) {
        for (const FalsifyOutput &o : grid.outputs) {
            // the time that remains bounds the search of this program
            base.max_time = left();
            if (base.max_time <= 0) {
                return false;
            }
            if (o.t < spec.t_lo - eps || o.t > spec.t_hi + eps) {
                continue;
            }
            // a formula reads all times, a set this one
            const FalsifyGrid one =
                spec.formula ? grid : FalsifyGrid{{o}, grid.variables, grid.step};
            const FalsifySolution sol = priv_falsify_least(base, eps, p, one, {spec});
            if (sol.found && (sol.robustness < 0 || !best.found)) {
                FalsifyCandidate c = priv_falsify_candidate(judge, p, aux_unknowns(E, sol.z), N);
                if (c.violates || !best.found || c.robustness < best.robustness) {
                    best = std::move(c);
                }
                if (best.violates) {
                    return true;
                }
            }
            if (spec.formula) {
                break;
            }
        }
    }
    return false;
}

/// The encodings of doubled numbers of steps, until a violation, convergence or a limit.
FalsifyResult aux_refine(const HybridAutomaton &HA, const FalsifyProblem &p,
                         const std::vector<FalsifySpec> &specs, const FalsifyOptions &options,
                         int64_t start, const std::function<FalsifyModel(int64_t)> &model,
                         const std::function<double()> &left) {
    int64_t N = options.n_const_inp.value_or(5);
    FalsifyCandidate best;
    std::vector<double> least;
    while (!aux_steps_of(HA, p, specs, start, N, model, left, best)) {
        if (best.found) {
            least.push_back(best.robustness);
        }
        // the limits of the refinement
        if (options.n_const_inp || left() <= 0 || 2 * N > kMostSteps ||
            priv_check_convergence(least)) {
            break;
        }
        N *= 2;
    }
    return {best.violates, best.robustness, N, best.run};
}

} // namespace


// ===========================================  MAIN  =========================================== //

FalsifyResult priv_falsify_mix_int(const HybridAutomaton &HA, const FalsifyProblem &problem,
                                   const std::vector<FalsifySpec> &specs,
                                   const FalsifyOptions &options, int64_t start,
                                   const std::function<FalsifyModel(int64_t)> &model) {
    // 1. the time limit
    const auto begin = std::chrono::steady_clock::now();
    const auto left = [&] {
        const std::chrono::duration<double> spent = std::chrono::steady_clock::now() - begin;
        return options.max_time - spent.count();
    };
    // 2. the encodings of 5, 10, 20, ... steps
    return aux_refine(HA, problem, specs, options, start, model, left);
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
