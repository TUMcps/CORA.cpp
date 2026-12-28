// dynamics_encoding_milp - the runs of a hybrid automaton at given times as mixed-integer rows
//
// At each time t_i the program holds the state x(i) before a jump, the state after it, one binary
// per location and one per transition. A transition is taken at t_i if and only if the run was in
// its source and x(i) lies in its guard (one of them, if several hold); the reset maps x(i) to
// the state after. A reset with inputs, x+ = A x + B u + c, takes the input u (nominal plus
// deviation) of the step that starts at t_i, at the last time that of the last step: simulate
// holds the input of the step in which it jumps. That state lies in the invariant of the location
// and moves with the exact discretization of its dynamics to x(i + 1). So jumps happen on the times
// only: a guard crossed between them is not seen. The choice of the location is the convex hull of
// the locations: the state after and the input are sums of one copy per location, scaled by its
// binary. A guard that is missed is missed by at least guard_gap in one of its rows. Self and
// duplicate transitions need no extra locations.
//
// Syntax:
//           HybridMilp E = HA.dynamics_encoding_milp(problem);
//           HybridMilp E = HA.dynamics_encoding_milp(problem, options);
//
// Inputs:
//           problem - the times, the initial set and location, the input sets and nominal inputs
//           options - the bound of the states and the gap of a missed guard; optional, default:
//             HybridMilpOptions{}
//
// Outputs:
//           E - the program (cost zero) and the variables of the states, the deviations of the
//             inputs and the locations
//
// See also: simulate, milinprog
//
// References:
//    [1] A. Bemporad, M. Morari, "Control of systems integrating logic, dynamics, and
//        constraints", Automatica 35, 1999

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper
// CORA: hybridDynamics/@hybridAutomaton/dynamicsEncodingMILP.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/hybrid_automaton.h"
#include "cora/dynamics/hybrid_automaton/linear_reset/linear_reset.h"
#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/hybrid_automaton/region.h"
#include "cora/dynamics/hybrid_automaton/transition/transition.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "dynamics/dynamics/private/priv_contain_set.h"
#include "dynamics/linear_sys/falsify/private/priv_falsify.h"
#include "global/priv_milp_builder.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

using namespace cora::sets;

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
using cora::detail::MilpBuilder;
using cora::detail::MilpTerms;


// The automaton as numbers ------------------------------------------------------------------------

/// A guard row a x <= b, with the least value of a x - b over the bounded states.
struct GuardRow {
    std::vector<double> a;
    double b = 0;
};

/// A transition: its ends, its guard rows and, if it is no identity, its reset x+ = H x + G u + g.
struct Jump {
    int source = 0, target = 0;
    std::vector<GuardRow> guard;
    std::vector<double> H, G, g; ///< G (n, q), empty for a reset without inputs
};

/// The sizes, flows, invariants and transitions of the automaton.
struct Automaton {
    int n = 0, q = 0, p = 0;
    std::vector<const LinearSys *> flows;
    std::vector<Set> invariants;
    std::vector<Jump> jumps;
};


// The guards and resets ---------------------------------------------------------------------------

/// The rows a x <= b of a guard, an equality as two.
std::vector<GuardRow> aux_guard_rows(const Polytope &P) {
    const Polytope::Constraints C = P.constraints();
    std::vector<GuardRow> out;
    const auto rows = [&](const Tensor &A, const Tensor &b, bool equality) {
        if (A.numel() == 0) {
            return;
        }
        const std::vector<double> a = A.data(), bb = b.data();
        const std::ptrdiff_t d = A.shape().back();
        for (std::size_t k = 0; k < bb.size(); ++k) {
            GuardRow row{{a.begin() + std::ptrdiff_t(k) * d, a.begin() + std::ptrdiff_t(k + 1) * d},
                         bb[k]};
            out.push_back(row);
            if (equality) {
                for (double &v : row.a) {
                    v = -v;
                }
                row.b = -row.b;
                out.push_back(row);
            }
        }
    };
    rows(C.Ae, C.be, true);
    rows(C.A, C.b, false);
    return out;
}

/// The matrix B of a reset, empty if it has none or it is zero; its columns must be the q inputs.
std::vector<double> aux_reset_inputs(const LinearReset &r, int q) {
    std::vector<double> B = r.B() ? r.B()->data() : std::vector<double>();
    if (std::ranges::all_of(B, [](double v) { return v == 0; })) {
        return {};
    }
    if (int(r.input_dim()) != q) {
        CORA_FAIL(Error::not_supported,
                  std::string("the inputs of a reset must be those of the locations"));
    }
    return B;
}

/// The linear reset of a transition; empty H, G and g for the identity.
void aux_reset(const Reset &reset, int n, int q, Jump &jump) {
    const LinearReset *r = std::get_if<LinearReset>(&reset);
    if (!r) {
        CORA_FAIL(Error::not_supported, std::string("the encoding takes linear resets"));
    }
    if (r->pre_state_dim() != n || r->post_state_dim() != n) {
        CORA_FAIL(Error::not_supported,
                  std::string("the encoding takes resets that keep the dimension"));
    }
    const std::vector<double> H = r->A().data();
    const std::vector<double> g =
        r->c() ? r->c()->data() : std::vector<double>(std::size_t(n), 0.0);
    jump.G = aux_reset_inputs(*r, q);
    bool identity = jump.G.empty();
    for (int i = 0; i < n; ++i) {
        identity = identity && std::abs(g[std::size_t(i)]) <= machine_eps();
        for (int j = 0; j < n; ++j) {
            identity = identity && std::abs(H[std::size_t(i) * n + std::size_t(j)] -
                                            double(i == j)) <= machine_eps();
        }
    }
    if (!identity) {
        jump.H = H;
        jump.g = g;
    }
}

/// The automaton with linear flows, polytopes and linear resets; anything else is refused.
Automaton aux_automaton(const HybridAutomaton &HA) {
    Automaton M;
    M.n = int(HA.dim());
    M.q = int(HA.locations().front().input_dim());
    M.p = int(HA.locations().size());
    for (const Location &loc : HA.locations()) {
        const LinearSys *sys = std::get_if<LinearSys>(&loc.flow());
        if (!sys) {
            CORA_FAIL(Error::not_supported,
                      std::string("the encoding takes locations with linear dynamics"));
        }
        if (int(loc.input_dim()) != M.q) {
            CORA_FAIL(Error::not_supported,
                      std::string("the locations must have the same number of inputs"));
        }
        M.flows.push_back(sys);
        M.invariants.emplace_back(region_polytope(loc.invariant()));
        // its transitions
        for (const Transition &t : loc.transitions()) {
            Jump jump{int(M.flows.size()) - 1, int(t.target()), {}, {}, {}, {}};
            jump.guard = aux_guard_rows(region_polytope(t.guard()));
            aux_reset(t.reset(), M.n, M.q, jump);
            M.jumps.push_back(std::move(jump));
        }
    }
    return M;
}


// The inputs --------------------------------------------------------------------------------------

/// The entry of a list that is empty, one for all locations or one per location.
template <class T>
const T *aux_of(const std::vector<T> &list, int j) {
    return list.empty() ? nullptr : &list[list.size() == 1 ? 0 : std::size_t(j)];
}

/// The nominal input of location j: K rows of q entries, one for each of K equal pieces.
std::vector<double> aux_nominal(const HybridMilpProblem &P, int j, int q) {
    const Tensor *u = aux_of(P.input, j);
    return u ? u->data() : std::vector<double>(std::size_t(q), 0.0);
}

/// One step: x+ = A x + B w + c, w the constant deviation of the input.
struct Step {
    std::vector<double> A, B, c;
};

/// The step of location j from a to b, with the pieces of its nominal input in between.
Step aux_step(const Automaton &M, const HybridMilpProblem &P, int j, double a, double b) {
    const int n = M.n, q = M.q;
    const std::vector<double> u = aux_nominal(P, j, q);
    const int K = q > 0 ? int(u.size()) / q : 1;
    const double t0 = P.t.front(), T = P.t.back() - t0;
    std::vector<double> cuts{a, b};
    for (int k = 1; k < K; ++k) {
        const double s = t0 + T * k / K;
        if (s > a + numerics::kStepCount * T && s < b - numerics::kStepCount * T) {
            cuts.push_back(s);
        }
    }
    std::ranges::sort(cuts);
    Step out{std::vector<double>(std::size_t(n * n), 0.0),
             std::vector<double>(std::size_t(n * q), 0.0),
             std::vector<double>(std::size_t(n), 0.0)};
    for (int i = 0; i < n; ++i) {
        out.A[std::size_t(i) * n + std::size_t(i)] = 1.0;
    }
    // the pieces one after the other
    for (std::size_t s = 0; s + 1 < cuts.size(); ++s) {
        const FalsifyDiscrete D =
            priv_falsify_discretize(*M.flows[std::size_t(j)], cuts[s + 1] - cuts[s]);
        const double mid = 0.5 * (cuts[s] + cuts[s + 1]);
        const int piece = std::clamp(int((mid - t0) / T * K), 0, K - 1);
        Step next{std::vector<double>(out.A.size(), 0.0), D.Bd.a, D.cd};
        next.B.resize(out.B.size(), 0.0);
        next.c.resize(std::size_t(n), 0.0);
        // the step so far, carried through this piece
        for (int i = 0; i < n; ++i) {
            for (int k = 0; k < q; ++k) {
                next.c[std::size_t(i)] +=
                    D.Bd.at(i, k) * u[std::size_t(piece) * q + std::size_t(k)];
            }
            for (int l = 0; l < n; ++l) {
                const double v = D.Ad.at(i, l);
                for (int k = 0; k < n; ++k) {
                    next.A[std::size_t(i) * n + std::size_t(k)] +=
                        v * out.A[std::size_t(l) * n + std::size_t(k)];
                }
                for (int k = 0; k < q; ++k) {
                    next.B[std::size_t(i) * q + std::size_t(k)] +=
                        v * out.B[std::size_t(l) * q + std::size_t(k)];
                }
                next.c[std::size_t(i)] += v * out.c[std::size_t(l)];
            }
        }
        out = std::move(next);
    }
    return out;
}


// The checks --------------------------------------------------------------------------------------

/// Raises if the problem or the options do not fit the automaton.
void aux_check_inputs(const HybridAutomaton &HA, const HybridMilpProblem &P,
                      const HybridMilpOptions &o) {
    const int64_t n = HA.dim(), p = int64_t(HA.locations().size());
    const int64_t q = HA.locations().front().input_dim();
    if (P.t.size() < 2 || !std::ranges::is_sorted(P.t, std::less_equal<>()) ||
        !std::isfinite(P.t.front()) || !std::isfinite(P.t.back())) {
        CORA_FAIL(Error::wrong_value, std::string("give at least two increasing times"));
    }
    if (!P.initial_set || (*P.initial_set)->dim() != n) {
        CORA_FAIL(Error::wrong_value,
                  "the problem needs an initial set of dimension " + std::to_string(n));
    }
    if (P.start_location < 0 || P.start_location >= p) {
        CORA_FAIL(Error::wrong_value, std::string("start_location is not a location"));
    }
    const auto per_location = [p](std::size_t size) { return size <= 1 || size == std::size_t(p); };
    if (!per_location(P.input_set.size()) || !per_location(P.input.size())) {
        CORA_FAIL(Error::wrong_value,
                  std::string("give input sets and inputs: none, one, or one per location"));
    }
    // the sizes of the inputs
    for (const Set &U : P.input_set) {
        if (U->dim() != q) {
            CORA_FAIL(Error::dimension_mismatch,
                      "an input set must have " + std::to_string(q) + " dimensions");
        }
    }
    for (const Tensor &u : P.input) {
        if (u.numel() == 0 || u.shape().back() != q || u.ndim() > 2) {
            CORA_FAIL(Error::dimension_mismatch, "a nominal input must be (" + std::to_string(q) +
                                                     ") or (K, " + std::to_string(q) + ")");
        }
    }
    if (!(o.state_bound > 0 && std::isfinite(o.state_bound) && o.guard_gap > 0)) {
        CORA_FAIL(Error::wrong_value,
                  std::string("state_bound and guard_gap must be positive and finite"));
    }
}


// The encoding ------------------------------------------------------------------------------------

/// The variables of a run and the parts of one time step.
struct Encoder {
    const Automaton &M;
    const HybridMilpProblem &P;
    const HybridMilpOptions &o;
    MilpBuilder B;
    HybridMilp out;
    std::vector<int> mu;                  ///< the transitions taken at the current time
    std::vector<std::vector<int>> copies; ///< per location the copy of the state after
    std::vector<int> applied;             ///< the input of the last step begun, for the resets

    /// n new variables; no bounds, so that the solver's tolerances stay at the states' size.
    std::vector<int> state() {
        std::vector<int> v;
        v.reserve(std::size_t(M.n));
        for (int i = 0; i < M.n; ++i) {
            v.push_back(B.add());
        }
        return v;
    }

    /// y = x z for a binary z and a bounded x, the big-M rows of [1, (5b)].
    void product(int y, int x, int z) {
        const double X = o.state_bound;
        B.row({{y, 1.0}, {z, -X}}, 0.0);
        B.row({{y, -1.0}, {z, -X}}, 0.0);
        B.row({{y, 1.0}, {x, -1.0}, {z, X}}, X);
        B.row({{y, -1.0}, {x, 1.0}, {z, X}}, X);
    }

    /// A binary that is 1 if the guard row a x <= b holds and 0 if it is missed by the gap.
    int holds(const GuardRow &row, const std::vector<int> &x) {
        const int l = B.binary();
        double M_row = std::abs(row.b) + o.guard_gap;
        MilpTerms upper, lower;
        for (std::size_t i = 0; i < x.size(); ++i) {
            M_row += std::abs(row.a[i]) * o.state_bound;
            upper.emplace_back(x[i], row.a[i]);
            lower.emplace_back(x[i], -row.a[i]);
        }
        // a x - b <= M (1 - l) and a x - b >= gap - (M + gap) l
        upper.emplace_back(l, M_row);
        lower.emplace_back(l, -(M_row + o.guard_gap));
        B.row(std::move(upper), M_row + row.b);
        B.row(std::move(lower), -row.b - o.guard_gap);
        return l;
    }

    /// The transitions at time i: taken if the run was in the source and x(i) is in the guard.
    void jumps(int i) {
        const std::vector<int> &x = out.states[std::size_t(i)];
        const std::vector<int> &before = out.locations[std::size_t(i - 1)];
        mu.clear();
        for (std::size_t k = 0; k < M.jumps.size(); ++k) {
            mu.push_back(B.binary());
        }
        for (std::size_t k = 0; k < M.jumps.size(); ++k) {
            const Jump &jump = M.jumps[k];
            const int source = before[std::size_t(jump.source)];
            // mu <= source and mu <= every row of the guard
            B.row({{mu[k], 1.0}, {source, -1.0}}, 0.0);
            MilpTerms forced{{source, 1.0}};
            for (const GuardRow &row : jump.guard) {
                const int l = holds(row, x);
                B.row({{mu[k], 1.0}, {l, -1.0}}, 0.0);
                forced.emplace_back(l, 1.0);
            }
            // if all hold, one transition out of the source is taken
            for (std::size_t other = 0; other < M.jumps.size(); ++other) {
                if (M.jumps[other].source == jump.source) {
                    forced.emplace_back(mu[other], -1.0);
                }
            }
            B.row(std::move(forced), double(jump.guard.size()));
        }
        // the location changes by the transitions taken
        const std::vector<int> &after = out.locations[std::size_t(i)];
        for (int j = 0; j < M.p; ++j) {
            MilpTerms flow{{after[std::size_t(j)], 1.0}, {before[std::size_t(j)], -1.0}};
            for (std::size_t k = 0; k < M.jumps.size(); ++k) {
                if (M.jumps[k].source == j) {
                    flow.emplace_back(mu[k], 1.0);
                }
                if (M.jumps[k].target == j) {
                    flow.emplace_back(mu[k], -1.0);
                }
            }
            B.equal(std::move(flow), 0.0);
        }
    }

    /// The state after the jump at time i: x(i) with the resets of the transitions taken.
    std::vector<int> reset(int i) {
        const std::vector<int> &x = out.states[std::size_t(i)];
        const std::vector<int> post = state();
        std::vector<MilpTerms> rows;
        rows.reserve(std::size_t(M.n));
        for (int r = 0; r < M.n; ++r) {
            rows.push_back({{post[std::size_t(r)], -1.0}, {x[std::size_t(r)], 1.0}});
        }
        // x+ = x + sum (H - I) x mu + g mu
        for (std::size_t k = 0; k < M.jumps.size(); ++k) {
            const Jump &jump = M.jumps[k];
            if (jump.H.empty()) {
                continue;
            }
            if (!jump.G.empty()) {
                reset_inputs(jump, mu[k], rows);
            }
            const std::vector<int> taken = state();
            for (int r = 0; r < M.n; ++r) {
                product(taken[std::size_t(r)], x[std::size_t(r)], mu[k]);
            }
            for (int r = 0; r < M.n; ++r) {
                for (int c = 0; c < M.n; ++c) {
                    rows[std::size_t(r)].emplace_back(
                        taken[std::size_t(c)],
                        jump.H[std::size_t(r) * M.n + std::size_t(c)] - double(r == c));
                }
                rows[std::size_t(r)].emplace_back(mu[k], jump.g[std::size_t(r)]);
            }
        }
        for (MilpTerms &row : rows) {
            B.equal(std::move(row), 0.0);
        }
        return post;
    }

    /// The variables of the input of step i: its deviation plus the nominal input of its location.
    std::vector<int> input(int i) {
        const std::vector<int> &d = out.locations[std::size_t(i)];
        const double t0 = P.t.front(), T = P.t.back() - t0;
        std::vector<std::vector<double>> nominal;
        nominal.reserve(std::size_t(M.p));
        for (int j = 0; j < M.p; ++j) {
            nominal.push_back(aux_nominal(P, j, M.q));
        }
        std::vector<int> u;
        u.reserve(std::size_t(M.q));
        for (int k = 0; k < M.q; ++k) {
            u.push_back(B.add());
            MilpTerms row{{u.back(), -1.0}, {out.inputs[std::size_t(i)][std::size_t(k)], 1.0}};
            // the piece of the nominal input that holds at t_i
            for (int j = 0; j < M.p; ++j) {
                const int K = int(nominal[std::size_t(j)].size()) / M.q;
                const double s = (P.t[std::size_t(i)] - t0) / T + numerics::kStepCount;
                const int piece = std::clamp(int(s * K), 0, K - 1);
                row.emplace_back(
                    d[std::size_t(j)],
                    nominal[std::size_t(j)][std::size_t(piece) * M.q + std::size_t(k)]);
            }
            B.equal(std::move(row), 0.0);
        }
        return u;
    }

    /// Adds B u of a taken transition to the rows of the state after: a product per input.
    void reset_inputs(const Jump &jump, int taken, std::vector<MilpTerms> &rows) {
        for (int k = 0; k < M.q; ++k) {
            const int y = B.add();
            product(y, applied[std::size_t(k)], taken);
            for (int r = 0; r < M.n; ++r) {
                rows[std::size_t(r)].emplace_back(y, jump.G[std::size_t(r) * M.q + std::size_t(k)]);
            }
        }
    }

    /// The copies of v (n or q variables) per location: v = sum of them, copy j in d_j S_j.
    std::vector<std::vector<int>> split(const std::vector<int> &v, const std::vector<int> &d,
                                        const std::vector<Set> &sets) {
        std::vector<std::vector<int>> parts;
        std::vector<MilpTerms> sum;
        sum.reserve(v.size());
        for (const int j : v) {
            sum.push_back({{j, -1.0}});
        }
        // each copy in the box and set of its location
        for (int j = 0; j < M.p; ++j) {
            parts.emplace_back();
            for (std::size_t r = 0; r < v.size(); ++r) {
                const int y = B.add();
                parts.back().push_back(y);
                sum[r].emplace_back(y, 1.0);
                B.row({{y, 1.0}, {d[std::size_t(j)], -o.state_bound}}, 0.0);
                B.row({{y, -1.0}, {d[std::size_t(j)], -o.state_bound}}, 0.0);
            }
            if (const Set *S = aux_of(sets, j)) {
                priv_contain_set(B, *S, priv_variable_point(parts.back().front(), int(v.size())),
                                 d[std::size_t(j)]);
            } else {
                for (const int y : parts.back()) {
                    B.equal({{y, 1.0}}, 0.0);
                }
            }
        }
        for (MilpTerms &row : sum) {
            B.equal(std::move(row), 0.0);
        }
        return parts;
    }

    /// The step from time i to i + 1 with the dynamics of the location.
    void flow(int i) {
        const std::vector<int> &d = out.locations[std::size_t(i)];
        const std::vector<int> &w = out.inputs[std::size_t(i)];
        std::vector<std::vector<int>> inputs(std::size_t(M.p));
        if (M.q > 0) {
            inputs = split(w, d, P.input_set);
        }
        const std::vector<int> next = state();
        std::vector<MilpTerms> rows;
        rows.reserve(next.size());
        for (const int v : next) {
            rows.push_back({{v, -1.0}});
        }
        // x(i + 1) from the copies of every location
        for (int j = 0; j < M.p; ++j) {
            const Step s = aux_step(M, P, j, P.t[std::size_t(i)], P.t[std::size_t(i) + 1]);
            for (int r = 0; r < M.n; ++r) {
                MilpTerms &row = rows[std::size_t(r)];
                for (int c = 0; c < M.n; ++c) {
                    row.emplace_back(copies[std::size_t(j)][std::size_t(c)],
                                     s.A[std::size_t(r) * M.n + std::size_t(c)]);
                }
                for (int k = 0; k < M.q; ++k) {
                    row.emplace_back(inputs[std::size_t(j)][std::size_t(k)],
                                     s.B[std::size_t(r) * M.q + std::size_t(k)]);
                }
                row.emplace_back(d[std::size_t(j)], s.c[std::size_t(r)]);
            }
        }
        for (MilpTerms &row : rows) {
            B.equal(std::move(row), 0.0);
        }
        out.states.push_back(next);
    }

    /// All variables and rows: the initial state in its set and location, then time by time.
    void run() {
        out.states.push_back(state());
        priv_contain_set(B, *P.initial_set, priv_variable_point(out.states[0].front(), M.n));
        const int N = int(P.t.size()) - 1;
        for (int i = 0; i <= N; ++i) {
            time(i);
            if (i < N) {
                flow(i);
            }
        }
        B.lb[std::size_t(out.locations[0][std::size_t(P.start_location)])] = 1.0;
    }

    /// The variables and rows of time i.
    void time(int i) {
        std::vector<int> d;
        MilpTerms one;
        for (int j = 0; j < M.p; ++j) {
            d.push_back(B.binary());
            one.emplace_back(d.back(), 1.0);
        }
        B.equal(std::move(one), 1.0);
        out.locations.push_back(d);
        // the deviation of the input of the step that starts here; a reset takes its input
        if (i + 1 < int(P.t.size())) {
            std::vector<int> w;
            w.reserve(std::size_t(M.q));
            for (int k = 0; k < M.q; ++k) {
                w.push_back(B.add());
            }
            out.inputs.push_back(std::move(w));
            if (std::ranges::any_of(M.jumps, [](const Jump &j) { return !j.G.empty(); })) {
                applied = input(i);
            }
        }
        // the jump, then the state in the invariant of its location
        std::vector<int> post = out.states[std::size_t(i)];
        if (i > 0) {
            jumps(i);
            post = reset(i);
        }
        out.states_after.push_back(post);
        copies = split(post, d, M.invariants);
    }
};

} // namespace


// ===========================================  MAIN  =========================================== //

HybridMilp HybridAutomaton::dynamics_encoding_milp(const HybridMilpProblem &problem,
                                                   const HybridMilpOptions &options) const {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(*this, problem, options);
    }

    // 1. the automaton as numbers
    const Automaton M = aux_automaton(*this);
    Encoder e{M, problem, options, {}, {}, {}, {}, {}};
    // 2. the initial state, then the times and the steps between them
    e.run();
    // 3. the dense program
    e.out.program = e.B.program();
    return e.out;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
