// milinprog - branch and bound on the relaxations of a mixed-integer linear program
//
// The open node of the least bound is solved, except while no point is known: then the search
// dives into the child that the relaxation is nearer to. A node branches on an integer variable
// that the relaxation leaves fractional, chosen by pseudo-costs (the observed rise of the bound
// per unit of rounding) or as the most fractional. Integral and rounded relaxations are solved
// again with the integers fixed and checked on the rows before they count as points.
//
// Syntax:
//           MiLinProgResult r = milinprog(problem);
//           MiLinProgResult r = milinprog(problem, options);
//
// Inputs:
//           problem - the linear program and the indices of the integer variables
//           options - limits of nodes and time, gap, row tolerance, branching rule, heuristic;
//             optional, default: MiLinProgOptions{}
//
// Outputs:
//           r - status, x, fval, bound, nodes, programs, time
//
// See also: linprog, priv_milinprog_relax
//
// References:
//    [1] T. Achterberg, T. Koch, A. Martin, "Branching rules revisited", Operations Research
//        Letters 33, 2005

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: CORA calls the intlinprog of MATLAB
// CORA.cpp: coracpp/global/milinprog

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/milinprog.h"
#include "cora/global/error.h"
#include "cora/global/linprog.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tolerance.h"
#include "global/priv_milinprog.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
using detail::MilpRelaxation;
using Status = MiLinProgResult::Status;

constexpr double kInf = std::numeric_limits<double>::infinity();


// Checks ------------------------------------------------------------------------------------------

/// Raises if the sizes, the data, the indices or the options do not fit.
void aux_check_inputs(const MiLinProg &p, const MiLinProgOptions &o) {
    const LinProg &lp = p.lp;
    const std::size_t n = std::size_t(std::max(lp.n, 0));
    const bool sizes = lp.n > 0 && (lp.f.empty() || lp.f.size() == n) &&
                       lp.Aineq.size() == lp.bineq.size() * n &&
                       lp.Aeq.size() == lp.beq.size() * n && (lp.lb.empty() || lp.lb.size() == n) &&
                       (lp.ub.empty() || lp.ub.size() == n);
    if (!sizes) {
        CORA_FAIL(Error::dimension_mismatch,
                  "give n >= 1, f, lb and ub of n entries or none, and per constraint matrix n "
                  "columns and one row per right-hand side");
    }
    // finite data and ordered bounds
    const auto finite = [](const std::vector<double> &v) {
        return std::all_of(v.begin(), v.end(), [](double x) { return std::isfinite(x); });
    };
    bool ordered = true;
    for (std::size_t j = 0; j < n; ++j) {
        const double lo = lp.lb.empty() ? -kInf : lp.lb[j], hi = lp.ub.empty() ? kInf : lp.ub[j];
        ordered = ordered && lo <= hi && lo < kInf && hi > -kInf;
    }
    if (!finite(lp.f) || !finite(lp.Aineq) || !finite(lp.bineq) || !finite(lp.Aeq) ||
        !finite(lp.beq) || !ordered) {
        CORA_FAIL(Error::wrong_value,
                  "costs and rows must be finite and every lower bound at most its upper bound");
    }
    for (const int j : p.intcon) {
        if (j < 0 || j >= lp.n) {
            CORA_FAIL(Error::wrong_value, "intcon holds indices from 0 to n - 1");
        }
    }
    // the choices and limits
    if (o.branching != "pseudo_cost" && o.branching != "most_fractional") {
        CORA_FAIL(Error::wrong_value,
                  "branching must be 'pseudo_cost' or 'most_fractional', not '" + o.branching +
                      "'");
    }
    if (o.max_nodes < 0 || !(o.max_time >= 0) || !(o.gap_abs >= 0) || !(o.gap_rel >= 0) ||
        !(o.row_tol >= 0)) {
        CORA_FAIL(Error::wrong_value, "the limits, gaps and row_tol of milinprog must be >= 0");
    }
}


// The search --------------------------------------------------------------------------------------

/// A node: the bounds of the integers, the bound of its parent and the branch that made it.
struct Node {
    std::vector<double> lb, ub; ///< the bounds of all variables
    double bound = -kInf;
    int variable = -1;   ///< the variable branched on
    int up = 0;          ///< 1 for the child x >= ceil, 0 for x <= floor
    double distance = 0; ///< how far that moved the parent's value
};

/// The data of one solve.
struct Search {
    const MiLinProgOptions &o;
    std::vector<detail::MilpRow> rows;
    std::vector<double> f, lb, ub;
    std::vector<char> integer;
    std::vector<int> intcon;
    MiLinProgResult result;
    std::vector<Node> open;
    std::optional<Node> dive;
    double pruned = kInf;     ///< the least bound of the nodes left out for their value
    double unresolved = kInf; ///< the least bound of the nodes that stay undecided
    std::vector<std::array<double, 2>> gain;
    std::vector<std::array<int, 2>> seen;
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();

    /// The seconds since the start.
    double spent() const {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }

    /// The value a node must beat.
    double cutoff() const {
        if (result.x.empty()) {
            return kInf;
        }
        return result.fval - std::max(o.gap_abs, o.gap_rel * std::abs(result.fval));
    }

    MilpRelaxation relax(const std::vector<double> &lo, const std::vector<double> &hi) {
        return detail::priv_milinprog_relax(rows, f, lo, hi, integer, result.programs);
    }
};


// The Points --------------------------------------------------------------------------------------

/// Whether x meets every row within row_tol.
bool aux_feasible(const Search &s, const std::vector<double> &x) {
    for (const detail::MilpRow &row : s.rows) {
        double a = 0;
        for (const auto &[j, v] : row.a) {
            a += v * x[std::size_t(j)];
        }
        const double miss = row.equality ? std::abs(a - row.rhs) : a - row.rhs;
        if (!(miss <= s.o.row_tol)) {
            return false;
        }
    }
    return true;
}

/// Takes the relaxation x with its integers rounded, solved again for the rest, if it is a
/// better point.
void aux_try_point(Search &s, const Node &node, const std::vector<double> &x) {
    std::vector<double> lo = node.lb, hi = node.ub;
    for (const int j : s.intcon) {
        const std::size_t k = std::size_t(j);
        lo[k] = hi[k] = std::clamp(std::round(x[k]), node.lb[k], node.ub[k]);
    }
    MilpRelaxation r = s.relax(lo, hi);
    if (r.status != MilpRelaxation::Status::optimal) {
        return;
    }
    double value = 0;
    for (std::size_t j = 0; j < r.x.size(); ++j) {
        r.x[j] = std::clamp(r.x[j], lo[j], hi[j]);
        value += s.f[j] * r.x[j];
    }
    if (aux_feasible(s, r.x) && (s.result.x.empty() || value < s.result.fval)) {
        s.result.x = std::move(r.x);
        s.result.fval = value;
    }
}


// The Branching -----------------------------------------------------------------------------------

/// The integer variable to branch on: one that x leaves fractional, else (x is integral but not a
/// point) the one with the most values left; -1 if all are fixed.
int aux_branch_variable(const Search &s, const Node &node, const std::vector<double> &x) {
    int best = -1;
    double score = 0;
    for (const int j : s.intcon) {
        const std::size_t k = std::size_t(j);
        if (node.lb[k] >= node.ub[k] || x.empty()) {
            continue;
        }
        // the score of the branching rule
        const double down = x[k] - std::floor(x[k]), up = 1 - down;
        if (std::min(down, up) <= numerics::kMilpInteger) {
            continue;
        }
        double value = std::min(down, up);
        if (s.o.branching == "pseudo_cost") {
            const auto rise = [&](int side, double distance) {
                const double mean =
                    s.seen[k][std::size_t(side)] > 0
                        ? s.gain[k][std::size_t(side)] / s.seen[k][std::size_t(side)]
                        : 1.0;
                return std::max(mean * distance, numerics::kMilpInteger);
            };
            value = rise(0, down) * rise(1, up);
        }
        if (best < 0 || value > score) {
            best = j;
            score = value;
        }
    }
    // integral but no point: the widest range
    for (std::size_t i = 0; best < 0 && i < s.intcon.size(); ++i) {
        const std::size_t k = std::size_t(s.intcon[i]);
        if (node.ub[k] - node.lb[k] > score) {
            best = s.intcon[i];
            score = node.ub[k] - node.lb[k];
        }
    }
    return best;
}

/// The two children of the node on the variable j at the value v; dives into the nearer one while
/// no point is known. A fixed bound of the child is strictly inside the node's.
void aux_branch(Search &s, const Node &node, int j, double v, double bound) {
    const std::size_t k = std::size_t(j);
    double split = std::floor(v);
    if (!std::isfinite(split)) {
        split = 0;
    }
    split = std::clamp(split, node.lb[k], node.ub[k] - 1);
    // the child below and the child above the split
    Node down = node, up = node;
    down.ub[k] = split;
    up.lb[k] = split + 1;
    down.bound = up.bound = bound;
    down.variable = up.variable = j;
    down.up = 0;
    up.up = 1;
    down.distance = std::max(v - split, numerics::kMilpInteger);
    up.distance = std::max(split + 1 - v, numerics::kMilpInteger);
    // dive into the nearer child while no point is known
    const bool nearer_down = v - split <= 0.5;
    if (s.result.x.empty()) {
        Node &first = nearer_down ? down : up, &second = nearer_down ? up : down;
        s.dive = std::move(first);
        s.open.push_back(std::move(second));
    } else {
        s.open.push_back(std::move(down));
        s.open.push_back(std::move(up));
    }
}

/// The next node: the dive, else the open one of the least bound (the newest of equal ones).
Node aux_next(Search &s) {
    if (s.dive) {
        Node node = std::move(*s.dive);
        s.dive.reset();
        return node;
    }
    std::size_t best = s.open.size() - 1;
    for (std::size_t i = best; i-- > 0;) {
        if (s.open[i].bound < s.open[best].bound) {
            best = i;
        }
    }
    Node node = std::move(s.open[best]);
    s.open.erase(s.open.begin() + std::ptrdiff_t(best));
    return node;
}

/// A node without a verdict: branched on blindly, else left undecided with its bound.
void aux_undecided(Search &s, const Node &node) {
    const int j = aux_branch_variable(s, node, {});
    if (j < 0) {
        s.unresolved = std::min(s.unresolved, node.bound);
        return;
    }
    const std::size_t k = std::size_t(j);
    const double mid =
        std::isfinite(node.lb[k])
            ? (std::isfinite(node.ub[k]) ? 0.5 * (node.lb[k] + node.ub[k]) : node.lb[k])
            : (std::isfinite(node.ub[k]) ? node.ub[k] - 1 : 0.0);
    aux_branch(s, node, j, mid, node.bound);
}

/// Solves one node: prunes it, takes a point from it or branches.
void aux_node(Search &s, const Node &node) {
    const MilpRelaxation r = s.relax(node.lb, node.ub);
    ++s.result.nodes;
    if (r.status == MilpRelaxation::Status::infeasible) {
        return;
    }
    if (r.status != MilpRelaxation::Status::optimal) {
        aux_undecided(s, node);
        return;
    }
    // the rise of the bound per unit of rounding
    if (node.variable >= 0 && std::isfinite(node.bound)) {
        const std::size_t k = std::size_t(node.variable), side = std::size_t(node.up);
        s.gain[k][side] += std::max(r.value - node.bound, 0.0) / node.distance;
        ++s.seen[k][side];
    }
    if (r.value >= s.cutoff()) {
        s.pruned = std::min(s.pruned, r.value);
        return;
    }
    bool integral = true;
    for (const int j : s.intcon) {
        const double v = r.x[std::size_t(j)];
        integral = integral && std::abs(v - std::round(v)) <= numerics::kMilpInteger;
    }
    // a point: the relaxation itself if it is integral, else the heuristic's rounding
    if (integral || (s.o.heuristic && (s.result.nodes == 1 || s.result.nodes % 20 == 0))) {
        aux_try_point(s, node, r.x);
    }
    if (integral && r.value >= s.cutoff()) {
        s.pruned = std::min(s.pruned, r.value);
        return;
    }
    const int j = aux_branch_variable(s, node, r.x);
    if (j < 0) {
        // all integers fixed, yet the point of the relaxation failed the check
        s.unresolved = std::min(s.unresolved, r.value);
        return;
    }
    aux_branch(s, node, j, r.x[std::size_t(j)], r.value);
}


// The Verdict -------------------------------------------------------------------------------------

/// The status and the bound of the finished search.
void aux_conclude(Search &s) {
    double least = std::min(s.unresolved, s.pruned);
    for (const Node &node : s.open) {
        least = std::min(least, node.bound);
    }
    if (s.dive) {
        least = std::min(least, s.dive->bound);
    }
    MiLinProgResult &r = s.result;
    if (!r.x.empty()) {
        r.bound = std::min(least, r.fval);
        r.status = least >= s.cutoff() ? Status::optimal : Status::feasible;
        return;
    }
    const bool done = s.open.empty() && !s.dive && std::isinf(s.unresolved);
    r.status = done ? Status::infeasible : Status::no_answer;
    r.bound = done ? kInf : least;
}

/// The data of the search and its root, the bounds of the integers rounded inward; no root if
/// an integer has no value in its bounds.
Search aux_start(const MiLinProg &p, const MiLinProgOptions &o) {
    const std::size_t n = std::size_t(p.lp.n);
    Search s{o,        detail::priv_milinprog_rows(p.lp),
             p.lp.f,   p.lp.lb,
             p.lp.ub,  {},
             p.intcon, {},
             {},       {},
             kInf,     kInf,
             {},       {}};
    s.f.resize(n, 0.0);
    if (s.lb.empty()) {
        s.lb.assign(n, -kInf);
    }
    if (s.ub.empty()) {
        s.ub.assign(n, kInf);
    }
    // no pseudo-costs yet
    s.integer.assign(n, 0);
    s.gain.assign(n, {0.0, 0.0});
    s.seen.assign(n, {0, 0});
    // the bounds of the integers rounded inward
    bool empty = false;
    for (const int j : p.intcon) {
        const std::size_t k = std::size_t(j);
        s.integer[k] = 1;
        s.lb[k] = std::ceil(s.lb[k]);
        s.ub[k] = std::floor(s.ub[k]);
        empty = empty || s.lb[k] > s.ub[k];
    }
    if (!empty) {
        s.open.push_back({s.lb, s.ub});
    }
    return s;
}

/// Whether the relaxation of the root has no lower bound.
bool aux_root_unbounded(Search &s) {
    return !s.open.empty() &&
           std::any_of(s.f.begin(), s.f.end(), [](double v) { return v != 0; }) &&
           s.relax(s.lb, s.ub).status == MilpRelaxation::Status::unbounded;
}

/// An unbounded root leaves the search for any point: the cost is dropped; whether it was.
bool aux_drop_unbounded_cost(Search &s) {
    const bool unbounded = aux_root_unbounded(s);
    if (unbounded) {
        std::fill(s.f.begin(), s.f.end(), 0.0);
    }
    return unbounded;
}

/// Solves nodes until none is left or a limit is reached.
void aux_search(Search &s) {
    while ((s.dive || !s.open.empty()) && s.result.nodes < s.o.max_nodes &&
           s.spent() <= s.o.max_time) {
        const Node node = aux_next(s);
        // a node that cannot beat the best point is left out
        if (node.bound >= s.cutoff()) {
            s.pruned = std::min(s.pruned, node.bound);
        } else {
            aux_node(s, node);
        }
    }
}

/// The answer: the verdict of the search, of an unbounded program with its point.
MiLinProgResult aux_answer(Search &s, bool unbounded) {
    aux_conclude(s);
    MiLinProgResult &r = s.result;
    // a point of an unbounded relaxation shows the program unbounded
    if (unbounded && !r.x.empty()) {
        r.status = Status::unbounded;
        r.bound = -kInf;
        r.fval = -kInf;
    } else if (unbounded && r.status == Status::no_answer) {
        r.bound = -kInf;
    }
    r.time = s.spent();
    return r;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::string to_string(MiLinProgResult::Status status) {
    // 1. the names of the statuses, in their order
    constexpr std::array<const char *, 5> names{"optimal", "infeasible", "unbounded", "feasible",
                                                "no_answer"};
    return names[static_cast<std::size_t>(status)];
}

MiLinProgResult milinprog(const MiLinProg &problem, const MiLinProgOptions &options) {
    // check inputs
    InputChecks checks;
    if (checks.on()) {
        aux_check_inputs(problem, options);
    }

    // 1. the rows, bounds and root
    Search s = aux_start(problem, options);
    // 2. an unbounded relaxation: the program is unbounded if it has a point at all
    const bool unbounded = aux_drop_unbounded_cost(s);
    // 3. the nodes, until none is left or a limit is reached
    aux_search(s);
    // 4. the verdict
    return aux_answer(s, unbounded);
}

} // namespace cora

// ---------------------------------------  END OF CODE  ---------------------------------------- //
