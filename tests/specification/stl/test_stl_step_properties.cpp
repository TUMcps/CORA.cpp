// test_stl_step_properties - windows on a time step, and predicates decided by tables, at random

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Benedikt Seidl
// CORA: specification/@stl/consistentTimeStep.m
// CORA: specification/@stl/evalPredicates.m
// PROPERTY: specification/@stl/consistentTimeStep.m
// PROPERTY: specification/@stl/evalPredicates.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/sets/interval/interval.h"
#include "cora/specification/atomic_proposition.h"
#include "cora/specification/finite_signal.h"
#include "cora/specification/kleene.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <map>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::specification;
using cora::sets::Interval;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The propositions p and q (their sets do not matter here).
Stl prop(const std::string &name) {
    return Stl::proposition(name, AtomicProposition(Interval(test::vec({0}), test::vec({1}))));
}

/// A random formula over p and q with ~, &, |, X, F, G, U and R; windows of whole steps if whole,
/// else of any length (lower bound below 1.5, length below 1).
Stl random_formula(Rng &rng, int depth, bool whole) {
    const std::vector<double> u = rng.uniform(4, 0.0, 1.0);
    if (depth == 0 || u[0] < 0.2) {
        return prop(u[1] < 0.5 ? "p" : "q");
    }
    // the window and the operator
    const double lo = whole ? std::floor(u[2] * 2) : 1.5 * u[2];
    const double hi = whole ? lo + 1 + std::floor(u[3] * 2) : lo + u[3];
    const Stl a = random_formula(rng, depth - 1, whole);
    switch (static_cast<int>(u[1] * (whole ? 6 : 8))) {
    case 0:
        return ~a;
    case 1:
        return a & random_formula(rng, depth - 1, whole);
    case 2:
        return a | random_formula(rng, depth - 1, whole);
    case 3:
        return a.next(lo);
    case 4:
        return a.finally(StlInterval(lo, hi));
    case 5:
        return a.globally(StlInterval(lo, hi));
    case 6:
        return a.until(random_formula(rng, depth - 1, whole), StlInterval(lo, hi));
    default:
        return a.release(random_formula(rng, depth - 1, whole), StlInterval(lo, hi));
    }
}

/// The signal with value v[c] on the cell [c h, (c + 1) h), equal neighbours merged.
FiniteSignal<bool> from_cells(const std::vector<bool> &v, double h) {
    std::vector<double> t;
    std::vector<bool> w;
    for (std::size_t c = 0; c < v.size(); ++c) {
        if (!w.empty() && w.back() == v[c]) {
            t.back() = static_cast<double>(c + 1) * h;
        } else {
            t.push_back(static_cast<double>(c + 1) * h);
            w.push_back(v[c]);
        }
    }
    return FiniteSignal<bool>(t, w);
}

/// Random Boolean signals of p and q, n cells of length h.
std::map<std::string, FiniteSignal<bool>> random_world(Rng &rng, int n, double h) {
    std::map<std::string, FiniteSignal<bool>> s;
    for (const std::string name : {"p", "q"}) {
        const std::vector<double> u = rng.uniform(static_cast<std::size_t>(n), 0.0, 1.0);
        std::vector<bool> v;
        v.reserve(u.size());
        for (const double x : u) {
            v.push_back(x < 0.5);
        }
        s.emplace(name, from_cells(v, h));
    }
    return s;
}

/// Whether every window bound of a formula is a multiple of dt.
bool on_steps(const Stl &phi, double dt) {
    if (!phi.temporal()) {
        return true;
    }
    const auto whole = [dt](double v) { return std::abs(v / dt - std::round(v / dt)) < 1e-9; };
    bool ok = true;
    if (phi.kind() != StlKind::not_ && phi.kind() != StlKind::and_ && phi.kind() != StlKind::or_) {
        ok = whole(phi.from()) && (phi.kind() == StlKind::next || whole(phi.to()));
    }
    const bool binary = phi.kind() == StlKind::and_ || phi.kind() == StlKind::or_ ||
                        phi.kind() == StlKind::until || phi.kind() == StlKind::release;
    return ok && on_steps(phi.lhs(), dt) && (!binary || on_steps(phi.rhs(), dt));
}

/// Property: on the formula in negation normal form, consistent_time_step gives a formula that
/// implies it on every signal (windows of until and finally shrink, those of release and globally
/// grow), and every window bound of the result is a multiple of dt.
void consistent(const std::string &b) {
    Rng rng(61);
    bool implies = true, steps = true;
    int shown = 0;
    for (int trial = 0; trial < 80; ++trial) {
        const double dt = std::vector<double>{0.2, 0.25, 0.3, 0.5}[trial % 4];
        const Stl phi = random_formula(rng, 2, false).negation_normal_form();
        const Stl psi = phi.consistent_time_step(dt);
        steps = steps && on_steps(psi, dt);
        for (int s = 0; s < 4; ++s) {
            const auto w = random_world(rng, 60, 0.1);
            const bool vp = psi.desugar().evaluate_signal(0, w).at(0);
            shown += vp;
            implies = implies && (!vp || phi.desugar().evaluate_signal(0, w).at(0));
        }
    }
    check(implies, b + ": the result implies the formula");
    check(steps, b + ": every window bound is a multiple of the step");
    check(shown > 40, b + ": the result holds on many signals");
}

/// The value of a non-temporal part at the times t.
std::vector<bool> part_values(const Stl &part, const std::map<std::string, FiniteSignal<bool>> &w,
                              const std::vector<double> &t) {
    const FiniteSignal<bool> s = part.desugar().evaluate_signal(t.back(), w);
    std::vector<bool> v;
    v.reserve(t.size());
    for (const double x : t) {
        v.push_back(s.at(x));
    }
    return v;
}

/// Property: the predicates that eval_predicates decides from the tables of a random world (with
/// random entries forgotten) do not change the value of the formula at time 0 in that world.
void decided(const std::string &b) {
    // worlds of p and q on quarter steps
    Rng rng(67);
    bool same = true;
    int simplified = 0;
    const int steps = 8;
    for (int trial = 0; trial < 80; ++trial) {
        const auto [phi, parts] = random_formula(rng, 2, true).assign_identifiers();
        const auto w = random_world(rng, 4 * (steps + 1), 0.25);
        PredicateTable time_int(parts.size()), time_point(parts.size());
        for (std::size_t j = 0; j < parts.size(); ++j) {
            std::vector<double> t;
            for (int k = 0; k <= 4 * steps; ++k) {
                t.push_back(k * 0.25);
            }
            // the value at each step time (time_point), over each closed step (time_int)
            const std::vector<bool> v = part_values(parts[j], w, t);
            for (int k = 0; k < steps; ++k) {
                bool all = true, none = true;
                for (int c = 0; c <= 4; ++c) {
                    all = all && v[4 * k + c];
                    none = none && !v[4 * k + c];
                }
                const Kleene over = all ? Kleene::true_ : none ? Kleene::false_ : Kleene::unknown;
                const std::vector<double> u = rng.uniform(2, 0.0, 1.0);
                time_int[j].push_back(u[0] < 0.3 ? Kleene::unknown : over);
                time_point[j].push_back(u[1] < 0.3 ? Kleene::unknown : kleene::from_bool(v[4 * k]));
            }
        }
        // the formula with the decided predicates, in the same world
        const Stl psi = phi.eval_predicates(time_int, time_point);
        simplified += !psi.isequal(phi);
        same = same && phi.desugar().evaluate_signal(0, w).at(0) ==
                           psi.desugar().evaluate_signal(0, w).at(0);
    }
    check(same, b + ": the decided predicates keep the value of the formula");
    check(simplified > 20, b + ": many formulas are simplified");
}

/// All cases on one backend.
void run(const std::string &b) {
    consistent(b);
    decided(b);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_stl_step_properties");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
