// test_stl_signal_properties - signals, masks, propositions and sets of random formulas

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Benedikt Seidl, Niklas Kochdumper
// CORA: specification/@stl/evaluateSignal.m
// CORA: specification/@stl/masks.m
// CORA: specification/@stl/combineAtomicPropositions.m
// CORA: specification/@stl/in.m
// PROPERTY: specification/@stl/evaluateSignal.m
// PROPERTY: specification/@stl/masks.m
// PROPERTY: specification/@stl/combineAtomicPropositions.m
// PROPERTY: specification/@stl/in.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/atomic_proposition.h"
#include "cora/specification/finite_signal.h"
#include "cora/specification/kleene.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"
#include "stl_temporal_testing.h"
#include "testing.h"

#include <cstddef>
#include <map>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::specification;
using cora::sets::Interval;
using cora::sets::Set;
using cora::sets::Zonotope;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The length of a cell of the random signals, and their number of cells.
constexpr double kCell = 0.25;
constexpr int kCells = 20;

/// The signal with value v[c] on the cell [c h, (c + 1) h), equal neighbours merged.
template <class V>
FiniteSignal<V> from_cells(const std::vector<V> &v, double h) {
    std::vector<double> t;
    std::vector<V> w;
    for (std::size_t c = 0; c < v.size(); ++c) {
        if (!w.empty() && w.back() == v[c]) {
            t.back() = static_cast<double>(c + 1) * h;
        } else {
            t.push_back(static_cast<double>(c + 1) * h);
            w.push_back(v[c]);
        }
    }
    return FiniteSignal<V>(t, w);
}

/// Random Kleene values of the cells, each unknown with probability p_unknown.
std::vector<Kleene> random_kleene(Rng &rng, double p_unknown) {
    std::vector<Kleene> v;
    for (int c = 0; c < kCells; ++c) {
        const std::vector<double> u = rng.uniform(2, 0.0, 1.0);
        v.push_back(u[0] < p_unknown ? Kleene::unknown
                                     : (u[1] < 0.5 ? Kleene::true_ : Kleene::false_));
    }
    return v;
}

/// The names of the two comparisons of stl_test::random_temporal.
std::vector<std::string> names() {
    const auto x = StlExpr::variables("x", 2);
    return {Stl(x[0] < 0.0).to_string(), Stl(x[1] > 0.0).to_string()};
}

/// The constant trace of the state z (two samples).
bool at_point(const Stl &phi, const std::vector<double> &z) {
    const Tensor x = Tensor::from_data({z[0], z[1], z[0], z[1]}, {2, 2});
    return phi.model_check_trace(x, {0.0, 1.0});
}

/// Stated property (Lercher and Althoff 2024, Sec. 4.2, monotonicity): on Kleene signals the
/// signal of a formula is refined by its signal on every Boolean refinement of them, and on
/// signals without unknown it is the Boolean signal.
void refinement(const std::string &b) {
    Rng rng(43);
    bool refined = true, lifted = true;
    int decided = 0;
    for (int trial = 0; trial < 60; ++trial) {
        // Kleene signals, a Boolean refinement, and the refinement as Kleene signals
        const Stl phi = stl_test::random_temporal(rng, 2).desugar();
        std::map<std::string, FiniteSignal<Kleene>> ks, kb;
        std::map<std::string, FiniteSignal<bool>> bs;
        for (const std::string &n : names()) {
            const std::vector<Kleene> k = random_kleene(rng, 0.4);
            std::vector<bool> r;
            std::vector<Kleene> rk;
            for (const Kleene v : k) {
                const bool bv =
                    v == Kleene::unknown ? rng.uniform(0.0, 1.0) < 0.5 : v == Kleene::true_;
                r.push_back(bv);
                rk.push_back(kleene::from_bool(bv));
            }
            ks.emplace(n, from_cells(k, kCell));
            bs.emplace(n, from_cells(r, kCell));
            kb.emplace(n, from_cells(rk, kCell));
        }
        // the three signals of the formula, compared at times of [0, dur]
        const double dur = 1.0;
        const FiniteSignal<Kleene> K = phi.evaluate_signal(dur, ks);
        const FiniteSignal<bool> B = phi.evaluate_signal(dur, bs);
        const FiniteSignal<Kleene> L = phi.evaluate_signal(dur, kb);
        for (int s = 0; s <= 8; ++s) {
            const double t = s * dur / 8;
            refined =
                refined && (K.at(t) == Kleene::unknown || (K.at(t) == Kleene::true_) == B.at(t));
            lifted = lifted && L.at(t) == kleene::from_bool(B.at(t));
            decided += K.at(t) != Kleene::unknown;
        }
    }
    check(refined, b + ": the Kleene signal is refined by every Boolean refinement");
    check(lifted, b + ": signals without unknown give the Boolean signal");
    check(decided > 100, b + ": many values are decided");
}

/// Whether the formula has a next or a window of one point, whose single time no cell of a mask
/// holds.
bool has_point_read(const Stl &phi) {
    if (!phi.temporal()) {
        return false;
    }
    switch (phi.kind()) {
    case StlKind::next:
        return true;
    case StlKind::finally:
    case StlKind::globally:
        return phi.from() == phi.to() || has_point_read(phi.lhs());
    case StlKind::until:
    case StlKind::release:
        return phi.from() == phi.to() || has_point_read(phi.lhs()) || has_point_read(phi.rhs());
    case StlKind::and_:
    case StlKind::or_:
        return has_point_read(phi.lhs()) || has_point_read(phi.rhs());
    default:
        return has_point_read(phi.lhs());
    }
}

/// Property: the values of a formula over dom = [0, 1] do not depend on the values of a
/// proposition on cells away from its mask over dom (the cell and its neighbours unmasked); a time
/// of one point (a next, a window of one point, dom = [0, 0]) is no cell of a mask and is avoided.
void masked(const std::string &b) {
    Rng rng(47);
    bool same = true;
    int changed = 0, tried = 0;
    for (int trial = 0; trial < 80; ++trial) {
        const Stl phi = stl_test::random_temporal(rng, 2);
        if (has_point_read(phi)) {
            continue;
        }
        ++tried;
        // two signals that differ only on unmasked cells
        const auto M = phi.masks(StlInterval(0, 1));
        std::map<std::string, FiniteSignal<bool>> s1, s2;
        for (const std::string &n : names()) {
            std::vector<bool> v, w;
            for (int c = 0; c < kCells; ++c) {
                v.push_back(rng.uniform(0.0, 1.0) < 0.5);
                w.push_back(v.back());
            }
            // flip the cells away from the mask (all cells of a proposition without one)
            if (M.count(n)) {
                const FiniteSignal<bool> &m = M.at(n);
                const auto unmasked = [&](int c) {
                    const double t = (c + 0.5) * kCell;
                    return t > m.duration() || !m.at(t);
                };
                for (int c = 0; c < kCells; ++c) {
                    if (unmasked(c) && (c == 0 || unmasked(c - 1)) && unmasked(c + 1)) {
                        w[c] = !w[c];
                        ++changed;
                    }
                }
            } else {
                for (int c = 0; c < kCells; ++c) {
                    w[c] = !w[c];
                }
            }
            s1.emplace(n, from_cells(v, kCell));
            s2.emplace(n, from_cells(w, kCell));
        }
        // the values of the formula on both
        const Stl d = phi.desugar();
        const FiniteSignal<bool> r1 = d.evaluate_signal(1, s1), r2 = d.evaluate_signal(1, s2);
        for (const double t : {0.0, 0.1, 0.35, 0.6, 0.85, 1.0}) {
            same = same && r1.at(t) == r2.at(t);
        }
    }
    check(same, b + ": values away from the masks do not matter");
    check(tried > 30 && changed > 100, b + ": many values are changed");
}

/// A random comparison over x1, x2: linear, or with a product (a level set).
Stl random_comparison(Rng &rng) {
    const auto x = StlExpr::variables("x", 2);
    const std::vector<double> u = rng.uniform(5, -1.0, 1.0);
    const StlExpr lhs = u[3] < 0 ? u[0] * x[0] + u[1] * x[1] : x[0] * x[1] + u[1] * x[1];
    switch (static_cast<int>((u[4] + 1) * 2)) {
    case 0:
        return lhs < u[2];
    case 1:
        return lhs <= u[2];
    case 2:
        return lhs > u[2];
    default:
        return lhs >= u[2];
    }
}

/// A random formula over random comparisons, with the temporal operators of random_temporal.
Stl random_formula(Rng &rng, int depth) {
    const double u = rng.uniform(0.0, 1.0);
    if (depth == 0 || u < 0.25) {
        return random_comparison(rng);
    }
    const Stl a = random_formula(rng, depth - 1);
    if (u < 0.4) {
        return ~a;
    }
    if (u < 0.6) {
        return a & random_formula(rng, depth - 1);
    }
    if (u < 0.75) {
        return a | random_formula(rng, depth - 1);
    }
    if (u < 0.9) {
        return a.finally(StlInterval(0, 1));
    }
    return a.until(random_formula(rng, depth - 1), StlInterval(0.5, 1));
}

/// Whether the proposition formula psi is phi with each comparison replaced by a proposition
/// whose set holds at the random states exactly where the comparison does.
bool same_with_sets(Rng &rng, const Stl &phi, const Stl &psi,
                    const std::map<std::string, AtomicProposition> &aps) {
    // a comparison: the proposition of a set that agrees at random states
    if (phi.kind() == StlKind::comparison) {
        if (psi.kind() != StlKind::proposition || !aps.count(psi.name())) {
            return false;
        }
        for (int s = 0; s < 10; ++s) {
            const std::vector<double> z = rng.uniform(2, -2.0, 2.0);
            if (aps.at(psi.name()).evaluate_point(test::vec(z)) != at_point(phi, z)) {
                return false;
            }
        }
        return true;
    }
    // any other node: the same kind over the same operands
    if (phi.kind() != psi.kind()) {
        return false;
    }
    switch (phi.kind()) {
    case StlKind::and_:
    case StlKind::or_:
    case StlKind::until:
        return same_with_sets(rng, phi.lhs(), psi.lhs(), aps) &&
               same_with_sets(rng, phi.rhs(), psi.rhs(), aps);
    case StlKind::not_:
    case StlKind::finally:
        return same_with_sets(rng, phi.lhs(), psi.lhs(), aps);
    default:
        return true;
    }
}

/// Property: combine_atomic_propositions keeps the formula and turns each comparison into a
/// proposition whose set is the set of the states that satisfy it (sampled states).
void combined(const std::string &b) {
    Rng rng(53);
    bool same = true;
    for (int trial = 0; trial < 40; ++trial) {
        const Stl phi = random_formula(rng, 3);
        const auto [psi, aps] = phi.combine_atomic_propositions();
        same = same && same_with_sets(rng, phi, psi, aps);
    }
    check(same, b + ": each comparison becomes the proposition of its set");
}

/// Property: x in S holds at a state exactly if S contains it, for random intervals and
/// zonotopes and random states around them.
void in_set(const std::string &b) {
    Rng rng(59);
    const auto x = StlExpr::variables("x", 2);
    bool same = true;
    int inside = 0, outside = 0;
    for (int trial = 0; trial < 40; ++trial) {
        const std::vector<double> u = rng.uniform(6, -1.0, 1.0);
        const Set S =
            trial % 2 == 0
                ? Set(Interval(test::vec({u[0] - 0.5, u[1] - 0.5}),
                               test::vec({u[0] + 0.5, u[1] + 0.5 + u[2] * 0.4})))
                : Set(Zonotope(test::vec({u[0], u[1]}),
                               Tensor::from_data({1, u[2], u[3], 1, u[4], u[5]}, {3, 2})));
        // the formula and the proposition of S at random states
        const Stl phi = Stl::in(x, S);
        const AtomicProposition ap(S);
        for (int s = 0; s < 10; ++s) {
            const std::vector<double> z = rng.uniform(2, -3.0, 3.0);
            const bool v = ap.evaluate_point(test::vec(z));
            same = same && at_point(phi, z) == v;
            inside += v;
            outside += !v;
        }
    }
    check(same, b + ": x in S holds where S contains the state");
    check(inside > 30 && outside > 30, b + ": states inside and outside");
}

/// All cases on one backend.
void run(const std::string &b) {
    refinement(b);
    masked(b);
    combined(b);
    in_set(b);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_stl_signal_properties");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
