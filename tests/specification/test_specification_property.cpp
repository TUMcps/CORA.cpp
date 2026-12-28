// test_specification_property - random STL formulas and specification lists against brute force

// Authors:       Claude Sonnet 5.6
// Written:       27-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Benedikt Seidl, Matthias Althoff
// CORA: specification/@stl/modelCheckTrace.m
// PROPERTY: specification/@stl/modelCheckTrace.m
// PROPERTY: specification/@stl/robustness.m
// PROPERTY: specification/@stl/assignIdentifiers.m
// PROPERTY: specification/@specification/robustness.m
// PROPERTY: specification/@specification/inverse.m
// PROPERTY: specification/@specification/add.m
// PROPERTY: specification/@specification/splitLogic.m
// PROPERTY: specification/atomicProposition.m:canBeTrue
// PROPERTY: specification/finiteKleeneSignalBuilder.m:finiteKleeneSignalBuilder
// PROPERTY: specification/finiteKleeneSignalBuilder.m:setPossiblyTrue
// PROPERTY: specification/finiteKleeneSignalBuilder.m:setPossiblyFalse
// PROPERTY: specification/finiteKleeneSignalBuilder.m:kleeneSignal

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/rng.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/specification/atomic_proposition.h"
#include "cora/specification/finite_kleene_signal_builder.h"
#include "cora/specification/finite_signal.h"
#include "cora/specification/kleene.h"
#include "cora/specification/specification.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr int kSteps = 21;
constexpr double kDt = 0.1;

/// A formula and its robustness at every sample, computed by the definition while it is built.
struct Formula {
    Stl phi;
    std::vector<double> margin;
};

/// The least or largest margin over the samples i + a .. i + b of the trace (none: +-inf).
std::vector<double> window(const std::vector<double> &m, int a, int b, bool least) {
    std::vector<double> out(m.size());
    for (int i = 0; i < int(m.size()); ++i) {
        double value = least ? HUGE_VAL : -HUGE_VAL;
        for (int j = i + a; j <= std::min(i + b, int(m.size()) - 1); ++j) {
            value = least ? std::min(value, m[std::size_t(j)]) : std::max(value, m[std::size_t(j)]);
        }
        out[std::size_t(i)] = value;
    }
    return out;
}

/// phi under globally or finally over the samples a .. b.
Formula over_window(Rng &rng, const Formula &f) {
    const int a = int(rng.uniform(0.0, 4.999)), b = a + int(rng.uniform(0.0, 5.999));
    const StlInterval time(a * kDt, b * kDt);
    return rng.uniform(0.0, 1.0) < 0.5
               ? Formula{f.phi.globally(time), window(f.margin, a, b, true)}
               : Formula{f.phi.finally(time), window(f.margin, a, b, false)};
}

/// A random formula of depth `depth` over x0 and x1, whose samples are x. Its non-temporal parts
/// are single predicates: the signed distance of a disjunction of several is not their maximum.
Formula draw(Rng &rng, const std::vector<std::vector<double>> &x, int depth) {
    const std::vector<StlExpr> v = StlExpr::variables("x", 2);
    const int kind = depth == 0 ? 0 : 1 + int(rng.uniform(0.0, 3.999));
    if (kind == 0) {
        const auto i = std::size_t(rng.uniform(0.0, 1.999));
        const double c = rng.uniform(-1.0, 1.0);
        std::vector<double> margin;
        for (const double value : x[i]) {
            margin.push_back(c - value);
        }
        return over_window(rng, {v[i] <= c, margin});
    }
    // an operator on one or two formulas
    Formula f = draw(rng, x, depth - 1);
    if (kind == 1) {
        for (double &m : f.margin) {
            m = -m;
        }
        return {f.phi.not_(), f.margin};
    }
    if (kind == 4) {
        return over_window(rng, f);
    }
    const Formula g = draw(rng, x, depth - 1);
    for (std::size_t i = 0; i < f.margin.size(); ++i) {
        f.margin[i] =
            kind == 2 ? std::min(f.margin[i], g.margin[i]) : std::max(f.margin[i], g.margin[i]);
    }
    return {kind == 2 ? f.phi.and_(g.phi) : f.phi.or_(g.phi), f.margin};
}

/// modelCheckTrace and robustness at the first sample of random traces against the definition.
void traces(Rng &rng, const std::string &b) {
    int held = 0, violated = 0;
    for (int k = 0; k < 150; ++k) {
        std::vector<std::vector<double>> x(2);
        std::vector<double> flat, t;
        for (int i = 0; i < kSteps; ++i) {
            x[0].push_back(rng.uniform(-1.0, 1.0));
            x[1].push_back(rng.uniform(-1.0, 1.0));
            flat.push_back(x[0].back());
            flat.push_back(x[1].back());
            t.push_back(i * kDt);
        }
        const Formula f = draw(rng, x, 3);
        const std::vector<StlExpr> v = StlExpr::variables("x", 2);
        // both variables stand in the formula, so that the columns are x0 and x1
        const Stl phi = f.phi.and_((v[0] <= 9.0).globally(StlInterval(0.0, 0.0)))
                            .and_((v[1] <= 9.0).globally(StlInterval(0.0, 0.0)));
        const double want = std::min({f.margin[0], 9.0 - x[0][0], 9.0 - x[1][0]});
        const Tensor states = Tensor::from_data(flat, {kSteps, 2});
        const bool sat = phi.model_check_trace(states, t);
        check(sat == (want >= 0), b + ": modelCheckTrace of trace " + std::to_string(k));
        const double rob = phi.robustness(states, t);
        check(rob == want || test::close(rob, want), b + ": robustness of the trace");
        (sat ? held : violated) += 1;
    }
    check(held > 10 && violated > 10, b + ": both verdicts occur");
}

/// assignIdentifiers numbers the parts without time operators 1, 2, ... .
void identifiers(Rng &rng, const std::string &b) {
    const std::vector<std::vector<double>> x(2, std::vector<double>(kSteps, 0.0));
    for (int k = 0; k < 30; ++k) {
        const auto [phi, parts] = draw(rng, x, 3).phi.assign_identifiers();
        std::set<int64_t> ids;
        for (const Stl &p : parts) {
            check(!p.temporal(), b + ": assignIdentifiers: a part without time");
            ids.insert(p.id());
        }
        check(!parts.empty() && ids.size() == parts.size() && *ids.begin() == 1 &&
                  *ids.rbegin() == int64_t(parts.size()),
              b + ": assignIdentifiers: the parts are numbered");
    }
}

/// Safe and unsafe boxes: the robustness of points is the signed distance, the inverse holds where
/// the specification fails, lists add up and split by their kind.
void boxes(Rng &rng, const std::string &b) {
    const std::vector<double> lo{rng.uniform(-2.0, -1.0), rng.uniform(-2.0, -1.0)},
        hi{rng.uniform(1.0, 2.0), rng.uniform(1.0, 2.0)};
    const Set box(Interval(test::vec(lo), test::vec(hi)));
    const Specification safe = Specification::safe_set(box),
                        unsafe = Specification::unsafe_set(box);
    std::vector<double> p, inside_margin;
    for (int k = 0; k < 100; ++k) {
        const double x = rng.uniform(-3.0, 3.0), y = rng.uniform(-3.0, 3.0);
        p.push_back(x);
        p.push_back(y);
        // the signed distance to the boundary of the box, positive inside
        const double dx = std::max({lo[0] - x, x - hi[0], 0.0}),
                     dy = std::max({lo[1] - y, y - hi[1], 0.0});
        const double depth = std::min({x - lo[0], hi[0] - x, y - lo[1], hi[1] - y});
        inside_margin.push_back(dx > 0 || dy > 0 ? -std::hypot(dx, dy) : depth);
    }
    // the library against the distances written out
    const Tensor points = Tensor::from_data(p, {100, 2});
    const std::vector<double> s = robustness(safe, points).data(),
                              u = robustness(unsafe, points).data();
    const std::vector<Specification> other = inverse({safe});
    check(other.size() == 1, b + ": inverse of a safe set is one unsafe set");
    for (std::size_t k = 0; k < 100; ++k) {
        check(test::close(s[k], inside_margin[k]) && test::close(u[k], -inside_margin[k]),
              b + ": the robustness of a point");
        const Tensor at = Tensor::from_data({p[2 * k], p[2 * k + 1]}, {1, 2});
        check(safe.check_points(at) != other.front().check_points(at),
              b + ": the inverse holds exactly where the specification fails");
    }
    const Specification logic = Specification::logic(StlExpr::variables("x", 1)[0] <= 0.0);
    const std::vector<Specification> all = add({safe, logic}, {unsafe});
    check(all.size() == 3 && all[0].isequal(safe) && all[2].isequal(unsafe), b + ": add");
    const auto [plain, formulas] = split_logic(all);
    check(plain.size() == 2 && plain[0].isequal(safe) && plain[1].isequal(unsafe) &&
              formulas.size() == 1 && formulas[0].type() == all[1].type(),
          b + ": splitLogic");
}

/// canBeTrue of a box proposition: exactly if the other box meets it.
void propositions(Rng &rng, const std::string &b) {
    for (int k = 0; k < 40; ++k) {
        const std::vector<double> lo = rng.uniform(2, -2.0, 1.0), at = rng.uniform(2, -2.0, 1.0);
        const AtomicProposition ap(Set(Interval(test::vec(lo), test::vec({lo[0] + 1, lo[1] + 1}))));
        const Interval S(test::vec(at), test::vec({at[0] + 0.5, at[1] + 0.5}));
        const bool meet = at[0] <= lo[0] + 1 && lo[0] <= at[0] + 0.5 && at[1] <= lo[1] + 1 &&
                          lo[1] <= at[1] + 0.5;
        check(ap.can_be_true(Set(S)) == meet, b + ": canBeTrue");
    }
}

/// The Kleene signal of random windows: unknown where both may happen, else what may.
void builders(Rng &rng, const std::string &b) {
    for (int k = 0; k < 20; ++k) {
        const double duration = 4.0;
        FiniteKleeneSignalBuilder builder(duration);
        std::vector<std::pair<double, double>> yes, no;
        for (int w = 0; w < 4; ++w) {
            const double from = rng.uniform(0.0, 3.0), to = from + rng.uniform(0.1, 0.9);
            (w % 2 == 0 ? yes : no).emplace_back(from, to);
            w % 2 == 0 ? builder.set_possibly_true(StlInterval(from, to))
                       : builder.set_possibly_false(StlInterval(from, to));
        }
        // what may happen at random times
        const FiniteSignal<Kleene> signal = builder.kleene_signal();
        for (int i = 0; i < 100; ++i) {
            const double t = rng.uniform(0.0, duration - 0.01);
            const auto in = [t](const std::vector<std::pair<double, double>> &windows) {
                return std::any_of(windows.begin(), windows.end(),
                                   [t](const auto &w) { return t >= w.first && t <= w.second; });
            };
            const bool may_true = in(yes), may_false = in(no);
            if (may_true || may_false) {
                const Kleene want = may_true && may_false ? Kleene::unknown
                                    : may_true            ? Kleene::true_
                                                          : Kleene::false_;
                check(signal.at(t) == want, b + ": finiteKleeneSignalBuilder");
            }
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) {
        Rng rng(21);
        traces(rng, b);
        identifiers(rng, b);
        boxes(rng, b);
        propositions(rng, b);
        builders(rng, b);
    });
    return test::finish("specification property");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
