// test_stl_generate_random - random formulas: their variables, times, nesting and predicates

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Benedikt Seidl
// CORA: specification/@stl/generateRandom.m
// PROPERTY: specification/@stl/generateRandom.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/specification/stl.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::specification;
using cora::sets::Interval;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The depth of temporal operators nested in each other.
int64_t depth(const Stl &phi) {
    if (!phi.temporal()) {
        return 0;
    }
    switch (phi.kind()) {
    case StlKind::not_:
        return depth(phi.lhs());
    case StlKind::and_:
    case StlKind::or_:
        return std::max(depth(phi.lhs()), depth(phi.rhs()));
    case StlKind::until:
    case StlKind::release:
        return 1 + std::max(depth(phi.lhs()), depth(phi.rhs()));
    default:
        return 1 + depth(phi.lhs());
    }
}

/// Calls f on every sub-formula.
void visit(const Stl &phi, const std::function<void(const Stl &)> &f) {
    f(phi);
    if (phi.kind() == StlKind::comparison || phi.kind() == StlKind::proposition ||
        phi.kind() == StlKind::true_ || phi.kind() == StlKind::false_) {
        return;
    }
    visit(phi.lhs(), f);
    const StlKind k = phi.kind();
    if (k == StlKind::and_ || k == StlKind::or_ || k == StlKind::until || k == StlKind::release) {
        visit(phi.rhs(), f);
    }
}

/// Whether the comparison holds at the state z (a constant trace).
bool at_point(const Stl &phi, const std::vector<double> &z) {
    std::vector<double> x = z;
    x.insert(x.end(), z.begin(), z.end());
    return phi.model_check_trace(Tensor::from_data(x, {2, static_cast<int64_t>(z.size())}),
                                 {0.0, 1.0});
}

/// Property: for random options, the windows are multiples of the step in [0, final_time], the
/// nesting is bounded, there are 1..nr_operators predicates, each switches inside the domain,
/// and a seed gives one formula.
void properties(const std::string &b) {
    // random options: dimension, operators, nesting, final time
    Rng opts(73);
    bool times = true, nesting = true, predicates = true, switching = true, repeat = true;
    int temporal = 0;
    for (int trial = 0; trial < 60; ++trial) {
        const std::vector<double> u = opts.uniform(4, 0.0, 1.0);
        const int64_t n = 1 + static_cast<int64_t>(u[0] * 3);
        const int64_t ops = 1 + static_cast<int64_t>(u[1] * 8);
        const int64_t nest = static_cast<int64_t>(u[2] * 3);
        const double dt = 0.5, t_final = 1.5 + std::floor(u[3] * 4);
        const Interval dom(test::vec(std::vector<double>(n, -1.0)),
                           test::vec(std::vector<double>(n, 1.0)));
        // the formula, and again from the same seed
        Rng rng(static_cast<uint64_t>(100 + trial));
        const Stl phi = Stl::generate_random(rng, n, ops, nest, t_final, dt, dom);
        Rng again(static_cast<uint64_t>(100 + trial));
        repeat = repeat && phi.isequal(Stl::generate_random(again, n, ops, nest, t_final, dt, dom));
        nesting = nesting && depth(phi) <= nest;
        // the windows of the temporal operators and the predicates, which switch at two corners
        int64_t count = 0;
        visit(phi, [&](const Stl &psi) {
            if (psi.temporal() && psi.kind() != StlKind::not_ && psi.kind() != StlKind::and_ &&
                psi.kind() != StlKind::or_) {
                ++temporal;
                const auto on = [&](double v) {
                    return v >= 0 && v <= t_final && std::abs(v / dt - std::round(v / dt)) < 1e-12;
                };
                times = times && on(psi.from()) && (psi.kind() == StlKind::next || on(psi.to()));
            }
            if (psi.kind() != StlKind::comparison) {
                return;
            }
            ++count;
            // the corners of the domain [-1, 1]^n
            bool seen_true = false, seen_false = false;
            for (int64_t c = 0; c < (int64_t{1} << n); ++c) {
                std::vector<double> z;
                z.reserve(static_cast<std::size_t>(n));
                for (int64_t i = 0; i < n; ++i) {
                    z.push_back((c >> i) & 1 ? 1.0 : -1.0);
                }
                const bool v = at_point(psi, z);
                seen_true = seen_true || v;
                seen_false = seen_false || !v;
            }
            switching = switching && seen_true && seen_false;
        });
        predicates = predicates && count >= 1 && count <= ops;
    }
    check(times, b + ": the windows are multiples of the step within the final time");
    check(nesting, b + ": the nesting is bounded");
    check(predicates, b + ": between one and nr_operators predicates");
    check(switching, b + ": every predicate switches inside the domain");
    check(repeat, b + ": a seed gives one formula");
    check(temporal > 20, b + ": many temporal operators");
}

/// The defaults, times without a step, and the invalid options.
void defaults(const std::string &b) {
    Rng rng(79);
    bool fine = true;
    for (int trial = 0; trial < 20; ++trial) {
        const Stl phi = Stl::generate_random(rng);
        fine = fine && phi.maximum_time() <= 10 * 10;
        const Stl psi = Stl::generate_random(rng, 2, 5, std::nullopt, 3.0);
        visit(psi, [&](const Stl &chi) {
            if (chi.kind() == StlKind::finally || chi.kind() == StlKind::globally) {
                fine = fine && chi.from() >= 0 && chi.to() <= 3.0;
            }
        });
    }
    check(fine, b + ": the defaults and windows without a step");
    // the invalid options
    check(test::raises([&] { (void)Stl::generate_random(rng, 0); }, Error::wrong_value),
          b + ": dimension 0");
    check(test::raises([&] { (void)Stl::generate_random(rng, 2, 3, -1); }, Error::wrong_value),
          b + ": negative nesting");
    check(test::raises([&] { (void)Stl::generate_random(rng, 2, 3, 1, 1.0, 0.5); },
                       Error::wrong_value),
          b + ": fewer than three steps");
    check(test::raises([&] { (void)Stl::generate_random(rng, 2, 3, 1, -1.0); }, Error::wrong_value),
          b + ": a negative final time");
    const Interval dom(test::vec({-1, -1}), test::vec({1, 1}));
    check(test::raises([&] { (void)Stl::generate_random(rng, 3, 3, 1, 2.0, 0.5, dom); },
                       Error::dimension_mismatch),
          b + ": a domain of another dimension");
    ChecksScope off(false);
    check(Stl::generate_random(rng, 2, 2).get_variables().size() <= 2, b + ": checks off");
}

/// All cases on one backend.
void run(const std::string &b) {
    properties(b);
    defaults(b);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_stl_generate_random");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
