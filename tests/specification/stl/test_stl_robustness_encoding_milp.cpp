// test_stl_robustness_encoding_milp - the mixed-integer encoding against robustness
//
// With the states fixed to a trace, the program is feasible and its robustness variable, both
// minimized and maximized, equals the robustness of the trace: hand-checked formulas of every
// operator and random nested ones over comparisons and conjunctions, on the samples k dt. For a
// disjunction of comparisons the value outside the unsafe set is the largest row violation, at
// most the Euclidean distance that robustness gives.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// PROPERTY: specification/@stl/robustnessEncodingMILP.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/milinprog.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/specification/stl.h"
#include "cora/specification/stl_interval.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
int64_t nodes = 0, variables = 0, rows = 0, programs = 0;

/// The least (sign 1) or largest (sign -1) robustness of the program with the states at x.
double encoded(const StlMilp &E, const std::vector<double> &x, double sign,
               const std::string &what) {
    MiLinProg p = E.program;
    const std::size_t n = E.variables.size();
    for (std::size_t k = 0; k < E.states.size(); ++k) {
        for (std::size_t i = 0; i < n; ++i) {
            const std::size_t j = std::size_t(E.states[k][i]);
            p.lp.lb[j] = p.lp.ub[j] = x[k * n + i];
        }
    }
    p.lp.f[std::size_t(E.robustness)] = sign;
    const MiLinProgResult r = milinprog(p);
    check(r.status == MiLinProgResult::Status::optimal, what + ": " + to_string(r.status));
    nodes += r.nodes;
    return r.x.empty() ? NAN : r.x[std::size_t(E.robustness)];
}

/// Random states in [-3, 3] and the encoding and robustness on them; both extremes agree.
void agree(const Stl &phi, double dt, Rng &rng, const std::string &what) {
    const StlMilp E = phi.robustness_encoding_milp(dt, 100);
    const std::size_t n = E.variables.size();
    std::vector<double> x = rng.uniform(E.t.size() * n, -3.0, 3.0);
    const double want =
        phi.robustness(Tensor::from_data(x, {int64_t(E.t.size()), int64_t(n)}), E.t);
    const double low = encoded(E, x, 1.0, what), high = encoded(E, x, -1.0, what);
    check(test::close(low, want, 1e-6) && test::close(high, want, 1e-6),
          what + ": " + phi.to_string() + " is " + std::to_string(want) + ", encoded " +
              std::to_string(low) + " .. " + std::to_string(high));
    variables += E.program.lp.n;
    rows += int64_t(E.program.lp.bineq.size() + E.program.lp.beq.size());
    ++programs;
}

/// A comparison or, if both, sometimes a conjunction of two, over x1 and x2.
Stl leaf(Rng &rng, bool both) {
    const auto one = [&] {
        const std::vector<double> r = rng.uniform(4, 0.0, 1.0);
        const StlExpr x1 = StlExpr::variable("x1", 0), x2 = StlExpr::variable("x2", 1);
        const StlExpr e = r[0] < 0.4 ? x1 : r[0] < 0.7 ? x2 : x1 + x2 * StlExpr(2.0);
        const StlExpr c(std::floor(r[1] * 5) - 2);
        return r[2] < 0.5 ? e < c : e > c;
    };
    const Stl first = one();
    return both && rng.uniform(1, 0.0, 1.0)[0] < 0.25 ? first & one() : first;
}

/// A window [a, b] of multiples of dt.
StlInterval window(Rng &rng, double dt) {
    const std::vector<double> r = rng.uniform(2, 0.0, 1.0);
    const double a = std::floor(r[0] * 3), b = a + std::floor(r[1] * 3);
    return {a * dt, b * dt};
}

/// A random formula of the given depth whose predicates are single comparisons or conjunctions;
/// below a negation, which makes a disjunction of a conjunction, single comparisons.
Stl formula(Rng &rng, int depth, double dt, bool both = true) {
    if (depth == 0) {
        return leaf(rng, both);
    }
    const int op = int(rng.uniform(1, 0.0, 8.0)[0]);
    const Stl a = formula(rng, depth - 1, dt, both && op != 7);
    switch (op) {
    case 0:
        return a.finally(window(rng, dt));
    case 1:
        return a.globally(window(rng, dt));
    case 2:
        return a.next(dt * std::floor(rng.uniform(1, 0.0, 3.0)[0]));
    case 3:
        return a.until(formula(rng, depth - 1, dt, both), window(rng, dt));
    case 4:
        return a.release(formula(rng, depth - 1, dt, both), window(rng, dt));
    // a connective of two comparisons would make a disjunctive predicate
    case 5:
        return a.finally(window(rng, dt)) & formula(rng, depth - 1, dt, both);
    case 6:
        return a.globally(window(rng, dt)) | formula(rng, depth - 1, dt, both);
    default:
        return ~a.finally(window(rng, dt));
    }
}

void operators() {
    // the other operators
    Rng rng(1);
    const StlExpr x = StlExpr::variable("x1", 0), y = StlExpr::variable("x2", 1);
    const Stl a = x<StlExpr(1.0), b = y> StlExpr(0.0);
    const std::vector<Stl> list{
        a,
        ~a,
        a.next(0.5),
        a.finally({0.0, 1.0}),
        a.globally({0.5, 1.5}),
        a.until(b, {0.0, 1.0}),
        a.until(b, {0.5, 1.5}),
        a.release(b, {0.0, 1.0}),
        a.release(b, {0.5, 1.5}),
        a.finally({0.0, 0.5}) & b.globally({0.0, 1.0}),
        a.finally({0.0, 0.5}) | b.globally({0.0, 1.0}),
        a.finally({0.0, 1.0}).implies(b.next(1.0)),
        a.until(b, {0.0, 1.0}).globally({0.0, 1.0}),
        ~a.release(b.finally({0.0, 0.5}), {0.0, 1.0}),
        (a & b).finally({0.0, 1.0}),
    };
    // every operator on random states
    for (std::size_t i = 0; i < list.size(); ++i) {
        for (int trial = 0; trial < 3; ++trial) {
            agree(list[i], 0.5, rng, "operator " + std::to_string(i));
        }
    }
    // next of the second operand, which CORA's encoding cannot index
    agree(a.globally({0.0, 0.5}) & b.next(0.5), 0.5, rng, "next as second operand");
    // a window on multiples of a step that binary cannot hold
    agree(a.finally({0.3, 0.3}), 0.1, rng, "the window [0.3, 0.3] at dt = 0.1");
}

void random_formulas() {
    Rng rng(3);
    for (int k = 0; k < 150; ++k) {
        const double dt = k % 2 == 0 ? 0.5 : 0.25;
        agree(formula(rng, 1 + k % 3, dt), dt, rng, "random " + std::to_string(k));
    }
    std::cout << "stl: " << programs << " formulas, on average " << variables / programs
              << " variables and " << rows / programs << " rows, " << nodes << " nodes\n";
}

void disjunctive_predicates() {
    // safe where x1 < 0 or x2 < 0: the unsafe set is the quadrant, its distance Euclidean
    const StlExpr x = StlExpr::variable("x1", 0), y = StlExpr::variable("x2", 1);
    const Stl phi = (x < StlExpr(0.0)) | (y < StlExpr(0.0));
    const StlMilp E = phi.robustness_encoding_milp(1.0, 100);
    // inside, beside one face and beyond the corner
    for (const auto &[p, want] : std::vector<std::pair<std::vector<double>, double>>{
             {{2, 1}, -1.0}, {{-3, 1}, 3.0}, {{-3, -4}, 4.0}}) {
        const double v = encoded(E, p, 1.0, "quadrant");
        const double lib = phi.robustness(Tensor::from_data(p, {1, 2}), {0.0});
        check(test::close(v, want, 1e-6) && v <= lib + 1e-6, "quadrant: largest row violation");
    }
}

void errors() {
    // the values by hand
    const StlExpr x = StlExpr::variable("x1", 0);
    const Stl a = x < StlExpr(1.0);
    check(test::raises([&] { a.robustness_encoding_milp(0.0); }, Error::wrong_value), "dt = 0");
    check(test::raises([&] { a.robustness_encoding_milp(1.0, -1); }, Error::wrong_value), "M < 0");
    check(test::raises([&] { a.finally({0.5, 0.75}).robustness_encoding_milp(1.0); },
                       Error::wrong_value),
          "a window without a sample");
    check(test::raises([&] { (x * x < StlExpr(1.0)).robustness_encoding_milp(1.0); },
                       Error::not_supported),
          "a nonlinear predicate");
    check(test::raises([&] { Stl(true).robustness_encoding_milp(1.0); }, Error::not_supported),
          "a constant formula");
    {
        const ChecksScope off(false);
        check(a.robustness_encoding_milp(1.0).t.size() == 1, "with the checks off");
    }
    // M below the values: no point
    const StlMilp small = a.finally({0.0, 1.0}).robustness_encoding_milp(1.0, 0.1);
    MiLinProg p = small.program;
    p.lp.lb[std::size_t(small.states[0][0])] = p.lp.ub[std::size_t(small.states[0][0])] = 0;
    p.lp.lb[std::size_t(small.states[1][0])] = p.lp.ub[std::size_t(small.states[1][0])] = 5;
    check(milinprog(p).status == MiLinProgResult::Status::infeasible, "M too small");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    operators();
    random_formulas();
    disjunctive_predicates();
    errors();
    return test::finish("stl_robustness_encoding_milp");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
