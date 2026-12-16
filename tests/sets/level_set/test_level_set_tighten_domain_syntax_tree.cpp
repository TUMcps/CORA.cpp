// test_level_set_tighten_domain_syntax_tree - every node of the contractor keeps the solutions

// Authors:       Claude Opus 5.5
// Written:       15-December-2026
// Last update:   ---
// Reviewed:      ---

// PROPERTY: specification/syntaxTree.m
// PROPERTY: specification/syntaxTree.m:backpropagation
// PROPERTY: specification/syntaxTree.m:plus
// PROPERTY: specification/syntaxTree.m:minus
// PROPERTY: specification/syntaxTree.m:times
// PROPERTY: specification/syntaxTree.m:mtimes
// PROPERTY: specification/syntaxTree.m:power
// PROPERTY: specification/syntaxTree.m:mpower
// PROPERTY: specification/syntaxTree.m:sum
// PROPERTY: specification/syntaxTree.m:prod
// PROPERTY: specification/syntaxTree.m:uminus
// PROPERTY: specification/syntaxTree.m:uplus
// PROPERTY: specification/syntaxTree.m:sqrt
// PROPERTY: specification/syntaxTree.m:exp
// PROPERTY: specification/syntaxTree.m:log
// PROPERTY: specification/syntaxTree.m:sin
// PROPERTY: specification/syntaxTree.m:cos
// PROPERTY: specification/syntaxTree.m:tan
// PROPERTY: specification/syntaxTree.m:asin
// PROPERTY: specification/syntaxTree.m:acos
// PROPERTY: specification/syntaxTree.m:atan
// PROPERTY: specification/syntaxTree.m:sinh
// PROPERTY: specification/syntaxTree.m:cosh
// PROPERTY: specification/syntaxTree.m:tanh
// PROPERTY: specification/syntaxTree.m:asinh
// PROPERTY: specification/syntaxTree.m:acosh
// PROPERTY: specification/syntaxTree.m:atanh

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/expr.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/level_set/level_set.h"
#include "level_set_testing.h"
#include "testing.h"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::tensor;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// An expression of the variables 0, 1, 2 and the box [lo, hi] its points are drawn from.
struct Case {
    std::string op;
    std::function<Expr(const Expr &, const Expr &, const Expr &)> f;
    double lo, hi;
};

/// CORA's operations of syntaxTree as nodes of the contractor: uminus is neg, uplus the operand
/// itself, mtimes and mpower of scalars are mul and pow, sum and prod chains of add and mul.
std::vector<Case> cases() {
    using E = const Expr &;
    return {
        {"plus", [](E a, E b, E) { return a + b + 2.0; }, -2, 2},
        {"minus", [](E a, E b, E) { return a - b - 1.0; }, -2, 2},
        {"times", [](E a, E, E) { return 3.0 * a; }, -2, 2},
        {"mtimes", [](E a, E b, E) { return a * b; }, 0.5, 2},
        {"power", [](E a, E, E) { return pow(a, 2); }, -2, 2},
        {"mpower", [](E a, E, E) { return pow(a, 3); }, -2, 2},
        {"sum", [](E a, E b, E c) { return a + b + c; }, -2, 2},
        {"prod", [](E a, E b, E c) { return a * b * c; }, 0.5, 2},
        {"uminus", [](E a, E b, E) { return -a + b; }, -2, 2},
        {"uplus", [](E a, E, E) { return a; }, -2, 2},
        // the elementary functions
        {"sqrt", [](E a, E, E) { return sqrt(a); }, 0.1, 4},
        {"exp", [](E a, E, E) { return exp(a); }, -2, 2},
        {"log", [](E a, E, E) { return log(a); }, 0.1, 4},
        {"sin", [](E a, E, E) { return sin(a); }, -6, 6},
        {"cos", [](E a, E, E) { return cos(a); }, -6, 6},
        {"tan", [](E a, E, E) { return tan(a); }, -1.5, 1.5},
        // the inverse and hyperbolic functions, and a composition
        {"asin", [](E a, E, E) { return asin(a); }, -0.9, 0.9},
        {"acos", [](E a, E, E) { return acos(a); }, -0.9, 0.9},
        {"atan", [](E a, E, E) { return atan(a); }, -4, 4},
        {"sinh", [](E a, E, E) { return sinh(a); }, -2, 2},
        {"cosh", [](E a, E, E) { return cosh(a); }, -2, 2},
        {"tanh", [](E a, E, E) { return tanh(a); }, -2, 2},
        {"asinh", [](E a, E, E) { return asinh(a); }, -3, 3},
        {"acosh", [](E a, E, E) { return acosh(a); }, 1.1, 4},
        {"atanh", [](E a, E, E) { return atanh(a); }, -0.9, 0.9},
        {"composed", [](E a, E b, E) { return exp(sin(a) * b) - log(cosh(b) + 1.0); }, -2, 2},
    };
}

/// Stated property ([1] of tighten_domain): for f(x) = f(x0), x0 stays in the contracted box,
/// for random points x0 and random boxes around them.
void solutions_kept(const std::string &name) {
    const Expr x = Expr::var(0), y = Expr::var(1), z = Expr::var(2);
    Rng rng(17);
    for (const Case &c : cases()) {
        const Expr f = c.f(x, y, z);
        bool kept = true;
        for (int k = 0; k < 25; ++k) {
            double u[9];
            rng.uniform(u, 9, 0.0, 1.0);
            std::vector<double> x0(3), lo(3), hi(3);
            for (std::size_t i = 0; i < 3; ++i) {
                x0[i] = c.lo + (c.hi - c.lo) * u[i];
                lo[i] = std::max(c.lo, x0[i] - (c.hi - c.lo) * u[i + 3]);
                hi[i] = std::min(c.hi, x0[i] + (c.hi - c.lo) * u[i + 6]);
            }
            const LevelSet ls(f - f.eval(x0), 3, CompOp::eq);
            const auto J = ls.tighten_domain(test::box(lo, hi));
            kept = kept && J.has_value() && J->contains(test::vec(x0), 1e-9);
        }
        check(kept, name + ": " + c.op + " keeps the solution");
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(solutions_kept);
    return test::finish("test_level_set_tighten_domain_syntax_tree");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
