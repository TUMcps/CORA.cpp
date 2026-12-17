// test_stl_apply - elementary functions of expressions, at random states

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Benedikt Seidl
// CORA: specification/@stl/nonlinearOperator.m
// PROPERTY: specification/@stl/nonlinearOperator.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/specification/atomic_proposition.h"
#include "cora/specification/stl.h"
#include "stl_testing.h"
#include "testing.h"

#include <cmath>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The twelve functions, and the range of their argument where they are defined and moderate.
struct Fun {
    std::string name;
    double lo, hi;
};

const std::vector<Fun> kFuns = {{"sin", -3, 3},      {"cos", -3, 3},      {"tan", -1.2, 1.2},
                                {"exp", -2, 2},      {"sqrt", 0.1, 4},    {"log", 0.1, 4},
                                {"asin", -0.9, 0.9}, {"acos", -0.9, 0.9}, {"atan", -3, 3},
                                {"sinh", -2, 2},     {"cosh", -2, 2},     {"tanh", -2, 2}};

/// Whether the formula holds at the state z (a constant trace).
bool at_point(const Stl &phi, double z1, double z2) {
    return phi.model_check_trace(Tensor::from_data({z1, z2, z1, z2}, {2, 2}), {0.0, 1.0});
}

/// Property: for every function f and random a, b, c, the comparison f(a x1 + b) + x2 < c holds at
/// a random state exactly where the value of the libm function says, and so does the proposition
/// of its set (convert2set, a level set); the text is "f(...)".
void properties(const std::string &b) {
    Rng rng(83);
    const auto x = StlExpr::variables("x", 2);
    bool trace = true, set = true, nodes = true;
    int holds = 0, fails = 0;
    for (const Fun &f : kFuns) {
        for (int trial = 0; trial < 6; ++trial) {
            const std::vector<double> u = rng.uniform(3, -1.0, 1.0);
            const StlExpr arg = (0.5 + 0.5 * std::abs(u[0])) * x[0] + u[1];
            const StlExpr e = arg.apply(f.name);
            const Stl phi = e + x[1] < u[2];
            nodes = nodes && e.kind() == StlExprKind::fun && e.name() == f.name &&
                    e.left().isequal(arg) && !e.is_linear() && !phi.is_linear_predicate() &&
                    e.to_string() == f.name + "(" + arg.to_string() + ")" &&
                    e.variable_names() == std::vector<std::string>{"x1"} &&
                    !e.isequal(arg.apply(f.name == "sin" ? "cos" : "sin"));
            const AtomicProposition ap(phi.convert2set());
            for (int s = 0; s < 8; ++s) {
                // a state whose argument lies in the range of the function
                const double t = rng.uniform(f.lo, f.hi);
                const double z1 = (t - u[1]) / (0.5 + 0.5 * std::abs(u[0]));
                const double z2 = rng.uniform(-2.0, 2.0);
                const double v = stl_test::eval(e, {z1, z2}) + z2;
                if (std::abs(v - u[2]) < 1e-6) {
                    continue;
                }
                const bool want = v < u[2];
                trace = trace && at_point(phi, z1, z2) == want;
                set = set && ap.evaluate_point(test::vec({z1, z2})) == want;
                holds += want;
                fails += !want;
            }
        }
    }
    check(trace, b + ": the trace takes the value of the function");
    check(set, b + ": the set of the comparison");
    check(nodes, b + ": the node, its text and its variables");
    check(holds > 50 && fails > 50, b + ": both values occur");
}

/// An unknown function, and the checks off.
void invalid(const std::string &b) {
    const auto x = StlExpr::variables("x", 1);
    check(test::raises([&] { (void)x[0].apply("cot"); }, Error::wrong_value),
          b + ": an unknown function");
    ChecksScope off(false);
    check(x[0].apply("exp").name() == "exp", b + ": checks off");
}

/// All cases on one backend.
void run(const std::string &b) {
    properties(b);
    invalid(b);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend(run);
    return test::finish("test_stl_apply");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
