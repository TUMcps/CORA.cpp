// test_lean_spaceex_matrices - the matrices of the linear systems against CORALean's coefficients
//
// priv_formalize writes the flows and the outputs of a component as A x + B u + c. The oracle
// splits the same expressions (global.exprAffine, ExprData.affineFloat_eval: at the reals the
// value of an expression is that of its coefficients and constant), for one component, for the flat
// product of two and for two parallel components of which one reads the output of the other.

// Authors:       Claude Sonnet 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: converter/spaceex2cora/phase1/step5/eq2linSys.m [reals]
// ORACLE: converter/spaceex2cora/phase1/step5/eq2linSysFlat.m [reals]
// ORACLE: converter/spaceex2cora/phase1/step5/outputMatrices.m [reals]
// ORACLE: converter/spaceex2cora/phase1/step5/outputMatricesComp2Comp.m [reals]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/hybrid_automaton/location/location.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/parallel_hybrid_automaton/parallel_hybrid_automaton.h"
#include "cora/dynamics/spaceex/spaceex.h"
#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/tensor.h"
#include "dynamics/spaceex/private/priv.h"
#include "global/oracle/expr_program.h"
#include "global/oracle/oracle_testing.h"
#include "spaceex_oracle_testing.h"
#include "testing.h"

#include <optional>
#include <string>
#include <vector>

using namespace cora::dynamics;
using cora::Json;
using test::spaceex::Expr;
using test::spaceex::Program;
namespace oracle = test::oracle;
namespace spaceex = test::spaceex;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The oracle's split of the expressions f with the states and the inputs.
Json aux_split(const std::vector<Expr> &f, const std::vector<int> &states,
               const std::vector<int> &inputs) {
    Program p;
    const Json fs = spaceex::steps(p, f);
    Json request = spaceex::request("global.exprAffine", p);
    request.set("f", fs)
        .set("states", spaceex::integers(states))
        .set("inputs", spaceex::integers(inputs));
    return cora::lean::call(request);
}

/// The matrices of the flow and the outputs of a linear system are the oracle's.
void aux_check(const std::string &name, const LinearSys &sys, const std::vector<Expr> &f,
               const std::vector<Expr> &y, const std::vector<int> &states,
               const std::vector<int> &inputs) {
    const Json F = aux_split(f, states, inputs);
    test::check(F.at("affine").boolean, name + ": the flow is affine");
    test::check(spaceex::equal(sys.A(), F.at("A")), name + ": A");
    if (!inputs.empty()) {
        test::check(sys.B().has_value() && spaceex::equal(*sys.B(), F.at("B")), name + ": B");
    }
    if (sys.c()) {
        test::check(spaceex::equal(*sys.c(), F.at("c")), name + ": c");
    } else {
        for (const Json &x : F.at("c").items) {
            test::check(x.text == cora::lean::Tensor::encode(0.0), name + ": no offset");
        }
    }
    // the outputs, if there are any
    if (y.empty()) {
        return;
    }
    const Json Y = aux_split(y, states, inputs);
    test::check(Y.at("affine").boolean && sys.C() && spaceex::equal(*sys.C(), Y.at("A")),
                name + ": C");
    if (sys.D()) {
        test::check(spaceex::equal(*sys.D(), Y.at("B")), name + ": D");
    }
    if (sys.k()) {
        test::check(spaceex::equal(*sys.k(), Y.at("c")), name + ": k");
    }
}

/// One component with states x, v (variables 0, 1), input u (2) and output y (3).
Component aux_component(oracle::Random &rnd) {
    const auto c = [&] { return Expr(rnd.uniform(0.1, 2.0)); };
    const Expr x = Expr::var(0), v = Expr::var(1), u = Expr::var(2);
    // sums, products and quotients with numbers, a variable twice and one that cancels
    Mode mode{"l",
              {0},
              {{0, v * c() + c() * v - x / c() + u * c() - c(), {}},
               {1, -(x * c()) - c() * (v - u) + x - x + c() * c() + sin(c()), {}}},
              {},
              {},
              {}};
    const Expr y = c() * x - v / c() + (u + c()) * c();
    return {{"s", {"s"}, {{"l"}}, {0, 1, 2, 3}, {mode}, {}, false}, {0, 1}, {2}, {3}, {{y}}};
}

/// The linear system of a location.
const LinearSys &aux_flow(const Location &l) { return std::get<LinearSys>(l.flow()); }

/// A component alone.
void aux_single(oracle::Random &rnd) {
    const Component c = aux_component(rnd);
    const Names names{{"x", "v", "u", "y"}};
    const SpaceExModel model = priv_formalize({c}, names, "m", false);
    const auto &f = c.automaton.modes.front().flow;
    aux_check("one component", std::get<LinearSys>(model.system), {f[0].value, f[1].value},
              {*c.output[0][0]}, {0, 1}, {2});
}

/// The product of two components: one automaton over all states.
void aux_flat(oracle::Random &rnd) {
    const auto c = [&] { return Expr(rnd.uniform(0.1, 2.0)); };
    const Expr x = Expr::var(0), z = Expr::var(1), u = Expr::var(2);
    const Expr fx = c() * x + c() * z - u / c(), fz = c() * (x - z) + c();
    const Instance a{"a", {"a"}, {{"l"}}, {0}, {{"l", {0}, {{0, fx, {}}}, {}, {}, {}}}, {}, true};
    const Instance b{"b", {"b"}, {{"l"}}, {1}, {{"l", {0}, {{1, fz, {}}}, {}, {}, {}}}, {}, true};
    // their product, formalized as one component
    const Instance both = priv_product({a, b});
    const Component flat{both, {0, 1}, {2}, {}, {{}}};
    const Names names{{"x", "z", "u"}};
    const SpaceExModel model = priv_formalize({flat}, names, "m", false);
    // one location without jumps: a continuous system
    aux_check("flat product", std::get<LinearSys>(model.system), {fx, fz}, {}, {0, 1}, {2});
}

/// Two parallel components: the second reads the output of the first.
void aux_parallel(oracle::Random &rnd) {
    const auto c = [&] { return Expr(rnd.uniform(0.1, 2.0)); };
    const Expr x = Expr::var(0), u = Expr::var(1), y = Expr::var(2), z = Expr::var(3);
    const Expr fx = c() * u - x * c() + c(), out = c() * x + u / c() - c();
    const Expr fz = c() * y - c() * z;
    const Component a{
        {"a", {"a"}, {{"l"}}, {0, 1, 2}, {{"l", {0}, {{0, fx, {}}}, {}, {}, {}}}, {}, true},
        {0},
        {1},
        {2},
        {{out}}};
    const Component b{
        {"b", {"b"}, {{"l"}}, {2, 3}, {{"l", {0}, {{3, fz, {}}}, {}, {}, {}}}, {}, true},
        {3},
        {2},
        {},
        {{}}};
    // the model of the two, one system each
    const Names names{{"x", "u", "y", "z"}};
    const SpaceExModel model = priv_formalize({a, b}, names, "m", false);
    const auto &system = std::get<ParallelHybridAutomaton>(model.system);
    const auto &parts = system.components();
    aux_check("first of two", aux_flow(parts[0].locations().front()), {fx}, {out}, {0}, {1});
    aux_check("second of two", aux_flow(parts[1].locations().front()), {fz}, {}, {3}, {2});
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("global.exprAffine", [](oracle::Random &rnd) {
        for (int i = 0; i < 5; ++i) {
            aux_single(rnd);
            aux_flat(rnd);
            aux_parallel(rnd);
        }
        // a flow that is not affine as written
        const Expr x = Expr::var(0);
        test::check(!aux_split({x * x}, {0}, {}).at("affine").boolean && !priv_affine(x * x),
                    "x * x is not affine");
    });
    return test::finish("lean spaceex matrices");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
