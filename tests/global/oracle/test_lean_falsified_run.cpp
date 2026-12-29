// test_lean_falsified_run - the runs that falsify finds, proved by the oracle
//
// While results are checked, falsify returns a run only if priv_refuted_run proves its violation.
// The oracle proves the same runs: linearSysDT.falsifyRun exactly, nonlinearSysDT.falsifyRun by the
// boxes of the run and nonlinearSys.falsifyRun, for linear systems too, by the reach from the start
// state. Both agree at every step of the runs, on sets whose bounds the runs pass, and the start
// state and the inputs lie in their sets without any tolerance (polytope.provedPoints).

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@linearSys/falsify.m [one-sided]
// ORACLE: contDynamics/@linearSysDT/falsify.m [one-sided]
// ORACLE: contDynamics/@nonlinearSys/falsify.m [one-sided]
// ORACLE: contDynamics/@nonlinearSysDT/falsify.m [one-sided]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "constructor_testing.h"
#include "cora/dynamics/dynamics/falsify.h"
#include "cora/dynamics/linear_sys/falsify.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/nonlinear_sys/algorithms/linearization.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/dynamics/nonlinear_sys_dt/nonlinear_sys_dt.h"
#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/linprog.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/scalars.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/specification/specification.h"
#include "dynamics/dynamics/private/priv_refuted_run.h"
#include "oracle_testing.h"
#include "sets/polytope/private/priv.h"
#include "testing.h"
#include "verdict_testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using namespace cora::sets;
using cora::specification::Specification;
using cora::tensor::Expr;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The requests ------------------------------------------------------------------------------------

using Rows = std::vector<std::vector<double>>;
using Vars = std::vector<Expr>;

/// A tensor on the wire, and a vector as a column.
Json aux_wire(const Tensor &x) { return lean::Wire(lean::Tensor(x)).json; }
Json aux_column(const std::vector<double> &v) {
    return aux_wire(Tensor::from_data(v, {int64_t(v.size()), 1}));
}

/// The trees of the rows over n states and the inputs.
Json aux_trees(const std::vector<Expr> &rows, int64_t n) {
    Json out = Json::array();
    for (const Expr &e : rows) {
        out.push(Json::parse(e.to_json(int(n), [](double x) { return lean::Tensor::encode(x); })));
    }
    return out;
}

/// The run and the set, as every op reads them.
Json aux_request(const std::string &op, const HeldRun &run, const RefutedSet &set) {
    Json u = Json::array();
    for (const std::vector<double> &row : run.u) {
        u.push(aux_column(row));
    }
    return Json::object()
        .set("op", op)
        .set("dtype", lean::dtype())
        .set("m", int64_t(run.u.front().size()))
        .set("H", oracle::rows_of(set.H))
        .set("unsafe", set.unsafe)
        .set("x0", aux_column(run.x0.data()))
        .set("u", u);
}

bool aux_answer(const Json &request) {
    return lean::Reply{lean::dtype(), lean::call(request)}.get<bool>("value");
}

/// The answer for a system by its trees; the lengths of the steps in continuous time.
bool aux_answer(const std::vector<Expr> &f, const std::vector<Expr> &g, const HeldRun &run,
                const RefutedSet &set) {
    const int64_t n = run.x0.numel();
    Json request =
        aux_request(run.dt.empty() ? "nonlinearSysDT.falsifyRun" : "nonlinearSys.falsifyRun", run,
                    set)
            .set("n", n)
            .set("p", int64_t(53))
            .set("f", aux_trees(f, n))
            .set("g", aux_trees(g, n));
    if (!run.dt.empty()) {
        const alg::Linearization alg = priv_refuting_reach();
        request.set("timeSteps", lean::wire_scalars(run.dt))
            .set("taylorTerms", int64_t(alg.taylor_terms))
            .set("zonotopeOrder", int64_t(alg.zonotope_order))
            .set("linearStep", "closedForm");
    }
    return aux_answer(request);
}

/// The answer for a linear system in discrete time.
bool aux_answer(const LinearSysDT &sys, const HeldRun &run, const RefutedSet &set) {
    Json request = aux_request("linearSysDT.falsifyRun", run, set)
                       .set("A", aux_wire(sys.A()))
                       .set("C", aux_wire(sys.C() ? *sys.C() : sys.A().eye_like()));
    // the matrices and vectors that the system has
    const std::vector<std::pair<const char *, std::optional<Tensor>>> rest{
        {"B", sys.B()}, {"D", sys.D()}, {"c", sys.c()}, {"k", sys.k()}};
    for (const auto &[name, M] : rest) {
        if (M) {
            request.set(name, aux_wire(M->ndim() == 1 ? M->expand_dims(-1) : *M));
        }
    }
    return aux_answer(request);
}


// The comparisons ---------------------------------------------------------------------------------

/// The sets whose bound y_0 lies at the value and beside it: to stay out of what is above, and to
/// stay in what is below.
std::vector<RefutedSet> aux_sets(double value, int64_t q) {
    std::vector<RefutedSet> out;
    for (const double bound : {value - 0.125, value, value + 0.125}) {
        std::vector<double> a(std::size_t(q), 0.0);
        a.front() = 1.0;
        const Polytope below(Tensor::from_data(a, {1, q}), Tensor({bound}));
        a.front() = -1.0;
        const Polytope above(Tensor::from_data(a, {1, q}), Tensor({-bound}));
        out.push_back({priv_host_h(above.constraints()), true});
        out.push_back({priv_host_h(below.constraints()), false});
    }
    return out;
}

/// The points lie in the box, without a tolerance.
void aux_inside(const std::string &what, const Interval &box, const Rows &points) {
    const Json P = lean::ask("polytope.provedPoints",
                             {{"P", lean::Wire(oracle::rows_of(Polytope(box)), oracle::dtype())},
                              {"tol", lean::Wire(lean::wire_scalar(0.0), oracle::dtype())},
                              {"points", lean::Wire(lean::wire_rows(points), oracle::dtype())}})
                       .get<Json>("P");
    test::check(P.kind != Json::Kind::null, what);
}

/// A system, how a run of its result is held to step k, and both proofs of it.
struct Case {
    std::string name;
    int64_t outputs;
    std::function<FalsifyResult(const FalsifyProblem &, const std::vector<Specification> &)>
        falsify;
    std::function<HeldRun(const FalsifyRun &, double t)> held;
    std::function<bool(const HeldRun &, const RefutedSet &)> mine, theirs;
};

/// The run that falsify returns starts and moves in its sets, and both prove the same of it.
void aux_case(const Case &c, const Interval &R0, const Interval &U, double step, double bound) {
    FalsifyProblem p;
    p.initial_set = R0;
    p.input_set = U;
    p.t_final = 1.0;
    const double far = 1000.0;
    std::vector<double> lo(std::size_t(c.outputs), -far), hi(std::size_t(c.outputs), far);
    lo.front() = bound;
    const FalsifyResult r =
        c.falsify(p, {Specification::unsafe_set(Interval(test::vec(lo), test::vec(hi)))});
    test::check(r.falsified, c.name + ": falsified");
    // the start state and the inputs
    aux_inside(c.name + ": the start state", R0, {r.run.x0.data()});
    Rows inputs;
    for (int64_t k = 0; k < r.run.u.size(0); ++k) {
        inputs.push_back(r.run.u.slice(0, k, k + 1).data());
    }
    aux_inside(c.name + ": the inputs", U, inputs);
    // the violation at some step end, and the same answers at each, on bounds beside its value
    bool violated = false;
    for (int k = 1; double(k) * step <= 1.0 + 1e-9; ++k) {
        const HeldRun run = c.held(r.run, double(k) * step);
        violated =
            violated ||
            c.mine(run,
                   {priv_host_h(Polytope(Interval(test::vec(lo), test::vec(hi))).constraints()),
                    true});
        for (const RefutedSet &set : aux_sets(bound, c.outputs)) {
            const bool mine = c.mine(run, set);
            test::check(mine == c.theirs(run, set),
                        c.name + " step " + std::to_string(k) + ": the same answer");
        }
    }
    test::check(violated, c.name + ": a violation at a step end");
}


// The systems -------------------------------------------------------------------------------------

/// The first k + 1 inputs of a run in discrete time.
HeldRun aux_first(const FalsifyRun &run, std::size_t k) {
    HeldRun out{run.x0, {}};
    for (std::size_t i = 0; i <= k; ++i) {
        const int64_t j = std::min(int64_t(i), run.u.size(0) - 1);
        out.u.push_back(run.u.slice(0, j, j + 1).data());
    }
    return out;
}

/// A random system in discrete time with an output, and a nonlinear one.
void aux_discrete(oracle::Random &rnd) {
    const Interval R0(test::vec({0.75, -0.25}), test::vec({1.25, 0.25}));
    const Interval U(test::vec({-1.0}), test::vec({1.0}));
    const auto step = [](double dt) {
        return [dt](const FalsifyRun &r, double t) {
            return aux_first(r, std::size_t(std::lround(t / dt)));
        };
    };
    const Tensor A = Tensor({{1.0, 0.25}, {-0.25, 0.875}}) + rnd.matrix(2, 2) * 0.01;
    const LinearSysDT sys(A, Tensor({{0.0}, {0.25}}), test::vec({0.01, 0.0}),
                          Tensor({{1.0, 0.0}, {1.0, 1.0}}), Tensor({{0.0}, {0.5}}),
                          test::vec({0.0, 0.1}), std::nullopt, std::nullopt, 0.125);
    aux_case({"linear", 2, [&](const auto &p, const auto &s) { return falsify(sys, p, s); },
              step(0.125),
              [&](const HeldRun &r, const RefutedSet &s) { return priv_refuted_run(sys, r, s); },
              [&](const HeldRun &r, const RefutedSet &s) { return aux_answer(sys, r, s); }},
             R0, U, 0.125, 1.25);
    // a pendulum in steps, the output its state
    const double a = rnd.uniform(0.9, 1.1);
    const NonlinearSysDT map(
        [a](const Vars &x, const Vars &u) {
            return Vars{x[0] + 0.125 * x[1], x[1] - 0.125 * a * sin(x[0]) + 0.125 * u[0]};
        },
        2, 1, 0.125);
    const std::vector<Expr> &f = map.state_equation().expressions();
    const std::vector<Expr> &g = map.output_equation().expressions();
    aux_case({"nonlinear", 2, [&](const auto &p, const auto &s) { return falsify(map, p, s); },
              step(0.125),
              [&](const HeldRun &r, const RefutedSet &s) { return priv_refuted_run(f, g, r, s); },
              [&](const HeldRun &r, const RefutedSet &s) { return aux_answer(f, g, r, s); }},
             R0, U, 0.125, 1.25);
}

/// The same in continuous time.
void aux_continuous(oracle::Random &rnd) {
    const Interval R0(test::vec({0.75, -0.25}), test::vec({1.25, 0.25}));
    const Interval U(test::vec({-1.0}), test::vec({1.0}));
    const auto held = [](const NonlinearSys &flow) {
        return [&flow](const FalsifyRun &r, double t) {
            return priv_held_run(flow, r.x0, r.tu.data(), r.u.data(), 0.0, t, 1);
        };
    };
    const Tensor A = Tensor({{0.0, 1.0}, {-1.0, -0.125}}) + rnd.matrix(2, 2) * 0.01;
    const LinearSys sys(A, Tensor({{0.0}, {1.0}}), test::vec({0.1, 0.0}), Tensor({{1.0, 0.5}}),
                        Tensor({{0.25}}), test::vec({0.05}));
    const std::vector<Expr> f = priv_affine_rows(sys.A(), sys.B(), sys.c(), 2, 1);
    const std::vector<Expr> g = priv_affine_rows(sys.C(), sys.D(), sys.k(), 2, 1);
    const NonlinearSys linear([&](const Vars &, const Vars &) { return f; }, 2, 1);
    aux_case(
        {"linear flow", 1, [&](const auto &p, const auto &s) { return falsify(sys, p, s); },
         held(linear),
         [&](const HeldRun &r, const RefutedSet &s) { return priv_refuted_run(linear, g, r, s); },
         [&](const HeldRun &r, const RefutedSet &s) { return aux_answer(f, g, r, s); }},
        R0, U, 0.25, 1.5);
    // a pendulum, the output its state
    const double a = rnd.uniform(0.9, 1.1);
    const NonlinearSys flow(
        [a](const Vars &x, const Vars &u) { return Vars{x[1], -a * sin(x[0]) + u[0]}; }, 2, 1);
    const std::vector<Expr> x = priv_affine_rows(std::nullopt, std::nullopt, std::nullopt, 2, 0);
    FalsifyOptions options;
    options.time_step = 0.25;
    aux_case(
        {"nonlinear flow", 2,
         [&](const auto &p, const auto &s) { return falsify(flow, p, s, options); }, held(flow),
         [&](const HeldRun &r, const RefutedSet &s) { return priv_refuted_run(flow, x, r, s); },
         [&](const HeldRun &r, const RefutedSet &s) {
             return aux_answer(flow.expressions(), x, r, s);
         }},
        R0, U, 0.25, 1.375);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("nonlinearSys.falsifyRun")) {
        return test::finish("lean falsified run");
    }
    // the proofs on the backend pass too, where they are off by default
    const LinProgCheckScope checked("on");
    oracle::run("linearSysDT.falsifyRun", aux_discrete);
    oracle::run("nonlinearSys.falsifyRun", aux_continuous);
    return test::finish("lean falsified run");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
