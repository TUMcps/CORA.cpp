// test_lean_nonlin_das_sys_reach_adaptive - the adaptive reach of a DAE against the oracle
//
// The adaptive algorithm tunes the step size; every step it takes is a step of dae_linearization of
// that size, which the oracle's nonlinDASys.reach computes bit for bit from the same set, relation
// and errors, and then both sets are reduced as by its zonotope.reduce (adaptive). So the sets of
// the steps hold every solution whatever the tuning chooses.

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@nonlinDASys/private/priv_abstractionError_adaptive.m
// ORACLE: contDynamics/@nonlinDASys/linReach_adaptive.m
// ORACLE: contDynamics/@nonlinDASys/reach_adaptive.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlin_das_sys/algorithms/dae_linearization.h"
#include "cora/dynamics/nonlin_das_sys/algorithms/dae_linearization_adaptive.h"
#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/nonlin_das_sys/private/priv.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::tensor;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The requests ------------------------------------------------------------------------------------

using Vars = std::vector<Expr>;

/// A tensor or a zonotope on the wire.
Json aux_wire(const Tensor &x) { return cora::lean::Wire(cora::lean::Tensor(x)).json; }
Json aux_wire(const Zonotope &Z) { return cora::lean::Wire(cora::lean::Zonotope(Z)).json; }

Tensor aux_matrix(const std::vector<double> &v, int64_t rows, int64_t cols) {
    return Tensor::from_data(v, {rows, cols});
}

Tensor aux_column(const std::vector<double> &v) {
    return Tensor::from_data(v, {int64_t(v.size()), 1});
}

/// The trees of the rows over (x, y) and u.
Json aux_trees(const std::vector<Expr> &rows, int64_t d) {
    Json out = Json::array();
    for (const Expr &e : rows) {
        out.push(
            Json::parse(e.to_json(int(d), [](double x) { return cora::lean::Tensor::encode(x); })));
    }
    return out;
}

/// The point and the matrices of a step.
Json aux_point(const DaePoint &P, int64_t n, int64_t p) {
    return Json::object()
        .set("xStar", aux_wire(aux_column(P.xs)))
        .set("yStar", aux_wire(aux_column(P.ys)))
        .set("M", aux_wire(aux_matrix(P.M, n, p)))
        .set("N", aux_wire(aux_matrix(P.N, p, p)))
        .set("S", aux_wire(aux_matrix(P.S, p, n)));
}

/// The system, its functions of the states x, the algebraic variables y and the inputs u.
struct System {
    NonlinDASys sys;
    std::function<std::pair<Vars, Vars>(const Vars &, const Vars &, const Vars &)> rows;
};

System aux_system(
    int64_t n, int64_t m, int64_t p,
    const std::function<std::pair<Vars, Vars>(const Vars &, const Vars &, const Vars &)> &f) {
    const NonlinDASys sys(
        [f](const Vars &x, const Vars &y, const Vars &u) { return f(x, y, u).first; },
        [f](const Vars &x, const Vars &y, const Vars &u) { return f(x, y, u).second; }, n, m, p);
    return {sys, f};
}

/// The variables of the expressions: x, then y, then u.
std::pair<Vars, Vars> aux_rows(const System &s) {
    const int64_t n = s.sys.dim(), p = s.sys.constraint_dim(), m = s.sys.input_dim();
    Vars x, y, u;
    for (int64_t i = 0; i < n + p + m; ++i) {
        (i < n ? x : i < n + p ? y : u).push_back(Expr::var(int(i)));
    }
    return s.rows(x, y, u);
}

/// Whether two sets have the same numbers.
bool aux_same(const Zonotope &A, const Zonotope &B) {
    return A.center().data() == B.center().data() && A.generators().data() == B.generators().data();
}

/// The problem of a system, its constant input and its input set moved by it.
struct Case {
    std::string name;
    System system;
    ReachProblem<> problem;
};

Tensor aux_input_of(const Case &c) {
    return c.problem.input ? *c.problem.input : Tensor::zeros({c.system.sys.input_dim()});
}

/// The request of one step from what the pass started from.
Json aux_request(const Case &c, const DaePassRecord &pass,
                 const alg::DaeLinearizationAdaptive &alg) {
    const NonlinDASys &sys = c.system.sys;
    const int64_t n = sys.dim(), p = sys.constraint_dim(), m = sys.input_dim();
    const std::optional<Zonotope> &U = c.problem.input_set;
    const Tensor u = aux_input_of(c);
    const DaePoint P = priv_dae_point(sys, pass.R, pass.y, U, u, pass.time_step);
    const DaeRelation rel = pass.relation ? *pass.relation : priv_dae_start(sys, P, pass.R, U, u);
    const auto [f, g] = aux_rows(c.system);
    Json request = Json::object()
                       .set("op", "nonlinDASys.reach")
                       .set("dtype", cora::lean::dtype())
                       .set("n", n)
                       .set("p", p)
                       .set("m", m)
                       .set("f", aux_trees(f, n + p))
                       .set("g", aux_trees(g, n + p))
                       .set("tuning", int64_t(53))
                       .set("X0", aux_wire(pass.R))
                       // the relation at the start and the errors of the pass
                       .set("relation", Json::object()
                                            .set("xStar", aux_wire(rel.x.expand_dims(-1)))
                                            .set("yStar", aux_wire(rel.y.expand_dims(-1)))
                                            .set("S", aux_wire(rel.S))
                                            .set("lo", aux_wire(rel.w.inf().expand_dims(-1)))
                                            .set("hi", aux_wire(rel.w.sup().expand_dims(-1))))
                       .set("abstrerrX", aux_wire(pass.error_x))
                       .set("abstrerrY", aux_wire(pass.error_y))
                       .set("timeStep", cora::lean::Tensor::encode(pass.time_step))
                       .set("taylorTerms", int64_t(alg.taylor_terms))
                       .set("zonotopeOrder", int64_t(alg.zonotope_order));
    Json points = Json::array();
    points.push(aux_point(P, n, p));
    request.set("points", points);
    if (m > 0) {
        request.set("U", aux_wire(U ? *U + u : Zonotope(u, u.zeros_like({0, m}))));
    }
    return request;
}


// The comparisons ---------------------------------------------------------------------------------

/// The step of a pass is the oracle's.
void aux_compare_pass(const std::string &at, const DaePassRecord &pass, const Json &request) {
    const cora::lean::Reply reply{cora::lean::dtype(), cora::lean::call(request)};
    const cora::lean::Reply theirs = reply.list("steps").front();
    const auto same = [&](const char *key, const Zonotope &mine) {
        test::check(oracle::agree(
                        at + " " + key, mine,
                        cora::lean::Zonotope(theirs.get<cora::lean::Zonotope>(key).gather().first)),
                    at + ": " + key);
    };
    same("timeInterval", pass.step.time_interval);
    same("timePoint", pass.step.time_point);
    same("algebraicInterval", pass.step.algebraic);
    for (const auto &[key, mine] :
         {std::pair{"abstrerrX", pass.step.error_x}, std::pair{"abstrerrY", pass.step.error_y}}) {
        oracle::check(at + "." + key, mine.squeeze(-1),
                      cora::lean::Tensor(theirs.get<cora::lean::Tensor>(key).gather().squeeze(-1)));
    }
}

/// Every step of the reach is a recorded pass of its size that the oracle computes, reduced.
void aux_compare(const Case &c) {
    const alg::DaeLinearizationAdaptive alg;
    std::vector<DaePassRecord> passes;
    priv_dae_pass_record() = &passes;
    const ReachSet<> R = c.system.sys.reach(c.problem, alg);
    priv_dae_pass_record() = nullptr;
    const std::size_t K = R.time_interval.size();
    test::check(K > 1, c.name + ": more than one step");
    std::size_t at = 0;
    for (std::size_t k = 0; k < K; ++k) {
        const std::string name = c.name + " step " + std::to_string(k + 1);
        // the pass from the set of this step whose reduced sets are those of the reach
        const auto taken = [&](const DaePassRecord &pass) {
            return aux_same(pass.R, R.time_point[k]) &&
                   aux_same(pass.step.time_point.reduce_adaptive(alg.zeta_z),
                            R.time_point[k + 1]) &&
                   aux_same(pass.step.time_interval.reduce_adaptive(alg.zeta_z * 5),
                            R.time_interval[k]) &&
                   aux_same(pass.step.algebraic, R.algebraic[k]);
        };
        while (at < passes.size() && !taken(passes[at])) {
            ++at;
        }
        test::check(at < passes.size(), name + ": a pass of the tuning");
        if (at == passes.size()) {
            return;
        }
        const DaePassRecord &pass = passes[at];
        aux_compare_pass(name, pass, aux_request(c, pass, alg));
        // the reductions
        for (const auto &[Z, share] : {std::pair{pass.step.time_point, alg.zeta_z},
                                       std::pair{pass.step.time_interval, alg.zeta_z * 5}}) {
            test::check(oracle::agree(name + " reduce", Z.reduce_adaptive(share),
                                      lean::Zonotope(Z).reduce_adaptive(share)),
                        name + ": the reduction");
        }
    }
}


// The systems -------------------------------------------------------------------------------------

/// x1' = y1 + u, x2' = -x1 y2, 0 = y1 - x2^2 - u, 0 = y2 + y1 - x1.
System input_system() {
    return aux_system(2, 1, 2, [](const Vars &x, const Vars &y, const Vars &u) {
        return std::pair{Vars{y[0] + u[0], -1 * x[0] * y[1]},
                         Vars{y[0] - x[1] * x[1] - u[0], y[1] + y[0] - x[0]}};
    });
}

/// A circle 0 = y^2 + x^2 - 1 with x' = -y: the branch of the guess.
System circle_system() {
    return aux_system(1, 0, 1, [](const Vars &x, const Vars &y, const Vars &) {
        return std::pair{Vars{-1 * y[0]}, Vars{y[0] * y[0] + x[0] * x[0] - 1}};
    });
}

/// The cases: a set with an input set and a constant input, and a branch of a circle.
void aux_cases(oracle::Random &rnd) {
    const double x = rnd.uniform(0.25, 0.35);
    aux_compare({"inputs",
                 input_system(),
                 {.initial_set = Zonotope(test::vec({x, 0.5}), Tensor({{0.02, 0.0}, {0.0, 0.01}})),
                  .input_set = Zonotope(test::vec({0.1}), Tensor({{0.02}})),
                  .t_final = 0.5,
                  .input = test::vec({0.25}),
                  .y0_guess = test::vec({0.2, 0.1})}});
    aux_compare({"circle",
                 circle_system(),
                 {.initial_set = Zonotope(test::vec({0.5 * x}), Tensor({{0.01}})),
                  .t_final = 0.25,
                  .y0_guess = test::vec({-0.8})}});
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("nonlinDASys.reach", aux_cases);
    return test::finish("adaptive DAE reach against the oracle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
