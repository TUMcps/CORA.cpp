// test_lean_nonlin_das_sys_reach - the steps of a differential-algebraic system against the oracle
//
// The oracle's nonlinDASys.reach (reachLoopFloat) is priv_dae_step at nearest, bit for bit: with
// the points and matrices that CORA.cpp proposed for its steps, the relation of the first one and
// the same start set, it computes the sets over and at the end of every step, the algebraic
// variables of both, the boxes and the two bounds. NonlinDASys::init_reach, post and reach are
// those steps bit for bit. A decomposition is taken or refused as by the oracle's
// nonlinDASys.checkDecomposition.

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   25-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff, Mark Wetzlinger
// CORA: contDynamics/@nonlinDASys/linReach.m
// CORA: contDynamics/@nonlinDASys/private/priv_linError_mixed_noInt.m
// CORA: contDynamics/@nonlinDASys/private/priv_linError_mixed_noInt_comp.m
// ORACLE: contDynamics/@contDynamics/reach.m
// ORACLE: contDynamics/@nonlinDASys/initReach.m
// ORACLE: contDynamics/@nonlinDASys/linReach.m
// ORACLE: contDynamics/@nonlinDASys/post.m
// ORACLE: contDynamics/@nonlinDASys/private/priv_linError_mixed_noInt.m
// ORACLE: contDynamics/@nonlinDASys/private/priv_linError_mixed_noInt_comp.m
// ORACLE: coracpp/nonlinDASys/reach

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlin_das_sys/algorithms/dae_linearization.h"
#include "cora/dynamics/nonlin_das_sys/nonlin_das_sys.h"
#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/nonlin_das_sys/private/priv.h"
#include "global/horizon_step.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <iostream>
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

/// NonlinDASys::init_reach, post and reach against the steps that the oracle agrees with.
void aux_compare_public(const std::string &what, const NonlinDASys &sys,
                        const ReachProblem<> &problem, const Tensor &u_trans,
                        const std::vector<DaeStep> &mine, const alg::DaeLinearization &alg) {
    DaeStep step = sys.init_reach(problem, alg);
    const ReachSet<> R = sys.reach(problem, alg);
    test::check(R.time_interval.size() == mine.size(), what + ": reach has the same steps");
    for (std::size_t k = 0; k < mine.size(); ++k) {
        const std::string at = what + " step " + std::to_string(k + 1);
        if (k > 0) {
            step = sys.post(step, problem, u_trans, alg);
        }
        test::check(aux_same(step.time_interval, mine[k].time_interval) &&
                        aux_same(step.time_point, mine[k].time_point),
                    at + ": init_reach and post");
        test::check(k < R.time_interval.size() &&
                        aux_same(R.time_interval[k], mine[k].time_interval) &&
                        aux_same(R.time_point[k + 1], mine[k].time_point),
                    at + ": reach");
    }
}

/// CORA.cpp's steps and the oracle's over `steps` steps of dt from R0, U and the constant input.
void aux_compare(const std::string &what, const System &s, const Zonotope &R0,
                 const Tensor &y_guess, const std::optional<Zonotope> &U, const Tensor &u_trans,
                 int steps, const alg::DaeLinearization &options) {
    // the steps of reach: their step size reaches the horizon exactly
    const double t_final = steps * options.time_step;
    const alg::DaeLinearization alg = on_horizon(options, t_final);
    const NonlinDASys &sys = s.sys;
    const int64_t n = sys.dim(), p = sys.constraint_dim(), m = sys.input_dim();
    // CORA.cpp's steps with their points
    const Tensor u_star = U ? U->center() + u_trans : u_trans;
    Tensor y0 = sys.consistent_initial_state(R0.center(), y_guess, u_star).expand_dims(-1);
    Zonotope R = R0;
    Tensor ex = R0.center().expand_dims(-1).zeros_like(), ey = y0.zeros_like();
    std::optional<DaeRelation> rel;
    std::vector<DaeStep> mine;
    Json points = Json::array();
    std::optional<DaeRelation> first;
    for (int k = 0; k < steps; ++k) {
        const DaePoint P = priv_dae_point(sys, R, y0, U, u_trans, alg.time_step);
        if (!rel) {
            rel = priv_dae_start(sys, P, R, U, u_trans);
            first = *rel;
        }
        mine.push_back(priv_dae_step(sys, P, R, *rel, ex, ey, U, u_trans, alg));
        points.push(aux_point(P, n, p));
        R = mine.back().time_point;
        rel = mine.back().relation;
        ex = mine.back().error_x;
        ey = mine.back().error_y;
        y0 = mine.back().algebraic.center().expand_dims(-1);
    }
    // the public calls, the constant input among the data of the problem
    ReachProblem<> problem;
    problem.initial_set = R0;
    problem.y0_guess = y_guess;
    problem.input_set = U;
    if (m > 0) {
        problem.input = u_trans;
    }
    problem.t_final = t_final;
    aux_compare_public(what, sys, problem, u_trans, mine, alg);
    // the request
    const auto [f, g] = aux_rows(s);
    const Zonotope Uz = U ? *U + u_trans : Zonotope(u_trans, u_trans.zeros_like({0, m}));
    Json request = Json::object()
                       .set("op", "nonlinDASys.reach")
                       .set("dtype", cora::lean::dtype())
                       .set("n", n)
                       .set("p", p)
                       .set("m", m)
                       .set("f", aux_trees(f, n + p))
                       .set("g", aux_trees(g, n + p))
                       .set("tuning", int64_t(53))
                       .set("X0", aux_wire(R0))
                       // the relation of the first step, then the point of every step
                       .set("relation", Json::object()
                                            .set("xStar", aux_wire(first->x.expand_dims(-1)))
                                            .set("yStar", aux_wire(first->y.expand_dims(-1)))
                                            .set("S", aux_wire(first->S))
                                            .set("lo", aux_wire(first->w.inf().expand_dims(-1)))
                                            .set("hi", aux_wire(first->w.sup().expand_dims(-1))))
                       .set("timeStep", cora::lean::Tensor::encode(alg.time_step))
                       .set("taylorTerms", int64_t(alg.taylor_terms))
                       .set("zonotopeOrder", int64_t(alg.zonotope_order))
                       .set("points", std::move(points));
    if (m > 0) {
        request.set("U", aux_wire(Uz));
    }
    // the sets of every step, bit for bit
    const cora::lean::Reply reply{cora::lean::dtype(), cora::lean::call(request)};
    const std::vector<cora::lean::Reply> theirs = reply.list("steps");
    test::check(theirs.size() == mine.size(), what + ": the same steps");
    for (std::size_t k = 0; k < theirs.size() && k < mine.size(); ++k) {
        const std::string at = what + " step " + std::to_string(k + 1);
        const auto zono = [&](const char *key) {
            return theirs[k].get<cora::lean::Zonotope>(key).gather().first;
        };
        const auto vec = [&](const char *key) {
            return theirs[k].get<cora::lean::Tensor>(key).gather().squeeze(-1);
        };
        test::check(oracle::agree(at + ": the set over it", mine[k].time_interval,
                                  cora::lean::Zonotope(zono("timeInterval"))),
                    at + ": the set over the step");
        test::check(oracle::agree(at + ": the set at its end", mine[k].time_point,
                                  cora::lean::Zonotope(zono("timePoint"))),
                    at + ": the set at its end");
        test::check(oracle::agree(at + ": algebraic", mine[k].algebraic,
                                  cora::lean::Zonotope(zono("algebraicInterval"))),
                    at + ": y over the step");
        // y at the end of the step, the box of w and the two bounds
        const Zonotope end = priv_dae_algebraic(mine[k].relation, mine[k].time_point);
        test::check(oracle::agree(at + ": algebraic at the end", end,
                                  cora::lean::Zonotope(zono("algebraicPoint"))),
                    at + ": y at its end");
        oracle::check(at + ".lo", mine[k].relation.w.inf(), cora::lean::Tensor(vec("lo")));
        oracle::check(at + ".hi", mine[k].relation.w.sup(), cora::lean::Tensor(vec("hi")));
        oracle::check(at + ".abstrerrX", mine[k].error_x.squeeze(-1),
                      cora::lean::Tensor(vec("abstrerrX")));
        oracle::check(at + ".abstrerrY", mine[k].error_y.squeeze(-1),
                      cora::lean::Tensor(vec("abstrerrY")));
    }
    std::cout << "  " << what << ": " << theirs.size() << " steps\n";
}

/// x' = y, 0 = y - x^2.
System square_system() {
    return aux_system(1, 0, 1, [](const Vars &x, const Vars &y, const Vars &) {
        return std::pair{Vars{y[0]}, Vars{y[0] - x[0] * x[0]}};
    });
}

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

/// x' = 1 + y / 100, 0 = y + y^2 / 10 - exp(4 x): y grows over a long step by more than the margin
/// of its box, and the bound of y depends on that box.
System growing_system() {
    return aux_system(1, 0, 1, [](const Vars &x, const Vars &y, const Vars &) {
        return std::pair{Vars{0.01 * y[0] + 1}, Vars{y[0] + 0.1 * y[0] * y[0] - exp(4 * x[0])}};
    });
}

/// A two-bus power flow with trigonometric equations and a load input.
System flow_system() {
    return aux_system(2, 1, 2, [](const Vars &x, const Vars &y, const Vars &u) {
        return std::pair{Vars{x[1], -0.5 * x[1] + 1.0 - y[1] * sin(x[0] - y[0]) * 2.0},
                         Vars{y[1] * sin(y[0] - x[0]) * 2.0 + u[0],
                              y[1] * y[1] * 2.0 - y[1] * cos(y[0] - x[0]) * 2.0 + 0.2}};
    });
}

/// Whether CORA.cpp takes the decomposition: its check raises before anything is computed.
bool aux_taken(const DaeDecomposition &dec) {
    const System s = input_system();
    ReachProblem<> problem;
    problem.initial_set = Zonotope(Tensor::from_data({0.3, 0.5}, {2}),
                                   Tensor::from_data({0.02, 0.0, 0.0, 0.01}, {2, 2}));
    problem.y0_guess = Tensor::from_data({0.2, 0.1}, {2});
    problem.input_set = Zonotope(Tensor::from_data({0.1}, {1}), Tensor::from_data({0.02}, {1, 1}));
    problem.input = Tensor::from_data({0.25}, {1});
    problem.t_final = 0.01;
    try {
        s.sys.init_reach(problem, alg::DaeLinearization{.time_step = 0.01}, &dec);
    } catch (const std::exception &error) {
        const std::string what = error.what();
        return what.find("owned by no subsystem") == std::string::npos &&
               what.find("needs subsystems") == std::string::npos;
    }
    return true;
}

/// The check of a decomposition is the oracle's (nonlinDASys.checkDecomposition): the same
/// selections are taken and refused (the wire carries no NaN and no infinity).
void aux_check_decomposition() {
    // one equation per subsystem; the selections X of the states and Y of the constraints are given
    const System part = aux_system(1, 1, 1, [](const Vars &x, const Vars &y, const Vars &u) {
        return std::pair{Vars{y[0]}, Vars{y[0] - x[0] * u[0]}};
    });
    const auto compare = [&](const std::string &what, const std::vector<std::vector<double>> &X,
                             const std::vector<std::vector<double>> &Y) {
        DaeDecomposition dec{{}, Tensor::zeros({1})};
        Json subsystems = Json::array();
        for (std::size_t i = 0; i < X.size(); ++i) {
            const Tensor Xi = aux_matrix(X[i], 1, 2), Yi = aux_matrix(Y[i], 1, 2),
                         Uv = aux_matrix({0.0}, 1, 1), Uy = aux_matrix({0.0, 1.0}, 1, 2),
                         Uu = aux_matrix({0.0}, 1, 1);
            // CORA.cpp's subsystem
            dec.subsystems.push_back({part.sys, Xi, Yi, Uv, Uy, Uu});
            subsystems.push(Json::object()
                                // the same selections on the wire
                                .set("X", aux_wire(Xi))
                                .set("Y", aux_wire(Yi))
                                // the states and constraints
                                .set("Uv", aux_wire(Uv))
                                .set("Uy", aux_wire(Uy))
                                // the inputs
                                .set("Uu", aux_wire(Uu)));
        }
        // the request of the whole system
        const Json request =
            Json::object()
                .set("op", "nonlinDASys.checkDecomposition")
                .set("dtype", cora::lean::dtype())
                .set("n", int64_t(2))
                .set("p", int64_t(2))
                .set("m", int64_t(1))
                .set("decomposition", Json::object()
                                          .set("vGen", aux_wire(aux_column({0.0})))
                                          .set("subsystems", std::move(subsystems)));
        const cora::lean::Reply reply{cora::lean::dtype(), cora::lean::call(request)};
        test::check(aux_taken(dec) == reply.get<bool>("accepted"), what);
    };
    const std::vector<std::vector<double>> own{{1.0, 0.0}, {0.0, 1.0}};
    compare("each owns one", own, own);
    compare("negative and tiny entries", {{-1.0, 0.0}, {0.0, 0x1p-1074}}, own);
    compare("one owns both", {{1.0, 1.0}}, {{0.5, -0.5}});
    compare("a state unowned", {{1.0, 0.0}, {1.0, -0.0}}, own);
    compare("a constraint unowned", own, {{0.0, 1.0}, {0.0, 1.0}});
    compare("the first constraint unowned", own, {{-0.0, 1.0}, {0.0, 2.0}});
    compare("no subsystem", {}, {});
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("nonlinDASys.checkDecomposition",
                [](oracle::Random &) { aux_check_decomposition(); });
    oracle::run("nonlinDASys.reach", [](oracle::Random &) {
        aux_compare("square", square_system(),
                    Zonotope(Tensor::from_data({0.4}, {1}),
                             Tensor::from_data({0.02, 0.005, -0.003}, {3, 1})),
                    Tensor::from_data({0.0}, {1}), std::nullopt, Tensor::zeros({0}), 3,
                    {.time_step = 0.01, .zonotope_order = 1});
        aux_compare("inputs", input_system(),
                    Zonotope(Tensor::from_data({0.3, 0.5}, {2}),
                             Tensor::from_data({0.02, 0.0, 0.004, 0.008, 0.0, 0.012}, {3, 2})),
                    Tensor::from_data({0.2, 0.1}, {2}),
                    Zonotope(Tensor::from_data({0.1}, {1}), Tensor::from_data({0.02}, {1, 1})),
                    Tensor::from_data({0.25}, {1}), 4, {.time_step = 0.02, .zonotope_order = 3});
        // the bound of y over the first pass leaves the box the states were computed with
        aux_compare("growing", growing_system(),
                    Zonotope(Tensor::from_data({0.0}, {1}), Tensor::from_data({0.01}, {1, 1})),
                    Tensor::from_data({1.0}, {1}), std::nullopt, Tensor::zeros({0}), 3,
                    {.time_step = 0.2, .zonotope_order = 3});
        // the branch of the guess, and trigonometric equations
        aux_compare("circle, lower branch", circle_system(),
                    Zonotope(Tensor::from_data({0.6}, {1}), Tensor::from_data({0.01}, {1, 1})),
                    Tensor::from_data({-0.8}, {1}), std::nullopt, Tensor::zeros({0}), 3,
                    {.time_step = 0.02, .zonotope_order = 4});
        aux_compare("power flow", flow_system(),
                    Zonotope(Tensor::from_data({0.5, 0.0}, {2}),
                             Tensor::from_data({0.01, 0.0, 0.0, 0.02}, {2, 2})),
                    Tensor::from_data({0.0, 1.0}, {2}),
                    Zonotope(Tensor::from_data({0.5}, {1}), Tensor::from_data({0.01}, {1, 1})),
                    Tensor::zeros({1}), 5, {.time_step = 0.02, .zonotope_order = 5});
    });
    return test::finish("DAE reach against the oracle");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
