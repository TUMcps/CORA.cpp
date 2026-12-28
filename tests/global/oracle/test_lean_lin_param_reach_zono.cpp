// test_lean_lin_param_reach_zono - reach of a linear parametric system against CORALean
//
// LinParamSys::reach for a matrix zonotope with one generator and constant parameters (CORALean's
// LinParamSys.reachZonoFloat, theorem reachZonoFloat_outer): every time-interval set, the matrix
// exponential of expm_one_param inside it, bit for bit at nearest. CORALean keeps the interval part
// of the first window apart; CORA.cpp turns it into one generator per coordinate (absorbError), the
// same here on the oracle's set; the later windows have none. The sets at the ends of the steps are
// the reply's timePoint (the same theorem). The last case is a prefix (4 steps, order 20) of the
// platoon of PLAA01, as the oracle takes seconds per step at the benchmark's order 400.
// Inside it run the terms of e^{A dt}, |beta| <= 1 (MatExp.exp_mem_expmOneParam).

// Authors:       Claude Sonnet 5.6
// Written:       23-December-2026
// Last update:   25-December-2026
// Reviewed:      ---

// ORACLE: contDynamics/@contDynamics/reach.m
// ORACLE: contDynamics/@linParamSys/initReach.m
// ORACLE: contDynamics/@linParamSys/private/priv_mappingMatrix.m
// ORACLE: contDynamics/@linParamSys/post.m
// ORACLE: matrixSet/@matZonotope/expmOneParam.m
// ORACLE: coracpp/linParamSys/time_points
// ORACLE: coracpp/matZonotope/expm_one_param_terms

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/lin_param_sys/lin_param_sys.h"
#include "cora/global/json.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/mat_zonotope.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::oracle::check;
using test::oracle::Random;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The oracle's set with its box turned into one generator per coordinate (absorbError).
Zonotope aux_absorbed(const lean::Zonotope &theirs) {
    const auto [Z, E] = theirs.gather();
    const Tensor lo = E.inf(), hi = E.sup();
    if ((lo.abs() + hi.abs()).max().item() == 0) {
        return Z;
    }
    const Tensor radius = (hi - lo) * 0.5;
    return Zonotope(Z.center() + (lo + hi) * 0.5,
                    Tensor::concat({Z.generators(), radius.expand_dims(-1).diag()}, -2));
}

/// The kind of the parameters on the wire.
lean::Wire varying(ParamType type) {
    return lean::Wire(Json(type == ParamType::varying ? "varying" : "constant"), "");
}

/// The public init_reach and post give the first two sets of reach, compared above.
void aux_public_steps(const std::string &name, const LinParamSys &sys, const Zonotope &X0,
                      const Zonotope &U, const alg::LinParamStandard &a, const ReachSet<> &mine) {
    const Tensor &u_trans = U.center();
    const LinParamStep first = sys.init_reach(X0, U - u_trans, u_trans, a);
    check(name + " init_reach", first.time_interval.generators(),
          mine.time_interval[0].generators());
    const LinParamStep second = sys.post(first, a);
    check(name + " post", second.time_interval.generators(), mine.time_interval[1].generators());
}

/// Reach of CORA.cpp and of the oracle over `steps` steps, bit for bit.
void aux_agree(const std::string &name, const Zonotope &A, const Tensor &B, const Tensor &c,
               const Zonotope &X0, const Zonotope &U, double dt, int steps, int terms, int order,
               ParamType type = ParamType::constant) {
    // 1. CORA.cpp
    alg::LinParamStandard a;
    a.time_step = dt;
    a.taylor_terms = terms;
    a.zonotope_order = order;
    a.comp_time_point = true;
    const ReachSet<> mine = LinParamSys(A, B, c, type).reach({X0, U, steps * dt}, a);
    // 2. the oracle, on the same numbers
    const auto text = [](double v) { return lean::Wire(Json(lean::Tensor::encode(v)), ""); };
    const lean::Reply r = lean::ask("linParamSys.reachZono", {{"A", lean::MatZonotope(A)},
                                                              {"B", lean::Tensor(B)},
                                                              {"c", lean::Tensor(c)},
                                                              {"X0", lean::Zonotope(X0)},
                                                              {"U", lean::Zonotope(U)},
                                                              {"tFinal", text(steps * dt)},
                                                              {"timeStep", text(dt)},
                                                              {"taylorTerms", terms},
                                                              {"zonotopeOrder", order},
                                                              {"type", varying(type)}});
    // the sets over the steps
    const std::vector<lean::Zonotope> theirs = r.get<std::vector<lean::Zonotope>>("timeInterval");
    test::check(mine.time_interval.size() == theirs.size() && theirs.size() == std::size_t(steps),
                name + ": the number of steps");
    for (std::size_t k = 0; k < theirs.size() && k < mine.time_interval.size(); ++k) {
        const Zonotope expected = aux_absorbed(theirs[k]);
        const std::string at = name + ", step " + std::to_string(k);
        check(at + " center", mine.time_interval[k].center(), expected.center());
        check(at + " generators", mine.time_interval[k].generators(), expected.generators());
    }
    if (type == ParamType::constant && steps > 1) {
        aux_public_steps(name, LinParamSys(A, B, c, type), X0, U, a, mine);
    }
    // 3. the sets at the step times, from the initial set on
    const std::vector<lean::Zonotope> ends = r.get<std::vector<lean::Zonotope>>("timePoint");
    test::check(mine.time_point.size() == ends.size() + 1, name + ": the number of step times");
    for (std::size_t k = 0; k < ends.size() && k + 1 < mine.time_point.size(); ++k) {
        const Zonotope expected = aux_absorbed(ends[k]);
        const std::string at = name + ", step time " + std::to_string(k + 1);
        check(at + " center", mine.time_point[k + 1].center(), expected.center());
        check(at + " generators", mine.time_point[k + 1].generators(), expected.generators());
    }
}

/// The box that all_times takes: the hull of R0 and of the sets (radius: |G| summed from the last
/// generator), twice as wide about its center; its rows are the lower and the upper bounds.
Tensor aux_box_of(const Zonotope &R0, const std::vector<Zonotope> &sets) {
    const std::size_t n = std::size_t(R0.dim());
    std::vector<double> lo(n, std::numeric_limits<double>::infinity()), hi(n, -lo[0]);
    std::vector<Zonotope> all = sets;
    all.push_back(R0);
    for (const Zonotope &S : all) {
        const std::vector<double> c = S.center().data(), G = S.generators().data();
        for (std::size_t i = 0; i < n; ++i) {
            double radius = 0.0;
            for (std::size_t j = G.size() / n; j-- > 0;) {
                radius = std::abs(G[j * n + i]) + radius;
            }
            lo[i] = std::min(lo[i], c[i] - radius);
            hi[i] = std::max(hi[i], c[i] + radius);
        }
    }
    std::vector<double> box(2 * n);
    for (std::size_t i = 0; i < n; ++i) {
        const double c = (lo[i] + hi[i]) * 0.5, r = (hi[i] - lo[i]) * 0.5 * 2.0;
        box[i] = c - r;
        box[n + i] = c + r;
    }
    return Tensor::from_data(box, {2, int64_t(n)});
}

/// The sets for all times bit for bit: the oracle's with the box and the steps that the library
/// took.
void aux_all_times(Random &rnd) {
    const Zonotope A = Zonotope::matrix(Tensor({{-1.0, 0.5}, {0.0, -2.0}}),
                                        (rnd.matrix(2, 2) * 0.05).expand_dims(0));
    const Tensor B({{1.0}, {0.5}}), c = Tensor::zeros({2});
    const Zonotope X0 = rnd.zonotope(2, 2) * 0.1, U = rnd.zonotope(1, 1) * 0.1;
    const double dt = 0.0625;
    const int steps = 32, order = 3;
    const LinParamSys sys(A, B, c, ParamType::varying);
    // 1. the first run alone, for the box, and with all later times
    alg::LinParamStandard a;
    a.time_step = dt;
    a.zonotope_order = order;
    const ReachSet<> first = sys.reach({X0, U, steps * dt}, a);
    a.all_times = true;
    const ReachSet<> mine = sys.reach({X0, U, steps * dt}, a);
    const int K = int(mine.time_interval.size()) - steps;
    test::check(K > 0, "all times: further sets");
    const Tensor box = aux_box_of(X0, first.time_interval);
    // 2. the oracle with that box and that number of steps: it refuses a box not returned to
    const auto text = [](double v) { return lean::Wire(Json(lean::Tensor::encode(v)), ""); };
    const lean::Reply r = lean::ask(
        "linParamSys.reachZono", {{"A", lean::MatZonotope(A)},
                                  {"B", lean::Tensor(B)},
                                  {"c", lean::Tensor(c)},
                                  {"X0", lean::Zonotope(X0)},
                                  {"U", lean::Zonotope(U)},
                                  {"tFinal", text(steps * dt)},
                                  {"timeStep", text(dt)},
                                  {"taylorTerms", a.taylor_terms},
                                  {"zonotopeOrder", order},
                                  {"type", varying(ParamType::varying)},
                                  {"box", lean::Interval(Interval(box.slice(0, 0, 1).squeeze(0),
                                                                  box.slice(0, 1, 2).squeeze(0)))},
                                  {"boxSteps", K}});
    // 3. the later sets agree
    const auto later = r.get<std::vector<lean::Zonotope>>("later");
    test::check(later.size() == std::size_t(K), "all times: the number of sets");
    for (std::size_t k = 0; k < later.size() && steps + k < mine.time_interval.size(); ++k) {
        const Zonotope expected = aux_absorbed(later[k]);
        const std::string at = "all times, later step " + std::to_string(k);
        check(at + " center", mine.time_interval[steps + k].center(), expected.center());
        check(at + " generators", mine.time_interval[steps + k].generators(),
              expected.generators());
    }
}

/// Without the time points the sets over the steps stay the same, on both paths.
void aux_without_time_points(Random &rnd) {
    const Zonotope one =
        Zonotope::matrix(rnd.matrix(2, 2) * 0.5, (rnd.matrix(2, 2) * 0.25).expand_dims(0));
    const Tensor B = rnd.matrix(2, 1), c = Tensor::zeros({2});
    const Zonotope X0 = rnd.zonotope(2, 2) * 0.1, U = rnd.zonotope(1, 1) * 0.1;
    for (const ParamType type : {ParamType::constant, ParamType::varying}) {
        const LinParamSys sys(one, B, c, type);
        alg::LinParamStandard a;
        a.time_step = 0.03125;
        a.comp_time_point = true;
        const ReachSet<> with = sys.reach({X0, U, 3 * a.time_step}, a);
        a.comp_time_point = false;
        const ReachSet<> without = sys.reach({X0, U, 3 * a.time_step}, a);
        test::check(without.time_point.empty(), "no time points: none");
        test::check(without.time_interval.size() == with.time_interval.size(),
                    "no time points: the number of steps");
        for (std::size_t k = 0; k < without.time_interval.size(); ++k) {
            check("no time points", without.time_interval[k].generators(),
                  with.time_interval[k].generators());
        }
    }
}

/// Random systems, a point and a zonotope as the initial set, with and without an offset.
void aux_random(Random &rnd) {
    for (const auto &[n, m] : {std::pair<int64_t, int64_t>{2, 1}, {3, 2}, {4, 3}}) {
        const std::string size = "n=" + std::to_string(n) + ", m=" + std::to_string(m);
        const Zonotope A =
            Zonotope::matrix(rnd.matrix(n, n) * 0.5, (rnd.matrix(n, n) * 0.25).expand_dims(0));
        const Tensor B = rnd.matrix(n, m), c = rnd.point(n);
        const Zonotope U = rnd.zonotope(m, 2);
        const Zonotope point(rnd.point(n), Tensor::zeros({0, n}));
        aux_agree(size + ", point", A, B, c, point, U, 0.03125, 4, 4, 3);
        aux_agree(size + ", zonotope", A, B, Tensor::zeros({n}), rnd.zonotope(n, n + 1), U, 0.03125,
                  4, 4, 2);
        // a step that raises the order above taylor_terms
        aux_agree(size + ", raised order", A, B, c, rnd.zonotope(n, 2), U, 1.0, 2, 2, 2);
    }
}

/// Parameters that vary, of one and of two generators, among them a step that raises the order.
void aux_varying(Random &rnd) {
    for (const auto &[n, h] : {std::pair<int64_t, int64_t>{2, 1}, {3, 1}, {3, 2}}) {
        const std::string size = "varying n=" + std::to_string(n) + ", h=" + std::to_string(h);
        const Tensor center = rnd.matrix(n, n) * 0.5;
        std::vector<Tensor> parts;
        parts.reserve(std::size_t(h));
        for (int64_t l = 0; l < h; ++l) {
            parts.push_back((rnd.matrix(n, n) * 0.25).expand_dims(0));
        }
        const Zonotope A = Zonotope::matrix(center, Tensor::concat(parts, 0));
        const Tensor B = rnd.matrix(n, 2), c = rnd.point(n);
        const Zonotope U = rnd.zonotope(2, 2);
        aux_agree(size, A, B, c, rnd.zonotope(n, 2), U, 0.03125, 4, 4, 3, ParamType::varying);
        aux_agree(size + ", raised order", A, B, c, rnd.zonotope(n, 2), U, 0.5, 2, 2, 2,
                  ParamType::varying);
    }
}

/// A prefix of the platoon of PLAA01 (BND50): 4 steps at order 20.
void aux_platoon() {
    // the matrices of the controlled and the uncontrolled platoon
    const Tensor A_c({{0, 1, 0, 0, 0, 0, 0, 0, 0},
                      {0, 0, -1, 0, 0, 0, 0, 0, 0},
                      {1.605, 4.868, -3.5754, -0.8198, 0.427, -0.045, -0.1942, 0.3626, -0.0946},
                      {0, 0, 0, 0, 1, 0, 0, 0, 0},
                      {0, 0, 1, 0, 0, -1, 0, 0, 0},
                      {0.8718, 3.814, -0.0754, 1.1936, 3.6258, -3.2396, -0.595, 0.1294, -0.0796},
                      {0, 0, 0, 0, 0, 0, 0, 1, 0},
                      {0, 0, 0, 0, 0, 1, 0, 0, -1},
                      {0.7132, 3.573, -0.0964, 0.8472, 3.2568, -0.0876, 1.2726, 3.072, -3.1356}});
    const Tensor A_n({{0, 1, 0, 0, 0, 0, 0, 0, 0},
                      {0, 0, -1, 0, 0, 0, 0, 0, 0},
                      {1.605, 4.868, -3.5754, 0, 0, 0, 0, 0, 0},
                      {0, 0, 0, 0, 1, 0, 0, 0, 0},
                      {0, 0, 1, 0, 0, -1, 0, 0, 0},
                      {0, 0, 0, 1.1936, 3.6258, -3.2396, 0, 0, 0},
                      {0, 0, 0, 0, 0, 0, 0, 1, 0},
                      {0, 0, 0, 0, 0, 1, 0, 0, -1},
                      {0.7132, 3.573, -0.0964, 0.8472, 3.2568, -0.0876, 1.2726, 3.072, -3.1356}});
    // the switching matrix zonotope of PLAA01, its input and 4 steps from the origin
    const Zonotope A = Zonotope::matrix((A_c + A_n) * 0.5, ((A_c - A_n) * 0.5).expand_dims(0));
    const Tensor B({{0.0}, {1.0}, {0.0}, {0.0}, {0.0}, {0.0}, {0.0}, {0.0}, {0.0}});
    aux_agree("platoon", A, B, Tensor::zeros({9}),
              Zonotope(Tensor::zeros({9}), Tensor::zeros({0, 9})),
              Interval(Tensor({-9.0}), Tensor({1.0})).zonotope(), 0.02, 4, 4, 20);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("linParamSys.reachZono", [](Random &rnd) {
        aux_random(rnd);
        aux_varying(rnd);
        aux_all_times(rnd);
        aux_platoon();
        aux_without_time_points(rnd);
    });
    return test::finish("lean lin param reach zono");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
