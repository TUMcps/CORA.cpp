// test_linear_sys_dt_observe - linearSysDT observe: every estimate encloses the true state
//
// Random runs of a system with input, offsets, feedthrough, disturbance and noise matrices (fixed
// seeds): x(0) in X0, w(k) in W and v(k) in V drawn from the sets. Every observer, given the
// measured outputs of a run, encloses its state at every step; the gains of the observers that
// take one come from a Riccati iteration of the test (those the observers compute are tested in
// test_linear_sys_dt_observe_gains). The two-dimensional system of CORA's
// test_linearSysDT_observe_02_2dim gives CORA's last estimates; a wrong gain and
// sets of the wrong class are refused.

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   23-December-2026
// Reviewed:      ---

// CORA authors: Matthias Althoff
// CORA: contDynamics/@linearSysDT/executeObserver.m
// PROPERTY: contDynamics/@linearSysDT/executeObserver.m
// CORA: contDynamics/@linearSysDT/post.m
// PROPERTY: contDynamics/@linearSysDT/post.m
// PROPERTY: contDynamics/@contDynamics/observe_stripBased.m
// PROPERTY: contDynamics/@contDynamics/private/priv_observe_intersectionMethod_I.m
// PROPERTY: contDynamics/@contDynamics/private/priv_observe_intersectionMethod_II.m
// PROPERTY: contDynamics/@linearSysDT/private/priv_observe_FRadA.m
// PROPERTY: contDynamics/@linearSysDT/private/priv_observe_FRadB.m
// PROPERTY: contDynamics/@linearSysDT/private/priv_observe_FRadC.m
// PROPERTY: contDynamics/@linearSysDT/private/priv_observe_volMinA.m
// PROPERTY: contDynamics/@linearSysDT/private/priv_observe_volMinB.m
// PROPERTY: contDynamics/@linearSysDT/private/priv_observe_PRadA.m
// PROPERTY: contDynamics/@linearSysDT/private/priv_observe_PRadB.m
// PROPERTY: contDynamics/@linearSysDT/private/priv_observe_PRadC.m
// PROPERTY: contDynamics/@linearSysDT/private/priv_observe_PRadD.m
// PROPERTY: contDynamics/@linearSysDT/private/priv_observe_PRadE.m
// PROPERTY: contDynamics/@linearSysDT/private/priv_observe_NomG.m
// PROPERTY: contDynamics/@linearSysDT/private/priv_observe_HinfG.m
// PROPERTY: contDynamics/@linearSysDT/private/priv_observe_interval.m
// PROPERTY: contDynamics/@linearSysDT/private/priv_observe_intersectionFree.m
// PROPERTY: contDynamics/@linearSysDT/private/priv_observe_intersectionFreeAdaptive.m
// PROPERTY: contDynamics/@linearSysDT/private/priv_observe_CZN_A.m
// PROPERTY: contDynamics/@linearSysDT/private/priv_observe_CZN_B.m
// PROPERTY: contDynamics/@linearSysDT/private/priv_observe_ESO_A.m
// PROPERTY: contDynamics/@linearSysDT/private/priv_observe_ESO_B.m
// PROPERTY: contDynamics/@linearSysDT/private/priv_observe_ROPO.m
// PROPERTY: contDynamics/@linearSysDT/private/priv_observe_RauchTungStriebel.m
// CORA: contDynamics/@linearSysDT/private/priv_observe_ROPO.m
// CORA: contDynamics/@linearSysDT/private/priv_observe_RauchTungStriebel.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys_dt/algorithms/czn_a.h"
#include "cora/dynamics/linear_sys_dt/algorithms/czn_b.h"
#include "cora/dynamics/linear_sys_dt/algorithms/eso_a.h"
#include "cora/dynamics/linear_sys_dt/algorithms/eso_b.h"
#include "cora/dynamics/linear_sys_dt/algorithms/f_rad_a.h"
#include "cora/dynamics/linear_sys_dt/algorithms/f_rad_b.h"
#include "cora/dynamics/linear_sys_dt/algorithms/f_rad_c.h"
#include "cora/dynamics/linear_sys_dt/algorithms/hinf_g.h"
#include "cora/dynamics/linear_sys_dt/algorithms/linear_observe.h"
#include "cora/dynamics/linear_sys_dt/algorithms/nom_g.h"
#include "cora/dynamics/linear_sys_dt/algorithms/observe_problem.h"
#include "cora/dynamics/linear_sys_dt/algorithms/p_rad_a.h"
#include "cora/dynamics/linear_sys_dt/algorithms/p_rad_b.h"
#include "cora/dynamics/linear_sys_dt/algorithms/p_rad_c.h"
#include "cora/dynamics/linear_sys_dt/algorithms/p_rad_d.h"
#include "cora/dynamics/linear_sys_dt/algorithms/p_rad_e.h"
#include "cora/dynamics/linear_sys_dt/algorithms/rauch_tung_striebel.h"
#include "cora/dynamics/linear_sys_dt/algorithms/ropo.h"
#include "cora/dynamics/linear_sys_dt/algorithms/vol_min_a.h"
#include "cora/dynamics/linear_sys_dt/algorithms/vol_min_b.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/cont_set/cont_set.h"
#include "cora/sets/ellipsoid/ellipsoid.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The system of the runs: n = 3 states, m = 1 input, p = 2 outputs, r = 2 disturbances, s = 2
/// noise inputs, with the offsets c and k and the feedthrough D.
LinearSysDT aux_system() {
    const Tensor A = Tensor::from_data({0.9, 0.2, 0.0, -0.1, 0.8, 0.1, 0.05, 0.0, 0.7}, {3, 3});
    const Tensor B = Tensor::from_data({0.5, 0.0, 1.0}, {3, 1});
    const Tensor C = Tensor::from_data({1.0, 0.0, 0.5, 0.0, 1.0, -0.3}, {2, 3});
    const Tensor D = Tensor::from_data({0.1, 0.0}, {2, 1});
    const Tensor E = Tensor::from_data({1.0, 0.0, 0.2, 0.5, 0.0, 1.0}, {3, 2});
    const Tensor F = Tensor::from_data({0.5, 0.1, 0.0, 0.4}, {2, 2});
    return {A, B, Tensor::from_data({0.01, -0.02, 0.0}, {3}),
            C, D, Tensor::from_data({0.1, -0.1}, {2}),
            E, F, 0.1};
}

/// The gain L = A P C' (C P C' + F F')^-1 of the stationary Riccati iteration from P = I, with the
/// covariances E E' and F F': a stabilizing gain computed by the test.
Tensor aux_gain(const LinearSysDT &sys) {
    const Tensor &A = sys.A(), &C = *sys.C();
    const Tensor Q = sys.E()->matmul(sys.E()->matrix_transpose());
    const Tensor R = sys.F()->matmul(sys.F()->matrix_transpose());
    Tensor P = A.eye_like(3);
    Tensor L;
    // the Riccati iteration: the gain of P, then the next P
    for (int i = 0; i < 200; ++i) {
        const Tensor PC = P.matmul(C.matrix_transpose());
        const Tensor S = C.matmul(PC) + R;
        L = S.solve(A.matmul(PC).matrix_transpose()).matrix_transpose();
        P = A.matmul(P).matmul(A.matrix_transpose()) + Q - L.matmul(S).matmul(L.matrix_transpose());
    }
    return L;
}

/// One run: the states x(0..K-1), the measurements y(0..K-1) and the inputs u(0..K-1).
struct Run {
    std::vector<Tensor> x;
    Tensor y, u;
};

/// A run from x(0) in X0, w(k) in W, v(k) in V and inputs in [-1, 1].
Run aux_run(const LinearSysDT &sys, const ContSet &X0, const ContSet &W, const ContSet &V,
            int64_t K, Rng &rng) {
    Run run;
    run.u = Zonotope(Tensor::from_data({0.0}, {1}), Tensor::from_data({1.0}, {1, 1}))
                .rand_point(K, rng);
    std::vector<double> y;
    Tensor x = X0.rand_point(1, rng).reshape(Shape{3});
    for (int64_t k = 0; k < K; ++k) {
        // the state and its measurement under noise from V
        run.x.push_back(x);
        const Tensor u = run.u.slice(0, k, k + 1).reshape(Shape{1, 1});
        const Tensor v = V.rand_point(1, rng).reshape(Shape{2, 1});
        const Tensor yk = sys.C()->matmul(x.reshape(Shape{3, 1})) + sys.D()->matmul(u) +
                          sys.k()->reshape(Shape{2, 1}) + sys.F()->matmul(v);
        for (int64_t i = 0; i < 2; ++i) {
            y.push_back(yk.slice(0, i, i + 1).item());
        }
        // the next state under a disturbance from W
        const Tensor w = W.rand_point(1, rng).reshape(Shape{2, 1});
        x = (sys.A().matmul(x.reshape(Shape{3, 1})) + sys.B()->matmul(u) +
             sys.c()->reshape(Shape{3, 1}) + sys.E()->matmul(w))
                .reshape(Shape{3});
    }
    run.y = Tensor::from_data(y, {K, 2});
    return run;
}

/// Whether every estimate of R holds the state of its step.
bool aux_encloses(const ReachSet<Set> &R, const Run &run) {
    if (R.time_point.size() != run.x.size()) {
        return false;
    }
    for (std::size_t k = 0; k < run.x.size(); ++k) {
        if (!R.time_point[k]->contains(run.x[k], "exact", 1e-8).all()) {
            return false;
        }
    }
    return true;
}


// Own observer ----------------------------------------------------------------------------------

/// An observer of one's own that runs CZN-A: the result of its run is the result of the call.
struct OwnObserver {
    static constexpr const char *name = "own";

    static constexpr auto fields() { return std::make_tuple(); }

    ReachSet<Set> run(const LinearSysDT &sys, const ObserveProblem &problem) const {
        return sys.observe(problem, alg::CznA{});
    }
};


// The properties ----------------------------------------------------------------------------------

/// Every observer encloses the states of random runs at every step.
void estimates_enclose_the_state() {
    const LinearSysDT sys = aux_system();
    const Tensor L = aux_gain(sys);
    // the gain of the strips: L moved back by A^-1, so that it fits the cut after the prediction
    const Tensor lambda = sys.A().solve(L);
    // the sets, the noise not centered at zero
    const Zonotope X0(Tensor::from_data({1.0, -0.5, 0.2}, {3}),
                      Tensor::from_data({0.5, 0.1, 0.0, 0.0, 0.4, 0.1, 0.1, 0.0, 0.3}, {3, 3}));
    const Zonotope W(Tensor::from_data({0.01, 0.0}, {2}),
                     Tensor::from_data({0.05, 0.0, 0.01, 0.04}, {2, 2}));
    const Zonotope V(Tensor::from_data({0.0, 0.02}, {2}),
                     Tensor::from_data({0.03, 0.01, 0.0, 0.05}, {2, 2}));
    // every observer; VolMin-A at a small order, as it enumerates subsets of the generators
    const std::vector<std::pair<std::string, alg::LinearObserve>> observers = {
        {"FRad-A", alg::FRadA{}},
        {"FRad-B", alg::FRadB{}},
        {"FRad-C", alg::FRadC{}},
        {"VolMin-A", alg::VolMinA{.zonotope_order = 2}},
        {"VolMin-B", alg::VolMinB{}},
        // the observers with a gain, then the observers by constrained zonotopes
        {"PRad-A", alg::PRadA{.gain = lambda}},
        {"PRad-B", alg::PRadB{.gain = lambda}},
        {"PRad-C", alg::PRadC{.gain = lambda, .zonotope_order = 5}},
        {"PRad-D", alg::PRadD{.gain = lambda}},
        {"PRad-E", alg::PRadE{.gain = L}},
        {"Nom-G", alg::NomG{.gain = L, .zonotope_order = 3}},
        {"Hinf-G", alg::HinfG{.gain = L}},
        {"CZN-A", alg::CznA{}},
        {"CZN-B", alg::CznB{}},
        {"ROPO", alg::Ropo{}}};
    // four random runs of 12 steps
    Rng rng(7);
    for (int trial = 0; trial < 4; ++trial) {
        const Run run = aux_run(sys, X0, W, V, 12, rng);
        const ObserveProblem problem{X0, W, V, run.y, run.u};
        for (const auto &[name, alg] : observers) {
            check(aux_encloses(sys.observe(problem, alg), run), name + " encloses every state");
        }
    }
}

/// An observer of one's own is run by observe: its estimates are those it computes, and they
/// enclose the states of a random run.
void own_observer_encloses_the_state() {
    const LinearSysDT sys = aux_system();
    const Zonotope X0(Tensor::from_data({1.0, -0.5, 0.2}, {3}),
                      Tensor::from_data({0.5, 0.1, 0.0, 0.0, 0.4, 0.1, 0.1, 0.0, 0.3}, {3, 3}));
    const Zonotope W(Tensor::from_data({0.01, 0.0}, {2}),
                     Tensor::from_data({0.05, 0.0, 0.01, 0.04}, {2, 2}));
    const Zonotope V(Tensor::from_data({0.0, 0.02}, {2}),
                     Tensor::from_data({0.03, 0.01, 0.0, 0.05}, {2, 2}));
    Rng rng(11);
    const Run run = aux_run(sys, X0, W, V, 8, rng);
    const ObserveProblem problem{X0, W, V, run.y, run.u};
    const ReachSet<Set> own = sys.observe(problem, OwnObserver{});
    check(aux_encloses(own, run), "an observer of one's own encloses every state");
    // its run is the run of CZN-A, step by step
    const ReachSet<Set> czn = sys.observe(problem, alg::CznA{});
    check(own.time_point.size() == czn.time_point.size(), "an observer of one's own: the steps");
    for (std::size_t k = 0; k < own.time_point.size() && k < czn.time_point.size(); ++k) {
        const Interval a = own.time_point[k]->interval(), b = czn.time_point[k]->interval();
        check(test::close(a.inf(), b.inf(), 0.0) && test::close(a.sup(), b.sup(), 0.0),
              "an observer of one's own: the estimate of its run");
    }
}

/// The ellipsoidal observers enclose the states of random runs at every step.
void ellipsoids_enclose_the_state() {
    const LinearSysDT sys = aux_system();
    const Ellipsoid X0(Tensor::from_data({1.0, -0.5, 0.2}, {3}),
                       Tensor::from_data({0.4, 0.05, 0.0, 0.05, 0.3, 0.0, 0.0, 0.0, 0.2}, {3, 3}));
    const Ellipsoid W(Tensor::from_data({0.0, 0.01}, {2}),
                      Tensor::from_data({0.004, 0.0, 0.0, 0.002}, {2, 2}));
    const Ellipsoid V(Tensor::from_data({0.01, 0.0}, {2}),
                      Tensor::from_data({0.003, 0.001, 0.001, 0.004}, {2, 2}));
    Rng rng(9);
    for (int trial = 0; trial < 4; ++trial) {
        const Run run = aux_run(sys, X0, W, V, 12, rng);
        const ObserveProblem problem{X0, W, V, run.y, run.u};
        check(aux_encloses(sys.observe(problem, alg::EsoA{}), run), "ESO-A encloses every state");
        check(aux_encloses(sys.observe(problem, alg::EsoB{}), run), "ESO-B encloses every state");
    }
}


/// The smoother: the exact states without noise, the means of a scalar system by hand, and points.
void smoother_estimates() {
    // without noise and with a point as X0 the estimates are the states
    const LinearSysDT sys = aux_system();
    const Zonotope X0(Tensor::from_data({1.0, -0.5, 0.2}, {3}), Tensor::zeros({1, 3}));
    const Zonotope W(Tensor::zeros({2}), Tensor::zeros({1, 2}));
    const Zonotope V(Tensor::zeros({2}), Tensor::from_data({0.1, 0.0, 0.0, 0.1}, {2, 2}));
    Rng rng(13);
    const Run run = aux_run(sys, X0, W, Zonotope(Tensor::zeros({2}), Tensor::zeros({1, 2})), 8, rng);
    const ReachSet<Set> R =
        sys.observe({X0, W, V, run.y, run.u}, alg::RauchTungStriebel{});
    check(R.time_point.size() == 8, "smoother: one point per measurement");
    for (std::size_t k = 0; k < run.x.size(); ++k) {
        check(test::close(R.time_point[k]->interval().inf(), run.x[k], 1e-9) &&
                  test::close(R.time_point[k]->interval().sup(), run.x[k], 1e-9),
              "smoother: the state without noise");
    }
    // x+ = x + w, y = x + v, x(0) = 0 known, generators 3 / 0.99 (variance 1), y = (0, 2, 2):
    // the filter gives 1 at k = 1, then 1 + 3/5 (P = 1/2, M = 3/2, K = 3/5); the smoother takes
    // x(1) = 1 + (1/2)/(3/2) (1.6 - 1) = 1.2
    const Tensor one = Tensor::from_data({1.0}, {1, 1});
    const LinearSysDT scalar(one, std::nullopt, std::nullopt, one, std::nullopt, std::nullopt,
                             std::nullopt, std::nullopt, 1.0);
    const Zonotope S(Tensor::zeros({1}), Tensor::from_data({1.0 / 0.33}, {1, 1}));
    const Zonotope origin(Tensor::zeros({1}), Tensor::zeros({1, 1}));
    const ReachSet<Set> T = scalar.observe(
        {origin, S, S, Tensor::from_data({0.0, 2.0, 2.0}, {3, 1}), std::nullopt},
        alg::RauchTungStriebel{});
    check(test::close(T.time_point[1]->interval().sup(), Tensor({1.2}), 1e-9), "smoother: x(1)");
    check(test::close(T.time_point[2]->interval().sup(), Tensor({1.6}), 1e-9), "smoother: x(2)");
    // a center of W or V other than 0 is refused
    const Zonotope moved(Tensor({1.0}), one);
    check(test::raises(
              [&] {
                  scalar.observe({origin, moved, S, Tensor::from_data({0.0}, {1, 1}), std::nullopt},
                                 alg::RauchTungStriebel{});
              },
              Error::wrong_value),
          "smoother: a center of W");
}

/// ROPO: a strip cuts a square to the strip itself, and a V without noise is refused.
void ropo_cuts_by_hand() {
    // x+ = x, the first output measures x1 + x2: from [-1, 1]^2 the set of y = 1 +- 0.5
    const Tensor I = Tensor::from_data({1.0, 0.0, 0.0, 1.0}, {2, 2});
    const LinearSysDT sys(I, std::nullopt, std::nullopt, Tensor::from_data({1.0, 1.0}, {1, 2}),
                          std::nullopt, std::nullopt, std::nullopt, std::nullopt, 1.0);
    const Zonotope X0(Tensor::zeros({2}), I);
    const Zonotope V(Tensor::zeros({1}), Tensor::from_data({0.5}, {1, 1}));
    const Tensor y = Tensor::from_data({1.0, 1.0}, {2, 1});
    const Zonotope origin(Tensor::zeros({2}), Tensor::zeros({1, 2}));
    const ReachSet<Set> R = sys.observe({X0, origin, V, y, std::nullopt}, alg::Ropo{});
    const Set &S = R.time_point.back();
    // every corner of the intersection of the square and the strip is in it
    for (const Tensor &x : {Tensor({1.0, -0.5}), Tensor({1.0, 0.5}), Tensor({-0.5, 1.0}),
                            Tensor({0.5, 1.0})}) {
        check(S->contains(x, "exact", 1e-9).all(), "ropo: a corner of the intersection");
    }
    check(S->interval().sup().sum().item() < 2.0 + 2.5 - 0.4, "ropo: smaller than the square");
    const Zonotope silent(Tensor::zeros({1}), Tensor::zeros({1, 1}));
    check(test::raises(
              [&] { sys.observe({X0, origin, silent, y, std::nullopt}, alg::Ropo{}); },
              Error::wrong_value),
          "ropo: no noise is refused");
}


// CORA's values -----------------------------------------------------------------------------------

/// The last estimates of CORA's test_linearSysDT_observe_02_2dim (zonotope order 20).
void cora_two_dim() {
    const LinearSysDT sys(Tensor::from_data({0.0, -0.5, 1.0, 1.0}, {2, 2}), std::nullopt,
                          std::nullopt, Tensor::from_data({-2.0, 1.0}, {1, 2}), std::nullopt,
                          std::nullopt, std::nullopt, std::nullopt, 1.0);
    const std::vector<double> y = {
        0.0234670727523143,  -4.3282364718962034, -4.1973096745991345, -1.9546081148402012,
        0.0983604258227819,  1.1666132024783362,  1.1073176387179109,  0.4263920687095986,
        -0.0092682185713610, -0.3069527304071071, -0.1292621672249405, -0.0195793311301101,
        -0.0751745657276915, 0.0774426557519688,  0.2618198630568284,  -0.0222441951122745,
        0.0464232298590576,  -0.1385809053684645, 0.0876767710448164,  -0.1094667337318030};
    const Zonotope R0(Tensor::from_data({0.0, 0.0}, {2}),
                      Tensor::from_data({3.0, 0.0, 0.0, 3.0}, {2, 2}));
    const ObserveProblem problem{
        R0, Zonotope(Tensor::from_data({0.0, 0.0}, {2}), Tensor::from_data({-0.12, 0.02}, {1, 2})),
        Zonotope(Tensor::from_data({0.0}, {1}), Tensor::from_data({0.2}, {1, 1})),
        Tensor::from_data(y, {20, 1}), std::nullopt};
    // the observer and CORA's last estimate as [inf; sup]
    const std::vector<std::pair<alg::LinearObserve, std::vector<double>>> cases = {
        {alg::VolMinB{},
         {-0.1148743303581211, -0.3792153944480451, 0.1411256696418790, 0.2127846055519550}},
        {alg::FRadA{},
         {-0.1252836718233518, -0.3590605415736482, 0.1755077905850537, 0.3031460898598283}},
        // the optimal gain, as FRad-A's; CORA applies A twice (CORALean intersectStrip_wangFRad)
        {alg::FRadB{},
         {-0.1252836718233518, -0.3590605415736482, 0.1755077905850537, 0.3031460898598283}},
        // the observer without intersection, and the constrained zonotopes
        {alg::FRadC{},
         {-0.2942866270722150, -0.4084412460702273, 0.2767909177420897, 0.4113280380282030}},
        {alg::CznA{},
         {-0.1062309346120359, -0.2540037859300612, 0.1411256696418789, 0.2127846055519550}},
        {alg::CznB{},
         {-0.1062309346120359, -0.2540037859300612, 0.1411256696418789, 0.2127846055519550}}};
    for (const auto &[alg, box] : cases) {
        const ReachSet<Set> R = sys.observe(problem, alg);
        const Interval I = R.time_point.back()->interval();
        const std::string name = R.algorithm;
        check(R.time_point.size() == 20, name + ": one estimate per measurement");
        check(test::close(I.inf(), {box[0], box[1]}, 1e-6) &&
                  test::close(I.sup(), {box[2], box[3]}, 1e-6),
              name + ": CORA's last estimate");
    }
    // by name, with an option
    const ReachSet<Set> R = sys.observe(problem, "frad_b", {{"zonotope_order", 20}});
    check(R.algorithm == "frad_b" && R.time_point.size() == 20, "observe by name");
    // the same estimates with the checks off
    ChecksScope off(false);
    const ReachSet<Set> R_off = sys.observe(problem, alg::FRadB{});
    check(test::close(R_off.time_point.back()->interval().sup(),
                      R.time_point.back()->interval().sup(), 0.0),
          "the checks off");
}


// Refusals ----------------------------------------------------------------------------------------

/// A wrong gain, missing data and sets of the wrong class are refused.
void refusals() {
    const LinearSysDT sys = aux_system();
    const Zonotope X0(Tensor::from_data({0.0, 0.0, 0.0}, {3}), Tensor::eye(3));
    const Zonotope Z2(Tensor::from_data({0.0, 0.0}, {2}), Tensor::eye(2));
    const Tensor y = Tensor::from_data({0.0, 0.0, 0.1, 0.1}, {2, 2});
    const ObserveProblem problem{X0, Z2, Z2, y, std::nullopt};
    check(test::raises([&] { (void)sys.observe(problem, alg::HinfG{.gain = Tensor::eye(3)}); },
                       Error::dimension_mismatch),
          "a gain of the wrong shape");
    check(test::raises([&] { (void)sys.observe(problem, alg::EsoA{}); }, Error::not_supported),
          "ESO-A with zonotopes");
    // the problem: missing data, and data of the wrong size
    check(test::raises([&] { (void)sys.observe({X0, Z2, Z2, std::nullopt, std::nullopt}); },
                       Error::wrong_value),
          "no measurements");
    check(test::raises([&] { (void)sys.observe({std::nullopt, Z2, Z2, y, std::nullopt}); },
                       Error::wrong_value),
          "no initial set");
    check(test::raises([&] { (void)sys.observe({X0, Z2, Z2, y.slice(1, 0, 1), std::nullopt}); },
                       Error::dimension_mismatch),
          "measurements of the wrong width");
    check(test::raises([&] { (void)sys.observe({X0, X0, Z2, y, std::nullopt}); },
                       Error::dimension_mismatch),
          "W of the wrong dimension");
    check(
        test::raises([&] { (void)sys.observe({X0, Z2, Z2, y, Tensor::from_data({1.0}, {1, 1})}); },
                     Error::dimension_mismatch),
        "an input of the wrong length");
    check(test::raises([&] { (void)sys.observe(problem, "no_such_observer"); }, Error::wrong_value),
          "an unknown observer");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    estimates_enclose_the_state();
    own_observer_encloses_the_state();
    ellipsoids_enclose_the_state();
    smoother_estimates();
    ropo_cuts_by_hand();
    cora_two_dim();
    refusals();
    return test::finish("linearSysDT observe");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
