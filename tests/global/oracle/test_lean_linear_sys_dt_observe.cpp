// test_lean_linear_sys_dt_observe - the set-based observers of LinearSysDT against CORALean
//
// LinearSysDT::observe on the lean backend against the oracle's linearSysDT.observeStripBased,
// observePropagation and observeInterval (CORA.cpp's order at nearest), bit for bit: every
// estimate, for a system with all of c, k, D, E and F and a noise set not centered at the origin.
// The oracle forms the data (the measurements without D u + k, B u + c, W through E and V through
// F), the strips, FRad-A's gains and every set operation. Inputs are what CORA.cpp computes outside
// that arithmetic, recomputed here by CORA.cpp's own operations from its estimates: FRad-B's gains
// (a matrix inverse), FRad-C's (a linear solve) and VolMin-B's choice of the generator (singular
// values). The gains of PRad-A to PRad-E, Nom-G and Hinf-G are given, as the user gives them.

// Authors:       Claude Opus 5.5
// Written:       17-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@linearSysDT/executeObserver.m
// ORACLE: contDynamics/@linearSysDT/private/priv_observe_FRadA.m
// ORACLE: contDynamics/@linearSysDT/private/priv_observe_FRadB.m
// ORACLE: contDynamics/@linearSysDT/private/priv_observe_FRadC.m
// ORACLE: contDynamics/@linearSysDT/private/priv_observe_PRadA.m
// ORACLE: contDynamics/@linearSysDT/private/priv_observe_PRadB.m
// ORACLE: contDynamics/@linearSysDT/private/priv_observe_PRadC.m
// ORACLE: contDynamics/@linearSysDT/private/priv_observe_PRadD.m
// ORACLE: contDynamics/@linearSysDT/private/priv_observe_PRadE.m
// ORACLE: contDynamics/@linearSysDT/private/priv_observe_NomG.m
// ORACLE: contDynamics/@linearSysDT/private/priv_observe_HinfG.m
// ORACLE: contDynamics/@linearSysDT/private/priv_observe_interval.m
// ORACLE: contDynamics/@linearSysDT/private/priv_observe_intersectionFree.m
// ORACLE: contDynamics/@linearSysDT/private/priv_observe_intersectionFreeAdaptive.m
// ORACLE: contDynamics/@linearSysDT/private/priv_observe_volMinB.m
// ORACLE: contDynamics/@linearSysDT/post.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/cont_dynamics.h"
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
#include "cora/dynamics/linear_sys_dt/algorithms/vol_min_b.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/global/json.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/global/tensor/tolerance.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;

namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A tensor on the wire (a vector as a column); a zonotope on the wire.
Json aux_wire(const Tensor &x) { return cora::lean::Wire(cora::lean::Tensor(x)).json; }
Json aux_wire(const Zonotope &Z) { return cora::lean::Wire(cora::lean::Zonotope(Z)).json; }

/// A system with all of c, k, D, E and F (n = 3, m = 1, p = 2, r = 2, s = 2), its sets (V not
/// centered) and K inputs and measurements.
struct Case {
    LinearSysDT sys;
    Zonotope X0, W, V;
    Tensor u, y;
};

Case aux_case(oracle::Random &rnd, int64_t K) {
    const Tensor M = rnd.matrix(3, 3);
    const Tensor A = M.eye_like(3) * 0.6 + M * 0.2;
    const LinearSysDT sys(A, rnd.matrix(3, 1), rnd.point(3) * 0.1, rnd.matrix(2, 3),
                          rnd.matrix(2, 1) * 0.1, rnd.point(2) * 0.1, rnd.matrix(3, 2) * 0.2,
                          rnd.matrix(2, 2) * 0.1, 0.1);
    return {sys,
            rnd.zonotope(3, 4),
            rnd.zonotope(2, 2),
            rnd.zonotope(2, 3),
            rnd.matrix(K, 1),
            rnd.matrix(K, 2)};
}

/// The request of an observer op with the system, the sets and the run of the case.
Json aux_request(const char *op, const Case &c) {
    const LinearSysDT &s = c.sys;
    return Json::object()
        .set("op", op)
        .set("dtype", cora::lean::dtype())
        .set("A", aux_wire(s.A()))
        .set("B", aux_wire(*s.B()))
        .set("c", aux_wire(*s.c()))
        .set("C", aux_wire(*s.C()))
        .set("D", aux_wire(*s.D()))
        .set("k", aux_wire(*s.k()))
        .set("E", aux_wire(*s.E()))
        .set("F", aux_wire(*s.F()))
        .set("u", aux_wire(c.u))
        .set("y", aux_wire(c.y))
        .set("X0", aux_wire(c.X0))
        .set("W", aux_wire(c.W))
        .set("V", aux_wire(c.V));
}

/// The estimates of the observer for the case.
ReachSet<Set> aux_observe(const Case &c, const alg::LinearObserve &alg) {
    const ObserveProblem problem{c.X0, c.W, c.V, c.y, c.u};
    return c.sys.observe(problem, alg);
}


// What the oracle takes as inputs -----------------------------------------------------------------

/// The data as CORA.cpp's observers read it: W and V mapped, the measurements without D u + k
/// and the known parts B u + c, each by CORA.cpp's operations.
struct Data {
    Zonotope W, V;
    std::vector<Tensor> y, drift;
};

Data aux_data(const Case &c) {
    const LinearSysDT &s = c.sys;
    Data d{c.W.linear_map(*s.E()), c.V.linear_map(*s.F()), {}, {}};
    const int64_t K = c.y.shape()[0];
    d.y.reserve(std::size_t(K));
    d.drift.reserve(std::size_t(K));
    for (int64_t k = 0; k < K; ++k) {
        const Tensor u = c.u.slice(0, k, k + 1).squeeze(0);
        const Tensor y = c.y.slice(0, k, k + 1).squeeze(0) -
                         s.D()->matmul(u.reshape(Shape{1, 1})).reshape(Shape{2});
        d.y.push_back(y - *s.k());
        const Tensor drift =
            s.A().zeros_like(Shape{3}) + s.B()->matmul(u.reshape(Shape{1, 1})).reshape(Shape{3});
        d.drift.push_back(drift + *s.c());
    }
    return d;
}

/// The zonotope that step k cuts: X0, then the prediction from the estimate k - 1.
Zonotope aux_cut_zonotope(const Case &c, const Data &d, const ReachSet<Set> &R, std::size_t k) {
    if (k == 0) {
        return c.X0;
    }
    const Zonotope &prev = R.time_point[k - 1].as<Zonotope>();
    return prev.linear_map(c.sys.A()).plus(d.drift[k - 1]).plus(d.W);
}

/// FRad-B's gain R C' (C R C' + F F')^-1 with R = A G G' A' + E E' of the zonotope Z [CORA.cpp].
Tensor aux_wang_gain(const Case &c, const Data &d, const Zonotope &Z) {
    const Tensor &A = c.sys.A(), &C = *c.sys.C();
    const Tensor G = Z.generators().matrix_transpose(), E = d.W.generators().matrix_transpose();
    const Tensor F = d.V.generators().matrix_transpose();
    const Tensor Rbar = A.matmul(G.matmul(G.matrix_transpose())).matmul(A.matrix_transpose()) +
                        E.matmul(E.matrix_transpose());
    const Tensor S = C.matmul(Rbar).matmul(C.matrix_transpose()) + F.matmul(F.matrix_transpose());
    return Rbar.matmul(C.matrix_transpose()).matmul(S.inv());
}

/// FRad-C's gain A P C' (C P C' + F F')^-1 of the estimate R, P = G' G, by the solve CORA.cpp uses.
Tensor aux_adaptive_gain(const Case &c, const Data &d, const Zonotope &R) {
    const Tensor &A = c.sys.A(), &C = *c.sys.C();
    const Tensor &G = R.generators();
    const Tensor FF = d.V.generators().matrix_transpose().matmul(d.V.generators());
    const Tensor PC = G.matrix_transpose().matmul(G).matmul(C.matrix_transpose());
    const Tensor S = C.matmul(PC) + FF;
    return S.solve(A.matmul(PC).matrix_transpose()).matrix_transpose();
}

/// VolMin-B's choice for the strip (c1 (1, n), phi): the generator of the candidate of least
/// det(G G'), -1 for the zonotope itself, as Zonotope::intersect_strip's "bravo" picks it.
int64_t aux_bravo_choice(const Zonotope &Z, const Tensor &c1, const Tensor &phi) {
    const Tensor G = Z.generators().matrix_transpose();
    const int64_t n = Z.dim(), m = G.shape().back();
    const Tensor along = c1.matmul(G);
    const double limit = 1e10 * machine_eps(G.dtype());
    const std::vector<double> a = along.data();
    const auto volume = [&](const Tensor &Gk) {
        return m < n ? 0.0 : Gk.svd()[1].square().prod(-2).item();
    };
    // the candidate of each generator that crosses the strip, against the least volume so far
    double least = volume(G);
    int64_t best = -1;
    for (int64_t j = 0; j < m; ++j) {
        if (!(std::abs(a[j]) > limit)) {
            continue;
        }
        const Tensor gj = G.slice(-1, j, j + 1), aj = along.slice(-1, j, j + 1);
        const Tensor shifted = G - gj.matmul(along.divide(aj));
        const Tensor at_j = G.arange_like(m).equal(G.full_like({1}, double(j))).reshape({1, m});
        const Tensor T =
            Tensor::where(at_j, gj.multiply(phi.divide(aj)).broadcast_to(G.shape()), shifted);
        const double vol = volume(T);
        if (vol < least) {
            least = vol;
            best = j;
        }
    }
    return best;
}


// The comparisons ---------------------------------------------------------------------------------

/// The zonotopes of CORA.cpp's estimates against those of the oracle's reply.
void aux_compare(const std::string &what, const ReachSet<Set> &R, const Json &reply) {
    const Json &out = reply.at("R");
    test::check(out.size() == R.time_point.size(), what + ": one estimate per measurement");
    const std::string dtype = cora::lean::dtype();
    for (std::size_t k = 0; k < out.size() && k < R.time_point.size(); ++k) {
        const std::string tag = what + ", estimate " + std::to_string(k);
        test::check(oracle::agree(tag, R.time_point[k].as<Zonotope>(),
                                  cora::lean::Zonotope::from_json(dtype, out[k])),
                    tag);
    }
}

/// The strip-based observer alg against the oracle with the cut, the gain (if any) and the order.
void aux_strip(const std::string &what, const Case &c, const alg::LinearObserve &alg,
               const char *cut, const std::optional<Tensor> &gain, int64_t order) {
    const ReachSet<Set> R = aux_observe(c, alg);
    Json request = aux_request("linearSysDT.observeStripBased", c);
    request.set("cut", cut).set("order", order);
    if (gain) {
        request.set("gain", aux_wire(*gain));
    }
    aux_compare(what, R, cora::lean::call(request));
}

/// The gains of the steps on the wire.
Json aux_gains(const std::vector<Tensor> &L) {
    Json out = Json::array();
    for (const Tensor &l : L) {
        out.push(aux_wire(l));
    }
    return out;
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("linearSysDT.observeStripBased", [](oracle::Random &rnd) {
        const Case c = aux_case(rnd, 6);
        const Data d = aux_data(c);
        const Tensor L = rnd.matrix(3, 2) * 0.3;
        // FRad-A, its gains formed by the oracle; PRad-A to PRad-D at a given gain
        aux_strip("FRad-A", c, alg::FRadA{.zonotope_order = 2}, "alamoFRad", std::nullopt, 2);
        aux_strip("PRad-A", c, alg::PRadA{.gain = L, .zonotope_order = 2}, "columns", L, 2);
        aux_strip("PRad-B", c, alg::PRadB{.gain = L, .zonotope_order = 3}, "gain", L, 3);
        aux_strip("PRad-C", c, alg::PRadC{.gain = L, .zonotope_order = 2}, "gain", L, 2);
        aux_strip("PRad-D", c, alg::PRadD{.gain = L, .zonotope_order = 20}, "gain", L, 20);
        // FRad-B: the gain of each step from the zonotope it cuts
        const ReachSet<Set> RB = aux_observe(c, alg::FRadB{.zonotope_order = 2});
        std::vector<Tensor> wang;
        wang.reserve(RB.time_point.size());
        for (std::size_t k = 0; k < RB.time_point.size(); ++k) {
            wang.push_back(aux_wang_gain(c, d, aux_cut_zonotope(c, d, RB, k)));
        }
        Json request = aux_request("linearSysDT.observeStripBased", c);
        request.set("cut", "gain").set("gains", aux_gains(wang)).set("order", int64_t(2));
        aux_compare("FRad-B", RB, cora::lean::call(request));
        // VolMin-B: the choice of each strip from the zonotope it cuts
        const ReachSet<Set> RV = aux_observe(c, alg::VolMinB{.zonotope_order = 3});
        const Tensor sigma = d.V.generators().abs().sum(0);
        Json choices = Json::array();
        for (std::size_t k = 0; k < RV.time_point.size(); ++k) {
            Zonotope Z = aux_cut_zonotope(c, d, RV, k);
            const Tensor y = d.y[k] - d.V.center();
            Json step = Json::array();
            // the strips one by one, each cut as CORA.cpp cuts it
            for (int64_t i = 0; i < 2; ++i) {
                const Tensor Ci = c.sys.C()->slice(0, i, i + 1), si = sigma.slice(0, i, i + 1);
                const Tensor yi = y.slice(0, i, i + 1);
                step.push(aux_bravo_choice(Z, Ci, si.expand_dims(-1)));
                Z = Z.intersect_strip(Ci, si, yi, "bravo");
            }
            choices.push(std::move(step));
        }
        Json bravo = aux_request("linearSysDT.observeStripBased", c);
        bravo.set("cut", "bravo").set("choices", std::move(choices)).set("order", int64_t(3));
        aux_compare("VolMin-B", RV, cora::lean::call(bravo));
    });
    oracle::run("linearSysDT.observePropagation", [](oracle::Random &rnd) {
        const Case c = aux_case(rnd, 6);
        const Data d = aux_data(c);
        const Tensor L = rnd.matrix(3, 2) * 0.3;
        // PRad-E and Nom-G at a given gain
        Json request = aux_request("linearSysDT.observePropagation", c);
        request.set("gain", aux_wire(L)).set("order", int64_t(2));
        aux_compare("PRad-E", aux_observe(c, alg::PRadE{.gain = L, .zonotope_order = 2}),
                    cora::lean::call(request));
        request.set("order", int64_t(3));
        aux_compare("Nom-G", aux_observe(c, alg::NomG{.gain = L, .zonotope_order = 3}),
                    cora::lean::call(request));
        // FRad-C: the gain of each step from the estimate before it
        const ReachSet<Set> R = aux_observe(c, alg::FRadC{.zonotope_order = 2});
        std::vector<Tensor> gains;
        gains.reserve(R.time_point.size());
        for (std::size_t k = 0; k + 1 < R.time_point.size(); ++k) {
            gains.push_back(aux_adaptive_gain(c, d, R.time_point[k].as<Zonotope>()));
        }
        Json adaptive = aux_request("linearSysDT.observePropagation", c);
        adaptive.set("gains", aux_gains(gains)).set("order", int64_t(2));
        aux_compare("FRad-C", R, cora::lean::call(adaptive));
    });
    oracle::run("linearSysDT.observeInterval", [](oracle::Random &rnd) {
        const Case c = aux_case(rnd, 6);
        const Tensor L = rnd.matrix(3, 2) * 0.3;
        // Hinf-G at a given gain: one box per measurement
        const ReachSet<Set> R = aux_observe(c, alg::HinfG{.gain = L});
        Json request = aux_request("linearSysDT.observeInterval", c);
        request.set("gain", aux_wire(L));
        const Json reply = cora::lean::call(request);
        const Json &out = reply.at("R");
        test::check(out.size() == R.time_point.size(), "Hinf-G: one estimate per measurement");
        for (std::size_t k = 0; k < out.size() && k < R.time_point.size(); ++k) {
            const std::string tag = "Hinf-G, estimate " + std::to_string(k);
            test::check(oracle::agree(tag, R.time_point[k].as<Interval>(),
                                      cora::lean::Interval::from_json(cora::lean::dtype(), out[k])),
                        tag);
        }
    });
    return test::finish("lean linear_sys_dt observe");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
