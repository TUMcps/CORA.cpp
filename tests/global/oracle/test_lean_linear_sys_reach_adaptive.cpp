// test_lean_linear_sys_reach_adaptive - the adaptive reachability of linear systems vs CORALean
//
// priv_reach_adaptive (the tuning of the zonotope verification, with its Taylor cache, inverse and
// 2-norm) against CORALean's LinearSys.reachAdaptiveTuningFloat (op linearSys.reachAdaptive), bit
// for bit at nearest on the lean backend: every output set, error, time, step size and budget of
// runs that share one cache and one save data, as verify runs them. Without and with an input set
// and a constant input, an output matrix, a singular A (the Taylor series of the constant input),
// verify with stretches that are verified already, a horizon whose first step diverges, and a
// refused error bound. e^{A dt} (eigen's) and libm's weights of the correction matrices are inputs.

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@linearSys/private/priv_reach_adaptive.m
// ORACLE: coracpp/global/taylor_lin_sys

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys/private/priv_reach_adaptive.h"
#include "dynamics/linear_sys/private/priv_taylor_lin_sys.h"
#include "dynamics/linear_sys/private/priv_verify_time.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using cora::Json;
using cora::Tensor;
using cora::dynamics::AdaptiveParams;
using cora::dynamics::AdaptiveResult;
using cora::dynamics::AdaptiveSaveData;
using cora::dynamics::TaylorLinSys;
using cora::dynamics::VerifyTime;
using cora::sets::Zonotope;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// A scalar for the wire: NaN is null, the infinities "inf" and "-inf".
Json aux_scalar(double x) {
    if (std::isnan(x)) {
        return Json();
    }
    if (std::isinf(x)) {
        return Json(x > 0 ? "inf" : "-inf");
    }
    return Json(cora::lean::Tensor::encode(x));
}

/// A list of scalars for the wire.
Json aux_scalars(const std::vector<double> &v) {
    Json out = Json::array();
    for (double x : v) {
        out.push(aux_scalar(x));
    }
    return out;
}

/// A matrix (r, c) for the wire, row by row.
Json aux_matrix(const Tensor &M) {
    const std::vector<int64_t> s = M.shape();
    return Json::object()
        .set("rows", s[0])
        .set("cols", s.size() > 1 ? s[1] : int64_t(1))
        .set("data", aux_scalars(M.data()));
}

/// A scalar of the wire.
double aux_read(const Json &j) {
    if (j.is_null()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (j.text == "inf" || j.text == "-inf") {
        return j.text == "inf" ? std::numeric_limits<double>::infinity()
                               : -std::numeric_limits<double>::infinity();
    }
    return cora::lean::Tensor::decode(j.text);
}

/// Whether a list of the wire is v, bit for bit up to the sign of zero, NaN equal to NaN.
bool aux_same(const Json &j, const std::vector<double> &v) {
    if (j.size() != v.size()) {
        return false;
    }
    for (std::size_t i = 0; i < v.size(); ++i) {
        const double a = aux_read(j[i]);
        if (!((std::isnan(a) && std::isnan(v[i])) || a == v[i])) {
            return false;
        }
    }
    return true;
}

/// Whether an output set of the wire is Z (both none, or the same center and generators).
bool aux_same(const Json &j, const std::optional<Zonotope> &Z) {
    if (j.is_null() || !Z) {
        return j.is_null() && !Z;
    }
    const Json &G = j.at("G");
    const std::vector<int64_t> s = Z->generators().shape();
    return aux_same(j.at("c"), Z->center().data()) && G.at("rows").text == std::to_string(s[0]) &&
           G.at("cols").text == std::to_string(s[1]) &&
           aux_same(G.at("data"), Z->generators().data());
}

/// e^{A dt} on the current backend, taken on eigen (the lean backend has no matrix exponential).
Tensor aux_expm(const Tensor &A, double dt) {
    const std::vector<double> data = A.data();
    const cora::Shape shape = A.shape();
    std::vector<double> e;
    {
        const cora::BackendScope eigen("eigen");
        e = (Tensor::from_data(data, shape) * dt).expm().data();
    }
    return Tensor::from_data(e, shape);
}

/// The weights i^(-i/(i-1)) - i^(-1/(i-1)) of the correction matrices, i = 2, ..., 76 (libm's).
std::vector<double> aux_weights() {
    std::vector<double> w;
    for (int i = 2; i <= 76; ++i) {
        w.push_back(std::pow(i, -double(i) / (i - 1)) - std::pow(i, -1.0 / (i - 1)));
    }
    return w;
}

/// A run: the error bound, verify, and the unverified times per specification.
struct Run {
    double error;
    bool verify;
    std::vector<VerifyTime> times;
};

/// The runs of one problem on one cache and save data against the oracle's replay.
void aux_compare(const std::string &what, const Tensor &A, const AdaptiveParams &params,
                 const std::vector<Run> &runs) {
    // CORA.cpp's runs, the exponentials they asked for recorded
    TaylorLinSys taylor(A);
    Json expm = Json::array();
    taylor.set_expm([&](double dt) {
        const Tensor E = aux_expm(A, dt);
        expm.push(Json::object().set("dt", aux_scalar(dt)).set("E", aux_matrix(E)));
        return E;
    });
    // one save data for all runs, as verify keeps it; a run that raises ends them
    AdaptiveSaveData savedata;
    std::vector<std::optional<AdaptiveResult>> results;
    for (const Run &run : runs) {
        try {
            results.emplace_back(cora::dynamics::priv_reach_adaptive(
                taylor, params, run.times, run.error, run.verify, savedata));
        } catch (const std::exception &) {
            results.emplace_back(std::nullopt);
            break;
        }
    }
    // the oracle's replay
    Json js = Json::array();
    for (const Run &run : runs) {
        Json times = Json::array();
        for (const VerifyTime &t : run.times) {
            Json ivs = Json::array();
            for (const auto &b : t.bounds) {
                ivs.push(aux_scalars({b[0], b[1]}));
            }
            times.push(std::move(ivs));
        }
        js.push(Json::object()
                    .set("error", aux_scalar(run.error))
                    .set("verify", run.verify)
                    .set("specTimes", std::move(times)));
    }
    // the request: the problem, the exponentials, the weights and the runs
    Json request = Json::object();
    request.set("op", "linearSys.reachAdaptive")
        .set("dtype", cora::lean::dtype())
        .set("A", aux_matrix(A))
        .set("GU", aux_matrix(params.GU))
        .set("u", aux_matrix(params.u_trans))
        .set("C", params.C ? aux_matrix(*params.C) : Json())
        .set("R0c", aux_scalars(params.R0.center().data()))
        .set("R0G", aux_matrix(params.R0.generators()))
        .set("tFinal", aux_scalar(params.t_final))
        .set("expm", std::move(expm))
        .set("weights", aux_scalars(aux_weights()))
        .set("runs", std::move(js));
    const Json reply = cora::lean::call(request);
    const Json &out = reply.at("runs");
    test::check(out.size() == results.size(), what + ": as many runs");
    // every run: raised alike, or every output the same
    for (std::size_t r = 0; r < results.size() && r < out.size(); ++r) {
        const std::string tag = what + ", run " + std::to_string(r);
        const Json &o = out[r];
        test::check(o.at("raised").is_null() == results[r].has_value(),
                    tag + ": both raise or neither");
        if (!results[r] || !o.at("raised").is_null()) {
            continue;
        }
        // the times, budgets, errors and the bookkeeping's consistency
        const AdaptiveResult &R = *results[r];
        test::check(aux_same(o.at("time"), R.time) && aux_same(o.at("timeStep"), R.time_step),
                    tag + ": the times and step sizes");
        test::check(aux_same(o.at("budget"), R.budget), tag + ": the budgets of the reduction");
        test::check(aux_same(o.at("timeIntervalError"), R.time_interval_error) &&
                        aux_same(o.at("timePointError"), R.time_point_error),
                    tag + ": the errors");
        test::check(o.at("internalOk").boolean == R.internal_checks_ok,
                    tag + ": the consistency of the bookkeeping");
        // the output sets of every step
        bool sets = o.at("timeInterval").size() == R.time_interval.size() &&
                    o.at("timePoint").size() == R.time_point.size();
        for (std::size_t k = 0; sets && k < R.time_interval.size(); ++k) {
            sets = aux_same(o.at("timeInterval")[k], R.time_interval[k]);
        }
        for (std::size_t k = 0; sets && k < R.time_point.size(); ++k) {
            sets = aux_same(o.at("timePoint")[k], R.time_point[k]);
        }
        test::check(sets, tag + ": every output set");
    }
}

/// The parameters of a problem.
AdaptiveParams aux_params(const Tensor &c, const Tensor &G, const Tensor &GU, const Tensor &u,
                          std::optional<Tensor> C, double t_final) {
    return {Zonotope(c, G), GU, u, std::move(C), t_final};
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available()) {
        return 0;
    }
    oracle::run("linearSys.reachAdaptive", [](oracle::Random &rnd) {
        // the lean backend only: e^{A dt} is an input there, the others compute their own
        if (oracle::pass() != "lean") {
            return;
        }
        // no input set, no constant input: the homogeneous solution and its curvature only
        {
            const Tensor A = Tensor::from_data({-1.0, 2.0, -2.0, -1.0}, {2, 2});
            const AdaptiveParams P =
                aux_params(Tensor::from_data({1.0, 0.5}, {2}), rnd.matrix(2, 2) * 0.1,
                           Tensor::zeros({2, 0}), Tensor::zeros({2, 1}), std::nullopt, 1.0);
            aux_compare("homogeneous", A, P, {{0.05, false, {}}});
        }
        // an input set and a constant input, an output matrix; a second run with a smaller error
        for (int n : {3, 4}) {
            const Tensor A = rnd.matrix(n, n) - Tensor::eye(n) * 2.0;
            const AdaptiveParams P =
                aux_params(rnd.matrix(n, 1).squeeze(-1), rnd.matrix(2, n) * 0.2,
                           rnd.matrix(n, 2) * 0.1, rnd.matrix(n, 1) * 0.5, rnd.matrix(2, n), 2.0);
            aux_compare("input set, n = " + std::to_string(n), A, P,
                        {{0.1, false, {}}, {0.03, false, {}}});
        }
        // a singular A: the particular solution of the constant input by its Taylor series
        {
            const Tensor A = Tensor::from_data({0.0, 1.0, 0.0, 0.0}, {2, 2});
            const AdaptiveParams P = aux_params(
                Tensor::from_data({0.0, 1.0}, {2}), Tensor::from_data({0.1, 0.0, 0.0, 0.1}, {2, 2}),
                Tensor::from_data({0.0, 0.05}, {2, 1}), Tensor::from_data({0.0, 1.0}, {2, 1}),
                std::nullopt, 1.0);
            aux_compare("singular A", A, P, {{0.02, false, {}}});
        }
        // verify: the unverified stretches of two specifications, refined twice as verify does
        {
            const Tensor A =
                Tensor::from_data({-0.5, 3.0, 0.0, -3.0, -0.5, 0.0, 0.0, 0.0, -1.0}, {3, 3});
            const AdaptiveParams P =
                aux_params(Tensor::from_data({1.0, 1.0, 0.5}, {3}), rnd.matrix(3, 3) * 0.05,
                           rnd.matrix(3, 1) * 0.05, Tensor::from_data({0.2, 0.0, 0.1}, {3, 1}),
                           Tensor::from_data({1.0, 0.0, 1.0}, {1, 3}), 4.0);
            const std::vector<VerifyTime> times{VerifyTime({{0.0, 1.0}, {2.5, 3.0}}),
                                                VerifyTime({{0.5, 1.5}})};
            const std::vector<VerifyTime> later{VerifyTime({{0.25, 0.75}}),
                                                VerifyTime({{2.6, 3.0}})};
            aux_compare("verify", A, P,
                        {{0.2, true, times}, {0.05, true, later}, {0.01, true, later}});
        }
        // a long horizon of a fast system: the first trials diverge and shrink by ten
        {
            const Tensor A = Tensor::from_data({-30.0, 40.0, -40.0, -30.0}, {2, 2});
            const AdaptiveParams P = aux_params(
                Tensor::from_data({1.0, 0.0}, {2}), Tensor::from_data({0.1, 0.0}, {1, 2}),
                Tensor::from_data({0.1, 0.0}, {2, 1}), Tensor::zeros({2, 1}), std::nullopt, 5.0);
            aux_compare("diverging first trial", A, P, {{0.5, false, {}}});
        }
        // a margin that is not positive: both refuse it
        {
            const Tensor A = Tensor::from_data({-1.0, 0.0, 0.0, -1.0}, {2, 2});
            const AdaptiveParams P = aux_params(
                Tensor::from_data({1.0, 0.0}, {2}), Tensor::from_data({0.1, 0.0}, {1, 2}),
                Tensor::zeros({2, 0}), Tensor::zeros({2, 1}), std::nullopt, 1.0);
            aux_compare("zero error bound", A, P, {{0.0, false, {}}});
        }
    });
    return test::finish("lean linearSys reach_adaptive");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
