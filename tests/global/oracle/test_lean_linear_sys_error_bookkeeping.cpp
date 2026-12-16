// test_lean_linear_sys_error_bookkeeping - the adaptive algorithm's error bookkeeping vs CORALean
//
// LinErrorBound (priv_lin_error_bound), the bookkeeping of priv_reach_adaptive, against CORALean's
// LinearSys.linErrorBoundFloat, bit for bit at nearest: runs that drive it as the adaptive loop
// does, with errors of the forms a dt^2 + b dt of random coefficients, every output and the state
// after the last call compared. An input set and none, steps computed in full and not, the
// approximation functions and the bisection, the share of the reduction error from e^{A dt}
// (eigen's matrix exponential as an input; on the lean backend only, whose products the oracle's
// are), an ill-conditioned fit and a refused constructor.

// Authors:       Claude Opus 5.5
// Written:       16-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: coracpp/global/lin_error_bound

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/json.h"
#include "cora/global/oracle/linear_sys.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/tensor/tensor.h"
#include "dynamics/linear_sys/private/priv_lin_error_bound.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

using cora::Json;
using cora::Tensor;
using cora::dynamics::LinErrorBound;
using cora::lean::lin_error_bound_scalar;
using cora::lean::lin_error_bound_value;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether two doubles are the same bits, all NaNs alike.
bool aux_same(double a, double b) {
    if (std::isnan(a) || std::isnan(b)) {
        return std::isnan(a) && std::isnan(b);
    }
    return a == b && std::signbit(a) == std::signbit(b);
}

/// The calls on CORA.cpp's object, recorded as the op's events with CORA.cpp's outputs.
struct Recorder {
    LinErrorBound b;
    Json events = Json::array();
    std::vector<Json> outputs;

    Recorder(double emax, double t_final) : b(emax, t_final) {}

    /// An event {"m": m, ...} and its output.
    void push(Json e, Json out = Json()) {
        events.push(std::move(e));
        outputs.push_back(std::move(out));
    }

    static Json event(const char *m) { return Json::object().set("m", m); }

    /// The assignment of a property priv_reach_adaptive writes itself, entry [k][it].
    void set(const char *field, int k, int it, double v, std::vector<std::vector<double>> &list) {
        // the list grows as MATLAB's does when an element is assigned
        if (static_cast<int>(list.size()) <= k) {
            list.resize(k + 1);
        }
        if (static_cast<int>(list[k].size()) <= it) {
            list[k].resize(it + 1, 0.0);
        }
        list[k][it] = v;
        push(event("set")
                 .set("field", field)
                 .set("k", k)
                 .set("kIter", it)
                 .set("value", lin_error_bound_scalar(v)));
    }

    void set_flag(const char *field, int k, int it, bool v, std::vector<std::vector<char>> &list) {
        // the list grows as MATLAB's does when an element is assigned
        if (static_cast<int>(list.size()) <= k) {
            list.resize(k + 1);
        }
        if (static_cast<int>(list[k].size()) <= it) {
            list[k].resize(it + 1, 0);
        }
        list[k][it] = static_cast<char>(v);
        push(event("set").set("field", field).set("k", k).set("kIter", it).set("value", v));
    }

    void set_step_red(int k, double v) {
        if (static_cast<int>(b.step_red.size()) <= k) {
            b.step_red.resize(k + 1);
        }
        b.step_red[k] = v;
        push(event("set")
                 .set("field", "stepRed")
                 .set("k", k)
                 .set("value", lin_error_bound_scalar(v)));
    }

    // the scalars
    void set_use_approx_fun(bool v) {
        b.use_approx_fun = v;
        push(event("set").set("field", "useApproxFun").set("value", v));
    }

    void set_bound_red_max(double v) {
        b.bound_red_max = v;
        push(event("set").set("field", "boundRedMax").set("value", lin_error_bound_scalar(v)));
    }

    // the methods
    void next_bounds(double dt, double t, int k, int it) {
        b.next_bounds(dt, t, k, it);
        push(event("nextBounds")
                 .set("timeStep", lin_error_bound_scalar(dt))
                 .set("t", lin_error_bound_scalar(t))
                 .set("k", k)
                 .set("kIter", it));
    }

    void accumulate(int k, int it) {
        b.accumulate_errors(k, it);
        push(event("accumulateErrors").set("k", k).set("kIter", it));
    }

    void remove_redundant(int k, int it) {
        b.remove_redundant_values(k, it);
        push(event("removeRedundantValues").set("k", k).set("kIter", it));
    }

    std::pair<double, double> full_errors(int k) {
        // the two errors are the event's output
        double c = 0, tp = 0;
        b.full_errors(k, c, tp);
        push(event("fullErrors").set("k", k),
             Json::array().push(lin_error_bound_scalar(c)).push(lin_error_bound_scalar(tp)));
        return {c, tp};
    }

    void check_errors(const std::vector<double> &err, const std::vector<double> &tp) {
        bool ok = true;
        const bool res = b.check_errors(err, tp, ok);
        Json je = Json::array(), jt = Json::array();
        for (double x : err) {
            je.push(lin_error_bound_scalar(x));
        }
        for (double x : tp) {
            jt.push(lin_error_bound_scalar(x));
        }
        push(event("checkErrors").set("RoutError", je).set("RoutTpError", jt),
             Json::object().set("res", res).set("internalOk", ok));
    }

    void reduction(const Tensor &e_a_dt, const Tensor &GU) {
        // e^{A dt} and GU go to the oracle as exact matrices
        b.compute_error_bound_reduction_exp(e_a_dt, GU);
        push(event("computeErrorBoundReduction")
                 .set("eAdt", cora::lean::Wire(cora::lean::Tensor(e_a_dt)).json)
                 .set("GU", cora::lean::Wire(cora::lean::Tensor(GU)).json));
    }

    /// false where CORA.cpp raises an error (the replay ends there).
    bool update_coefficients(int k, int it, bool fc) {
        push(event("updateCoefficientsApproxFun").set("k", k).set("kIter", it).set("fullcomp", fc));
        try {
            b.update_coefficients_approx_fun(k, it, fc);
        } catch (const std::exception &) {
            outputs.back() = Json::object().set("failed", true);
            return false;
        }
        return true;
    }

    void update_bisection(int k, int it, bool is_u, double dt) {
        b.update_bisection(k, it, is_u, dt);
        push(event("updateBisection")
                 .set("k", k)
                 .set("kIter", it)
                 .set("isU", is_u)
                 .set("timeStep", lin_error_bound_scalar(dt)));
    }

    double estimate(double t, int k, int it, bool fc, double dt, double max_dt, bool is_u) {
        // the proposal is the event's output
        const double next = b.estimate_time_step_size(t, k, it, fc, dt, max_dt, is_u);
        push(event("estimateTimeStepSize")
                 .set("t", lin_error_bound_scalar(t))
                 .set("k", k)
                 .set("kIter", it)
                 .set("fullcomp", fc)
                 .set("timeStep", lin_error_bound_scalar(dt))
                 .set("maxTimeStep", lin_error_bound_scalar(max_dt))
                 .set("isU", is_u),
             lin_error_bound_scalar(next));
        return next;
    }
};

/// Whether a scalar, a list or a list of lists of the state is CORA.cpp's.
bool aux_same_list(const Json &j, const std::vector<double> &v) {
    // the lengths, then entry by entry
    if (j.size() != v.size()) {
        return false;
    }
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (!aux_same(lin_error_bound_value(j[i]), v[i])) {
            return false;
        }
    }
    return true;
}

bool aux_same_lists(const Json &j, const std::vector<std::vector<double>> &v) {
    if (j.size() != v.size()) {
        return false;
    }
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (!aux_same_list(j[i], v[i])) {
            return false;
        }
    }
    return true;
}

bool aux_same_flags(const Json &j, const std::vector<std::vector<char>> &v) {
    // the lengths, then flag by flag
    if (j.size() != v.size()) {
        return false;
    }
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (j[i].size() != v[i].size()) {
            return false;
        }
        for (std::size_t q = 0; q < v[i].size(); ++q) {
            if (j[i][q].boolean != (v[i][q] != 0)) {
                return false;
            }
        }
    }
    return true;
}

/// Whether the oracle's state is CORA.cpp's object, property by property (the first that differs
/// is named).
bool aux_same_state(const Json &s, const LinErrorBound &b, std::string &differs) {
    // a scalar and a bracket of the state
    const auto scalar = [&](const char *key, double v) {
        return aux_same(lin_error_bound_value(s.at(key)), v);
    };
    const auto bracket = [&](const char *key, double ts, double err, double perc, bool ok) {
        const Json &br = s.at(key);
        return aux_same(lin_error_bound_value(br.at("timeStep")), ts) &&
               aux_same(lin_error_bound_value(br.at("err")), err) &&
               aux_same(lin_error_bound_value(br.at("perc")), perc) && br.at("ok").boolean == ok;
    };
    // every property under the oracle's name: the errors and bounds first
    const std::vector<std::pair<const char *, bool>> checks = {
        {"emax", scalar("emax", b.emax)},
        {"tFinal", scalar("tFinal", b.t_final)},
        {"timeSteps", aux_same_lists(s.at("timeSteps"), b.time_steps)},
        {"stepAcc", aux_same_lists(s.at("stepAcc"), b.step_acc)},
        {"stepRed", aux_same_list(s.at("stepRed"), b.step_red)},
        {"seqNonacc", aux_same_lists(s.at("seqNonacc"), b.seq_nonacc)},
        {"cumAcc", aux_same_list(s.at("cumAcc"), b.cum_acc)},
        {"cumRed", aux_same_list(s.at("cumRed"), b.cum_red)},
        // the bounds and their flags
        {"boundAcc", aux_same_lists(s.at("boundAcc"), b.bound_acc)},
        {"boundRed", aux_same_lists(s.at("boundRed"), b.bound_red)},
        {"boundRedMax", scalar("boundRedMax", b.bound_red_max)},
        {"boundRem", aux_same_lists(s.at("boundRem"), b.bound_rem)},
        {"boundRemacc", aux_same_list(s.at("boundRemacc"), b.bound_remacc)},
        {"boundAccOk", aux_same_flags(s.at("boundAccOk"), b.bound_acc_ok)},
        {"boundNonaccOk", aux_same_flags(s.at("boundNonaccOk"), b.bound_nonacc_ok)},
        // the individual errors
        {"idvPUtkplus1", aux_same_lists(s.at("idvPUtkplus1"), b.idv_pu_tkplus1)},
        {"idvF", aux_same_lists(s.at("idvF"), b.idv_f)},
        {"idvG", aux_same_lists(s.at("idvG"), b.idv_g)},
        {"idvLinComb", aux_same_lists(s.at("idvLinComb"), b.idv_lin_comb)},
        {"idvPUtauk", aux_same_lists(s.at("idvPUtauk"), b.idv_pu_tauk)},
        // the approximation functions and the brackets
        {"useApproxFun", s.at("useApproxFun").boolean == b.use_approx_fun},
        {"coeffPUtkplus1",
         aux_same_list(s.at("coeffPUtkplus1"), {b.coeff_pu_tkplus1_a, b.coeff_pu_tkplus1_b})},
        {"coeffF", aux_same_list(s.at("coeffF"), {b.coeff_f_a, b.coeff_f_b})},
        {"coeffG", aux_same_list(s.at("coeffG"), {b.coeff_g_a, b.coeff_g_b})},
        {"coeffLinCombB", scalar("coeffLinCombB", b.coeff_lin_comb_b)},
        {"coeffPUtaukB", scalar("coeffPUtaukB", b.coeff_pu_tauk_b)},
        {"lbAcc", bracket("lbAcc", b.bisect_lb_time_step_acc, b.bisect_lb_acc, b.bisect_lb_acc_perc,
                          b.bisect_lb_accok)},
        {"ubAcc", bracket("ubAcc", b.bisect_ub_time_step_acc, b.bisect_ub_acc, b.bisect_ub_acc_perc,
                          b.bisect_ub_accok)},
        {"lbNonacc", bracket("lbNonacc", b.bisect_lb_time_step_nonacc, b.bisect_lb_nonacc,
                             b.bisect_lb_nonacc_perc, b.bisect_lb_nonaccok)},
        {"ubNonacc", bracket("ubNonacc", b.bisect_ub_time_step_nonacc, b.bisect_ub_nonacc,
                             b.bisect_ub_nonacc_perc, b.bisect_ub_nonaccok)}};
    for (const auto &[key, same] : checks) {
        if (!same) {
            differs = key;
            return false;
        }
    }
    return true;
}

/// Whether two outputs of the op agree: scalars bit for bit, lists entrywise, objects by flag.
bool aux_same_output(const Json &a, const Json &b) {
    if (a.kind == Json::Kind::array) {
        return b.kind == Json::Kind::array && a.size() == b.size() && a.size() == 2 &&
               aux_same(lin_error_bound_value(a[0]), lin_error_bound_value(b[0])) &&
               aux_same(lin_error_bound_value(a[1]), lin_error_bound_value(b[1]));
    }
    if (a.kind == Json::Kind::object || b.kind == Json::Kind::object) {
        if (a.kind != b.kind) {
            return false;
        }
        for (const char *key : {"res", "internalOk", "failed"}) {
            const Json *x = a.find(key), *y = b.find(key);
            if ((x == nullptr) != (y == nullptr) || (x && x->boolean != y->boolean)) {
                return false;
            }
        }
        return true;
    }
    return aux_same(lin_error_bound_value(a), lin_error_bound_value(b));
}

/// The replay of the recorded calls by the oracle agrees with CORA.cpp's outputs and object.
void aux_compare(const std::string &name, Recorder &rec, bool failed) {
    const cora::lean::LinErrorBoundReplay r =
        cora::lean::lin_error_bound(rec.b.emax, rec.b.t_final, rec.events);
    test::check(r.failed == failed, name + ": the replay ends where CORA.cpp's run does");
    bool same = r.outputs.size() == rec.outputs.size();
    if (!same) {
        std::cerr << name << ": " << r.outputs.size() << " outputs, CORA.cpp " << rec.outputs.size()
                  << "\n";
    }
    for (std::size_t i = 0; same && i < rec.outputs.size(); ++i) {
        if (!aux_same_output(rec.outputs[i], r.outputs[i])) {
            std::cerr << name << ": output " << i << " is " << r.outputs[i].dump() << ", CORA.cpp "
                      << rec.outputs[i].dump() << "\n";
            same = false;
        }
    }
    test::check(same, name + ": every output is exactly the oracle's");
    // after CORA's error the object is not used again
    if (failed) {
        return;
    }
    std::string differs;
    const bool state = aux_same_state(r.state, rec.b, differs);
    if (!state) {
        std::cerr << name << ": the property " << differs << " differs\n";
    }
    test::check(state, name + ": the object is exactly the oracle's");
}

/// The errors of a run: e(dt) = a dt^2 + b dt per kind, positive coefficients.
struct ErrorModel {
    double pu_a, pu_b, f_a, f_b, g_a, lin, tauk;
};

/// How a run is driven.
struct Run {
    double emax, t_final, max_dt, dt0;
    bool is_u;
    int partial_every; // every this many steps not in full (0: all in full)
    int steps;
};

/// The adaptive loop of priv_reach_adaptive on the model's errors: trials until both errors meet
/// their bounds and one is close to it, or at most six; then the reduction error, the sums and the
/// full errors; at the end the check. False if CORA.cpp raised its error (the run ends there).
bool aux_drive(Recorder &rec, const Run &run, const ErrorModel &m, test::oracle::Random &rnd) {
    LinErrorBound &b = rec.b;
    double t = 0, dt = run.dt0;
    std::vector<double> rout, rtp;
    // step by step up to the horizon, each by its trials
    for (int k = 0; k < run.steps && t < run.t_final; ++k) {
        const bool fc = run.partial_every == 0 || k % run.partial_every != 1;
        int chosen = 0;
        for (int it = 0; it < 6; ++it) {
            rec.next_bounds(dt, t, k, it);
            // the errors of the trial: NaN where the step is not computed in full
            const double nan = std::nan("");
            const double grow = 1.0 + 0.1 * k;
            rec.set("idvPUtkplus1", k, it, grow * (m.pu_a * dt * dt + m.pu_b * dt),
                    b.idv_pu_tkplus1);
            rec.set("idvF", k, it, fc ? m.f_a * dt * dt + m.f_b * dt : nan, b.idv_f);
            rec.set("idvG", k, it, fc ? m.g_a * dt * dt : nan, b.idv_g);
            rec.set("idvLinComb", k, it, fc ? m.lin * dt : nan, b.idv_lin_comb);
            rec.set("idvPUtauk", k, it, fc ? m.tauk * dt : nan, b.idv_pu_tauk);
            rec.set("seqNonacc", k, it,
                    b.idv_lin_comb[k][it] + b.idv_pu_tauk[k][it] + b.idv_f[k][it] + b.idv_g[k][it],
                    b.seq_nonacc);
            rec.set("stepAcc", k, it, b.idv_pu_tkplus1[k][it], b.step_acc);
            // the coefficients, the flags as priv_reach_adaptive sets them, the bracket
            if (!rec.update_coefficients(k, it, fc)) {
                return false;
            }
            rec.set_flag("boundAccOk", k, it, b.step_acc[k][it] < b.bound_acc[k][it],
                         b.bound_acc_ok);
            rec.set_flag("boundNonaccOk", k, it, b.seq_nonacc[k][it] < b.bound_rem[k][it] || !fc,
                         b.bound_nonacc_ok);
            rec.update_bisection(k, it, run.is_u, dt);
            chosen = it;
            // accepted if both errors are ok and one is close to its bound, else a new proposal
            const bool ok = b.bound_acc_ok[k][it] && (!fc || b.bound_nonacc_ok[k][it]);
            const bool close = b.step_acc[k][it] > 0.90 * b.bound_acc[k][it] ||
                               (fc && b.seq_nonacc[k][it] > 0.90 * b.bound_rem[k][it]);
            if (ok && (close || dt == run.max_dt || it == 5)) {
                break;
            }
            const double next = rec.estimate(t, k, it, fc, dt, run.max_dt, run.is_u);
            if (!(next > 0) || !std::isfinite(next) || it == 5) {
                break;
            }
            // a step size tried before is reused, as priv_reach_adaptive does
            const double nd = std::min(next, run.t_final - t);
            bool tried = false;
            for (int p = 0; p <= it; ++p) {
                tried = tried || b.time_steps[k][p] == nd;
            }
            if (tried) {
                break;
            }
            dt = nd;
        }
        // the chosen trial: the reduction error, the sums, the full errors
        const double dt_chosen = b.time_steps[k][chosen];
        rec.set_step_red(k, run.is_u ? rnd.uniform(0.2, 0.9) * b.bound_red[k][chosen] : 0.0);
        rec.accumulate(k, chosen);
        rec.remove_redundant(k, chosen);
        const auto [c, tp] = rec.full_errors(k);
        rout.push_back(c);
        rtp.push_back(tp);
        t += dt_chosen;
        dt = dt_chosen;
        if (k == 0) {
            rec.set_use_approx_fun(true);
        }
    }
    rec.check_errors(rout, rtp);
    rec.check_errors(rout, {});
    return true;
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

/// A random error model of the given scale.
ErrorModel aux_model(test::oracle::Random &rnd, double s) {
    return {s * rnd.uniform(0.5, 2.0),  s * rnd.uniform(0.01, 0.1), s * rnd.uniform(0.5, 2.0),
            s * rnd.uniform(0.0, 0.05), s * rnd.uniform(0.1, 1.0),  s * rnd.uniform(0.01, 0.2),
            s * rnd.uniform(0.01, 0.2)};
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!test::oracle::available()) {
        return 0;
    }
    test::oracle::run("linearSys.linErrorBound", [](test::oracle::Random &rnd) {
        // an input set: the share of the reduction error from e^{A dt}, on the lean backend
        for (int n : {2, 3, 4}) {
            Recorder rec(0.05, 2.0);
            const Tensor A = rnd.matrix(n, n) - Tensor::eye(n) * 2.0;
            const Tensor GU = rnd.matrix(n, 2) * 0.1;
            if (test::oracle::pass() == "lean") {
                rec.reduction(aux_expm(A, 2.0 / 100), GU);
            } else {
                rec.set_bound_red_max(0.05 * (37 * (1.0 / 999)));
            }
            const bool done =
                aux_drive(rec, {0.05, 2.0, 0.5, 0.5, true, 0, 12}, aux_model(rnd, 0.05), rnd);
            aux_compare("input set, n = " + std::to_string(n), rec, !done);
        }
        // no input generators: no share for the reduction
        {
            Recorder rec(0.1, 1.0);
            if (test::oracle::pass() == "lean") {
                rec.reduction(Tensor::eye(2), Tensor::zeros({2, 1}));
            }
            const bool done =
                aux_drive(rec, {0.1, 1.0, 1.0, 1.0, true, 3, 10}, aux_model(rnd, 0.2), rnd);
            aux_compare("no input generators, steps not in full", rec, !done);
            // with A itself, CORA.cpp's entry point skips the reduction share too
            LinErrorBound z(0.1, 1.0);
            z.compute_error_bound_reduction(Tensor::eye(2), Tensor::zeros({2, 1}));
            test::check(z.bound_red_max == 0.0, "no input generators: no reduction share from A");
        }
        // no input set: the bisection of the non-accumulating error only, at several scales
        for (double scale : {0.01, 0.003, 0.03}) {
            Recorder rec(0.02, 3.0);
            rec.set_bound_red_max(0.0);
            const bool done =
                aux_drive(rec, {0.02, 3.0, 3.0, 3.0, false, 2, 10}, aux_model(rnd, scale), rnd);
            aux_compare("no input set, scale " + std::to_string(scale), rec, !done);
        }
        // large errors at the first guess: the first step shrinks
        {
            Recorder rec(1e-4, 1.0);
            rec.set_use_approx_fun(true);
            const bool done =
                aux_drive(rec, {1e-4, 1.0, 1.0, 1.0, true, 0, 4}, aux_model(rnd, 1.0), rnd);
            aux_compare("first guess far too large", rec, !done);
        }
        // the same step size twice: the fit of the approximation functions is ill-conditioned
        {
            Recorder rec(0.05, 1.0);
            rec.set_use_approx_fun(true);
            bool failed = false;
            for (int it = 0; it < 2 && !failed; ++it) {
                rec.next_bounds(0.25, 0.0, 0, it);
                rec.set("idvPUtkplus1", 0, it, 0.001, rec.b.idv_pu_tkplus1);
                failed = !rec.update_coefficients(0, it, false);
            }
            test::check(failed, "ill-conditioned: CORA.cpp raises its error");
            aux_compare("ill-conditioned fit", rec, true);
        }
        // a margin that is not positive: the constructor refuses it
        {
            bool refused = false;
            try {
                LinErrorBound bad(0.0, 1.0);
            } catch (const std::exception &) {
                refused = true;
            }
            const cora::lean::LinErrorBoundReplay r =
                cora::lean::lin_error_bound(0.0, 1.0, Json::array());
            test::check(refused && r.failed, "zero margin: both refuse it");
        }
    });
    return test::finish("lean linearSys error bookkeeping");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
