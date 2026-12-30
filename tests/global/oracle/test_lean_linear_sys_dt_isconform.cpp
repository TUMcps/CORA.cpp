// test_lean_linear_sys_dt_isconform - measured outputs that exact factors of the sets prove
//
// While the programs are checked, a measurement conforms only if factors of the sets are proved to
// give a run to it. The flags are those of CORALean's LinearSysDT.conformCertified
// (conformCertified_sound), which is handed the solver's factors: the finite horizon, and the
// infinite one as the two finite ones of Corollary 1. The sets that conform and conf_synth_gray
// synthesize hold every measurement, proved the same way.
//
// See also: LinearSysDT::isconform

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@linearSysDT/isconform_dyn.m [one-sided]
// ORACLE: contDynamics/@linearSysDT/confSynth_dyn.m [one-sided]
// ORACLE: contDynamics/@linearSysDT/confSynth_gray.m [one-sided]
// ORACLE: contDynamics/@contDynamics/isconform.m [one-sided]

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/conformance.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys_dt/conf_synth_gray.h"
#include "cora/dynamics/linear_sys_dt/linear_sys_dt.h"
#include "cora/dynamics/trajectory/trajectory.h"
#include "cora/global/json.h"
#include "cora/global/linprog.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/scalars.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/linear_sys_dt/private/priv.h"
#include "oracle_testing.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

constexpr double kStep = 0.5;

using Request = std::vector<lean::Operand>;

/// How many flags were 1 and 0, over all cases.
int count_in = 0, count_out = 0;


// Requests ----------------------------------------------------------------------------------------

/// A vector as a column on the wire.
Tensor aux_column(const Tensor &v) { return v.reshape({v.numel(), 1}); }

/// The system and the sets as the oracle reads them; what is absent is left out.
Request aux_model(const LinearSysDT &sys, const ReachProblem<> &problem) {
    const Tensor &A = sys.A();
    Request req{{"A", lean::Wire(A)},
                {"C", lean::Wire(sys.C() ? *sys.C() : A.eye_like(sys.dim()))},
                {"X0", lean::Zonotope(*problem.initial_set)}};
    const auto put = [&](const char *name, const std::optional<Tensor> &M, bool vector) {
        if (M) {
            req.push_back({name, lean::Wire(vector ? aux_column(*M) : *M)});
        }
    };
    put("B", sys.B(), false);
    put("c", sys.c(), true);
    put("D", sys.D(), false);
    put("k", sys.k(), true);
    // a set without its matrix enters the states or the outputs directly
    if (problem.disturbance_set) {
        req.push_back({"E", lean::Wire(sys.E() ? *sys.E() : A.eye_like(sys.dim()))});
        req.push_back({"W", lean::Zonotope(*problem.disturbance_set)});
    }
    if (problem.noise_set) {
        req.push_back({"F", lean::Wire(sys.F() ? *sys.F() : A.eye_like(sys.output_dim()))});
        req.push_back({"V", lean::Zonotope(*problem.noise_set)});
    }
    // the zero set stands in for an absent U of a system with inputs
    if (sys.input_dim() > 0) {
        const int64_t m = sys.input_dim();
        const Zonotope zero(A.zeros_like({m}), A.zeros_like({1, m}));
        req.push_back({"U", lean::Zonotope(problem.input_set.value_or(zero))});
    }
    return req;
}

/// One measurement: the step, the outputs (null where NaN) and the solver's factors.
Json aux_sample(int64_t k, const double *y, int64_t p,
                const std::optional<std::vector<double>> &a) {
    Json outputs = Json::array();
    for (int64_t i = 0; i < p; ++i) {
        outputs.push(std::isnan(y[i]) ? Json() : lean::wire_scalars({y[i]}).items.front());
    }
    return Json::object()
        .set("k", Json(k))
        .set("y", outputs)
        .set("a", a ? lean::wire_scalars(*a) : Json());
}

/// The flags of the oracle (M S K) for a finite horizon, one request per test case.
std::vector<double> aux_flags(const LinearSysDT &sys, const Trajectory &suite,
                              const ReachProblem<> &problem, double tol) {
    const ConformSetup setup = priv_conform_setup(sys, suite, problem);
    const ConformFactors hints = priv_conform_factors(setup, priv_conform_data(setup));
    const int64_t M = setup.y.size(0), S = setup.y.size(1), K = setup.y.size(2);
    const int64_t p = setup.y.size(3), m = sys.input_dim();
    const std::vector<double> y = setup.y.data();
    std::vector<double> flags;
    for (int64_t test = 0; test < M; ++test) {
        Request req = aux_model(sys, problem);
        req.push_back({"x0", lean::Wire(aux_column(setup.x0.slice(0, test, test + 1)))});
        if (m > 0) {
            req.push_back(
                {"u", lean::Wire(setup.u.slice(0, test, test + 1).squeeze(0).slice(1, 0, m))});
        }
        // every measurement of the test case with the factors that the solver found
        Json samples = Json::array();
        for (int64_t at = test * S * K; at < (test + 1) * S * K; ++at) {
            samples.push(aux_sample(at % K, y.data() + at * p, p, hints[std::size_t(at)]));
        }
        req.push_back({"samples", lean::Wire(samples, lean::dtype())});
        req.push_back({"tol", lean::Wire(lean::wire_scalars({tol}).items.front(), lean::dtype())});
        for (const bool f :
             lean::ask("linearSysDT.conformExact", req).get<std::vector<bool>>("value")) {
            flags.push_back(f ? 1.0 : 0.0);
            (f ? count_in : count_out) += 1;
        }
    }
    return flags;
}


// Cases -------------------------------------------------------------------------------------------

/// A system of 2 states and 2 outputs, with an input, offsets, a disturbance and noise, or without
/// all of them.
LinearSysDT aux_system(oracle::Random &rnd, bool full) {
    const Tensor A = rnd.matrix(2, 2) * 0.4;
    if (!full) {
        return LinearSysDT(A, kStep);
    }
    return LinearSysDT(A, rnd.matrix(2, 1), rnd.point(2), rnd.matrix(2, 2), rnd.matrix(2, 1),
                       rnd.point(2), rnd.matrix(2, 1), rnd.matrix(2, 1), kStep);
}

/// The sets of the system.
ReachProblem<> aux_sets(oracle::Random &rnd, bool full) {
    ReachProblem<> P;
    P.initial_set = Zonotope(rnd.point(2) * 0.1, rnd.matrix(3, 2) * 0.5);
    if (full) {
        P.input_set = Zonotope(rnd.point(1) * 0.1, rnd.matrix(1, 1) * 0.2);
        P.disturbance_set = Zonotope(rnd.point(1) * 0.1, rnd.matrix(1, 1) * 0.2);
        P.noise_set = Zonotope(rnd.point(1) * 0.1, rnd.matrix(1, 1) * 0.2);
    }
    return P;
}

/// M test cases of S realizations over K time points: the outputs of the runs with some inputs,
/// moved by up to `off`, so that some leave the sets; the last entry is not measured.
Trajectory aux_suite(oracle::Random &rnd, const LinearSysDT &sys, int64_t S, double off) {
    const int64_t M = 2, K = 3, m = sys.input_dim(), p = sys.output_dim();
    const Tensor x0 = rnd.matrix(M, 2);
    std::optional<Tensor> u;
    if (m > 0) {
        u = rnd.matrix(M * K, m).reshape({M, K, m});
    }
    const Trajectory T = sys.simulate(x0, double(K - 1) * kStep, u);
    const Tensor noise = rnd.matrix(M * S * K, p).reshape({M, S, K, p}) * off;
    std::vector<double> y =
        (T.y()->reshape({M, 1, K, p}).broadcast_to({M, S, K, p}) + noise).data();
    y.back() = std::numeric_limits<double>::quiet_NaN();
    return Trajectory(u, x0.reshape({M, 1, 1, 2}), Tensor::from_data(y, {M, S, K, p}), {}, kStep);
}

void aux_finite(oracle::Random &rnd) {
    for (const bool full : {false, true}) {
        const LinearSysDT sys = aux_system(rnd, full);
        const ReachProblem<> P = aux_sets(rnd, full);
        const Trajectory suite = aux_suite(rnd, sys, 3, 0.4);
        for (const double tol : {0.0, 1e-9}) {
            const ConformCheck c = sys.isconform(suite, P, tol);
            test::check(c.inside.data() == aux_flags(sys, suite, P, tol), "the flags");
            // away from the boundary the flags are those without a proof
            const LinProgCheckScope off("off");
            test::check(tol == 0.0 || sys.isconform(suite, P, tol).inside.data() == c.inside.data(),
                        "the flags without the proofs");
            test::check(c.conform == (c.inside.min().item() > 0), "conform");
        }
    }
}

/// The states and outputs of two time points of a disturbed run, one test case per realization.
void aux_infinite(oracle::Random &rnd) {
    const LinearSysDT sys = aux_system(rnd, true);
    ReachProblem<> P = aux_sets(rnd, true);
    P.t_final = std::numeric_limits<double>::infinity();
    const int64_t N = 4;
    const Tensor x0 = rnd.matrix(N, 2), u = rnd.matrix(N * 2, 1).reshape({N, 2, 1});
    const Trajectory T = sys.simulate(
        x0, kStep, u, (rnd.matrix(N, 1) * 0.3).reshape({N, 1, 1}) + P.disturbance_set->center(),
        (rnd.matrix(N * 2, 1) * 0.3).reshape({N, 2, 1}) + P.noise_set->center());
    const ConformCheck c = sys.isconform(T, P, 1e-9);
    // Corollary 1: the states as outputs with W alone, the first outputs with V alone
    const std::optional<Tensor> none;
    const LinearSysDT states(sys.A(), sys.B(), sys.c(), none, none, none, sys.E(), none, kStep);
    ReachProblem<> of_states, of_outputs;
    of_states.initial_set = Zonotope(Tensor::zeros({2}), Tensor::zeros({1, 2}));
    of_outputs.initial_set = of_states.initial_set;
    of_states.disturbance_set = P.disturbance_set;
    of_outputs.noise_set = P.noise_set;
    const Tensor start = x0.reshape({N, 1, 1, 2}), first = u.slice(1, 0, 1);
    const std::vector<double> w = aux_flags(
        states, Trajectory(first, start, T.x()->reshape({N, 1, 2, 2}), {}, kStep), of_states, 1e-9);
    const std::vector<double> v = aux_flags(
        sys, Trajectory(first, start, T.y()->slice(2, 0, 1).reshape({N, 1, 1, 2}), {}, kStep),
        of_outputs, 1e-9);
    const std::vector<double> flags = c.inside.data();
    for (std::size_t i = 0; i < flags.size(); ++i) {
        test::check(flags[i] == w[2 * i + 1] * v[i], "infinite horizon " + std::to_string(i));
    }
}

/// The synthesized sets hold every measurement of the suite, and sets a tenth smaller do not.
void aux_hold(const std::string &what, const LinearSysDT &sys, const Trajectory &suite,
              const ReachProblem<> &sets) {
    double size = 1.0;
    for (const double y : suite.y()->data()) {
        size = std::isnan(y) ? size : std::max(size, std::abs(y));
    }
    const std::vector<double> in = aux_flags(sys, suite, sets, 1e-7 * size);
    test::check(std::count(in.begin(), in.end(), 1.0) == std::ptrdiff_t(in.size()),
                what + ": every measurement");
    ReachProblem<> less = sets;
    for (std::optional<Zonotope> *Z :
         {&less.initial_set, &less.input_set, &less.disturbance_set, &less.noise_set}) {
        *Z = Zonotope((*Z)->center(), (*Z)->generators() * 0.9);
    }
    const std::vector<double> out = aux_flags(sys, suite, less, 1e-9);
    test::check(std::count(out.begin(), out.end(), 0.0) > 0, what + ": smaller sets");
}

/// The sets of a system, and those of a family of systems with the parameter of least cost.
void aux_synthesis(oracle::Random &rnd) {
    const LinearSysDT sys = aux_system(rnd, true);
    const ReachProblem<> P = aux_sets(rnd, true);
    const Trajectory suite = aux_suite(rnd, sys, 3, 0.4);
    const alg::ConformWhite alg{.constraints = "half"};
    const ConformResult r = sys.conform(suite, P, alg);
    test::check(r.feasible, "conform: a solution");
    aux_hold("conform", sys, suite, r.sets);
    const auto of = [&](const std::vector<double> &p) {
        return LinearSysDT(sys.A() * p[0], sys.B(), sys.c(), sys.C(), sys.D(), sys.k(), sys.E(),
                           sys.F(), kStep);
    };
    const ConfSynthGray g = conf_synth_gray(of, suite, P, {{0.75}, {0}, {0.5}, {1.5}, 20}, alg);
    aux_hold("conf_synth_gray", g.sys, suite, g.result.sets);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (!oracle::available() || !oracle::serves("linearSysDT.conformExact")) {
        return test::finish("lean linear_sys_dt isconform");
    }
    // the proofs on the backend pass too, where they are off by default
    const LinProgCheckScope checked("on");
    oracle::run("linearSysDT.conformExact", aux_finite);
    oracle::run("linearSysDT.conformExact", aux_infinite);
    oracle::run("linearSysDT.conformExact", aux_synthesis);
    test::check(count_in > 10 && count_out > 10,
                "both flags occur: " + std::to_string(count_in) + ", " + std::to_string(count_out));
    return test::finish("lean linear_sys_dt isconform");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
