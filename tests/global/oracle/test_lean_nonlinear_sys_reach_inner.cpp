// test_lean_nonlinear_sys_reach_inner - the inner approximation of a nonlinear system is proven
//
// Every step of alg::InnerMinkdiff at tensor order 2 against the formalization: the error of the
// step (nonlinearSys.innerError, bit for bit at nearest) and the polytope at its end
// (nonlinearSys.innerCut, bit for bit with directed rounding), over boxes that
// nonlinearSys.innerBoxHeld proves. By NonlinearSys.innerReachFloat_subset_reachSetExact every
// state of the polytopes is reached at the step times under the center of the input set.
//
// See also: alg::InnerMinkdiff, test_nonlinear_sys_reach_inner_minkdiff.cpp

// Authors:       Claude Opus 5.6
// Written:       29-December-2026
// Last update:   ---
// Reviewed:      ---

// ORACLE: contDynamics/@contDynamics/linReachInner.m
// ORACLE: contDynamics/@nonlinearSys/reachInner.m
// CORALean: ContDynamics/NonlinearSys/Operations/InnerErrorFloat.lean
// CORALean: ContDynamics/NonlinearSys/Operations/InnerCutFloat.lean

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/nonlinear_sys/nonlinear_sys.h"
#include "cora/global/expr.h"
#include "cora/global/json.h"
#include "cora/global/linprog.h"
#include "cora/global/oracle/interval.h"
#include "cora/global/oracle/nonlinear_sys.h"
#include "cora/global/oracle/oracle.h"
#include "cora/global/oracle/request.h"
#include "cora/global/oracle/tensor.h"
#include "cora/global/oracle/zonotope.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/set.h"
#include "cora/sets/zonotope/zonotope.h"
#include "dynamics/nonlinear_sys/private/priv_adaptive.h"
#include "dynamics/nonlinear_sys/private/priv_inner.h"
#include "oracle_testing.h"
#include "testing.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::tensor;
namespace oracle = test::oracle;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

using Vars = std::vector<Expr>;

/// A number of a request, exactly.
lean::Wire aux_number(double v) { return lean::Wire(Json(lean::Tensor::encode(v)), ""); }

/// Numbers row by row as a matrix of n columns.
lean::Tensor aux_matrix(const std::vector<double> &v, std::size_t n) {
    return lean::Tensor(Tensor::from_data(v, {int64_t(v.size() / n), int64_t(n)}));
}

/// Numbers as a column.
lean::Tensor aux_column(const std::vector<double> &v) { return aux_matrix(v, 1); }

/// A box of the host as an interval.
Interval aux_box(const Box &b) {
    const int64_t n = int64_t(b.lo.size());
    return {Tensor::from_data(b.lo, {n}), Tensor::from_data(b.hi, {n})};
}

/// The error of the step as the oracle computes it at nearest.
void aux_error(const std::string &name, const NonlinearSys &sys, const InnerParts &p,
               const Tensor &error, const std::vector<double> &u) {
    std::vector<lean::Operand> request = lean::NonlinearSys(sys).system();
    for (const lean::Operand &o :
         std::vector<lean::Operand>{{"u", aux_column(u)},
                                    {"X", lean::Interval(aux_box(p.data.X))},
                                    {"abstrerr", lean::Tensor(error)},
                                    {"timeStep", aux_number(p.data.time_step)},
                                    {"taylorTerms", 10},
                                    {"zonotopeOrder", 50},
                                    {"enlarge", aux_number(1.1)},
                                    {"fuel", 10000}}) {
        request.push_back(o);
    }
    const lean::Reply r = lean::ask("nonlinearSys.innerError", request);
    oracle::check(name + ": A", p.data.A, r.get<lean::Tensor>("A"));
    oracle::check(name + ": x*", Tensor::from_data(p.data.xs, {int64_t(p.data.xs.size()), 1}),
                  r.get<lean::Tensor>("xs"));
    oracle::check(name + ": the error", p.data.error, r.get<lean::Zonotope>("error"));
    oracle::check(name + ": its bound", p.bound, r.get<lean::Tensor>("abstrerr"));
}

/// Whether both hold the same numbers, 0 and -0 alike.
bool aux_same(const std::vector<double> &a, const lean::Reply &r, const char *key) {
    const std::vector<double> b = oracle::detail::values(r.get<lean::Tensor>(key));
    return a == b;
}

/// The polytope as the oracle computes it with directed rounding.
void aux_cut(const std::string &name, const InnerParts &p) {
    const lean::DTypeScope directed("binary64");
    const InnerCutData &d = p.data;
    const std::size_t n = d.xs.size();
    const lean::Reply r = lean::ask("nonlinearSys.innerCut", {{"A", lean::Tensor(d.A)},
                                                              {"M", lean::Tensor(d.M)},
                                                              {"K", lean::Tensor(d.K)},
                                                              {"timeStep", aux_number(d.time_step)},
                                                              {"C", aux_matrix(d.C, n)},
                                                              {"d", aux_column(d.d)},
                                                              {"X", lean::Interval(aux_box(d.X))},
                                                              {"xs", aux_column(d.xs)},
                                                              {"error", lean::Zonotope(d.error)},
                                                              {"Y", lean::Interval(p.Y)}});
    test::check(aux_same(p.cut.normal, r, "normal"), name + ": the normals");
    test::check(aux_same(p.cut.offset0, r, "offset0"), name + ": the offsets less the error");
    test::check(aux_same(p.cut.offset, r, "offset"), name + ": the offsets");
}

/// Whether the box X is proved to hold the polytope C x <= d, an exact certificate.
bool aux_held(const Vec &C, const Vec &d, const Interval &X) {
    return lean::ask("nonlinearSys.innerBoxHeld", {{"C", aux_matrix(C, std::size_t(X.dim()))},
                                                   {"d", aux_column(d)},
                                                   {"X", lean::Interval(X)}})
        .get<bool>("held");
}

/// Four steps from R0, each compared, and the run of reach, whose sets they are.
void aux_run(const std::string &name, const NonlinearSys &sys, const Polytope &R0,
             const std::optional<Zonotope> &U, double dt) {
    // the boxes of the polytopes proven, as on lean by default
    const LinProgCheckScope checked("on");
    const std::vector<double> u = U ? U->center().data() : std::vector<double>(sys.input_dim());
    const ReachSet<Set> R = sys.reach({.initial_set = R0, .input_set = U, .t_final = 4 * dt},
                                      alg::InnerMinkdiff{.time_step = dt});
    test::check(R.completed && R.time_point.size() == 5, name + ": four steps");
    Polytope X = R0;
    Tensor error = Tensor::zeros({sys.dim(), 1});
    for (std::size_t k = 1; k < R.time_point.size(); ++k) {
        const std::string at = name + ", step " + std::to_string(k);
        const InnerParts p = priv_inner_parts(sys, X, X.interval(), error, U, dt);
        aux_error(at, sys, p, error, u);
        // the directed rounding is the host's: once is enough
        if (oracle::pass() == "lean") {
            aux_cut(at, p);
            // the hypotheses of the theorem on the boxes
            test::check(aux_held(p.data.C, p.data.d, aux_box(p.data.X)), at + ": the start box");
            test::check(aux_held(p.cut.normal, p.cut.offset0, p.Y), at + ": the end box");
        }
        // the set of the run is that polytope
        X = R.time_point[k].as<Polytope>();
        const Polytope::Constraints H = X.constraints();
        test::check(H.A.data() == p.cut.normal && H.b.data() == p.cut.offset,
                    at + ": the set of reach");
        error = p.bound;
    }
}

/// The jet engine, van der Pol with an input set, a start set that is no box, and three states with
/// a root, sin, cos and a quotient.
void aux_systems(oracle::Random &rnd) {
    const NonlinearSys jet(
        [](const Vars &x) {
            return Vars{-x[1] - 1.5 * x[0] * x[0] - 0.5 * x[0] * x[0] * x[0] - 0.5,
                        3 * x[0] - x[1]};
        },
        2);
    aux_run("jet engine", jet, Polytope(Interval(test::vec({0.9, 0.9}), test::vec({1.1, 1.1}))),
            std::nullopt, 0.01);
    const NonlinearSys vdp(
        [](const Vars &x, const Vars &u) {
            return Vars{x[1], (1 - x[0] * x[0]) * x[1] - x[0] + u[0]};
        },
        2, 1);
    // a start set that is no box, and an input set
    const Zonotope R = rnd.zonotope(2, 3) * 0.05 + test::vec({1.4, 2.3});
    aux_run("van der pol", vdp, Polytope(R), Zonotope(test::vec({0.1}), Tensor::eye(1) * 0.02),
            0.01);
    // three states with a root, sin, cos and a quotient
    const NonlinearSys other(
        [](const Vars &x, const Vars &u) {
            return Vars{sin(x[1]) * x[2] + u[0], sqrt(x[0] * x[0] + 2.0) - x[1],
                        cos(x[0]) / (x[1] * x[1] + 1.0) - x[2]};
        },
        3, 1);
    aux_run("three states", other,
            Polytope(Interval(test::vec({0.1, 0.2, 0.3}), test::vec({0.3, 0.4, 0.5}))),
            std::nullopt, 0.02);
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    if (oracle::available()) {
        oracle::run("nonlinearSys.innerCut", [](oracle::Random &rnd) { aux_systems(rnd); });
    }
    return test::finish("test_lean_nonlinear_sys_reach_inner");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
