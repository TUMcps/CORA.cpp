// test_linear_sys_verify_zonotope - linear_sys verify with the zonotope algorithm against MATLAB
//
// CORA
//
// Reference: MATLAB R2025b, CORA (feature/coracpp-python),
// models/Cora/ARCH/AFF/rand0{1,2}_test.json loaded by json2cora_linearSys, options.verifyAlg =
// 'reachavoid:zonotope'. The verdicts are MATLAB's; the refinements are not compared, as the steps
// and error bounds are those of the sound adaptive reach.

// Authors:       Claude Opus 5.5
// Written:       02-November-2026
// Last update:   22-December-2026
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contDynamics/@linearSys/verify.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/algorithms.h"
#include "cora/dynamics/dynamics/cont_dynamics.h"
#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "spec_testing.h"
#include "testing.h"

#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

Tensor mat(int rows, int cols, const std::vector<double> &row_major) {
    return Tensor::from_data(row_major, {rows, cols});
}

Zonotope zono(const std::vector<double> &c, const std::vector<double> &G, int m) {
    const int n = static_cast<int>(c.size());
    return {Tensor::from_data(c, {n}),
            Tensor::from_data(G, {n, m}).matrix_transpose()}; // G: CORA's columns
}

struct Rand {
    LinearSys sys;
    ReachProblem<> params;
};

/// RAND01 (the two-dimensional system of models/Cora/ARCH/AFF/rand01_test.json).
Rand rand01() {
    return {
        LinearSys(
            mat(2, 2,
                {-4.762817785940338, 0.0548736150189329, -1.245752339867371, -3.8473970014254495}),
            mat(2, 1, {-0.3506721283791961, -0.4375638799088004}),
            mat(2, 2,
                {0.4224086254951373, 0.5545747548982426, -0.4016921186719066, 0.8764091437460997})),
        {zono({5.0, 5.0}, {0.1419799422010266, 0.0, 0.0, 0.043810202342537075}, 2),
         zono({-0.010285680851837772}, {2.212097470876556e-06}, 1), 1.7579573043734289}};
}

/// RAND02 (rand02_test.json).
Rand rand02() {
    return {LinearSys(mat(2, 2,
                          {-3.23572482820897, 0.16706659053778172, -0.31559399997253723,
                           -3.316537344319652}),
                      mat(2, 1, {0.4124488705282599, 0.5332712124992052}),
                      mat(2, 2,
                          {0.9886808902887005, 0.040840377520821224, -0.37781870322037275,
                           -0.4387508200979919})),
            {zono({5.0, 5.0}, {0.06616211418891371, 0.0, 0.0, 0.001398185674650776}, 2),
             zono({0.016688895501438653}, {6.865518650766428e-06}, 1), 2.1085100373254217}};
}

/// The four halfspaces of a box as RAND's JSON gives them: rows (1,0), (0,1), (-1,-0),
/// (-0,-1) with the bounds b of the file.
std::vector<Specification> rand_specs(const std::vector<double> &b1,
                                      const std::vector<double> &b2) {
    auto box = [](const std::vector<double> &b) {
        return Specification::unsafe_set(test::polytope({{test::column({1, 0}), b[0]},
                                                         {test::column({0, 1}), b[1]},
                                                         {test::column({-1, 0}), b[2]},
                                                         {test::column({0, -1}), b[3]}}));
    };
    return {box(b1), box(b2)};
}

/// A safe set: one halfspace, or the unsafe box [lo1, hi1] x [lo2, hi2].
Specification safe_halfspace(double a1, double a2, double b) {
    return Specification::safe_set(test::halfspace(test::column({a1, a2}), b));
}

Specification unsafe_box(double lo1, double hi1, double lo2, double hi2) {
    return Specification::unsafe_set(test::polytope({{test::column({1, 0}), hi1},
                                                     {test::column({0, 1}), hi2},
                                                     {test::column({-1, 0}), -lo1},
                                                     {test::column({0, -1}), -lo2}}));
}

/// Cases of the RAND01 system with MATLAB's verdict. Specifications apply at all times
/// (the unsafe ones with time interval(0, t_final); the safe ones are halfspaces).
void refinement_cases_match_matlab() {
    struct Case {
        const char *name;
        std::vector<Specification> specs;
        bool verified;
    };
    const Rand r = rand01();
    const std::vector<Case> cases = {
        {"safe y1 <= 4.98", {safe_halfspace(1, 0, 4.98)}, true},
        {"safe y1 <= 4.96", {safe_halfspace(1, 0, 4.96)}, false},
        {"unsafe box far away", {unsafe_box(10, 11, 0, 1)}, true},
        {"unsafe box close", {unsafe_box(4.6, 5.5, 2.4695, 3)}, true},
        {"unsafe box hit", {unsafe_box(4.6, 5.5, 2.40, 3)}, false},
        {"safe y2 <= 2.475", {safe_halfspace(0, 1, 2.475)}, true},
        {"unsafe box late", {unsafe_box(-0.05, 0.0005, -0.05, 0.0005)}, true},
        {"unsafe box late, far", {unsafe_box(0.002, 0.05, 0.05, 0.1)}, true},
    };
    for (const Case &c : cases) {
        const VerifyResult res = r.sys.verify(r.params, c.specs, alg::ReachAvoidZonotope{});
        check(res.verified == c.verified, std::string(c.name) + ": verdict");
    }

    // Without an input set, and with a larger uncertain input.
    const LinearSys no_input(r.sys.A(), mat(2, 1, {0, 0}), r.sys.C());
    const ReachProblem<> p0{r.params.initial_set, zono({0}, {}, 0), r.params.t_final};
    VerifyResult n1 = no_input.verify(p0, {safe_halfspace(1, 0, 4.98)}, alg::ReachAvoidZonotope{});
    check(n1.verified, "no input, safe y1 <= 4.98");
    n1 = no_input.verify(p0, {unsafe_box(4.6, 5.5, 2.4695, 3)}, alg::ReachAvoidZonotope{});
    check(n1.verified, "no input, unsafe box close");
    const ReachProblem<> p2{r.params.initial_set, zono({0}, {0.3}, 1), r.params.t_final};
    n1 = r.sys.verify(p2, {safe_halfspace(1, 0, 5.3)}, alg::ReachAvoidZonotope{});
    check(n1.verified, "large input set, safe y1 <= 5.3");
    n1 = r.sys.verify(p2, {unsafe_box(4.6, 5.6, 2.6, 3)}, alg::ReachAvoidZonotope{});
    check(n1.verified, "large input set, unsafe box");
}

/// A three-dimensional system with three uncertain inputs and two outputs (the reduction of the
/// particular solution of U takes place), with a reference from MATLAB.
void reduction_case_matches_matlab() {
    const LinearSys sys(mat(3, 3, {-1, -4, 0, 4, -1, 0, 0, 0, -3}),
                        mat(3, 3, {1, 0, 0, 0, 1, 0, 0, 0, 1}), mat(2, 3, {1, 1, 0, 0, 0, 1}));
    const ReachProblem<> params{
        zono({1, 1, 1}, {0.1, 0, 0, 0, 0.1, 0, 0, 0, 0.1}, 3),
        zono({0.1, 0, 0.2}, {0.05, 0.02, 0, 0, 0.05, 0.01, 0.01, 0, 0.05}, 3), 2.0};

    // Verdicts: a far box, a close one (y1 >= 2.35), two that need refinements, a hit.
    VerifyResult r = sys.verify(params, {unsafe_box(5, 6, 5, 6)}, alg::ReachAvoidZonotope{});
    check(r.verified, "3-dim: far box");
    r = sys.verify(params, {unsafe_box(2.35, 4, -1, 3)}, alg::ReachAvoidZonotope{});
    check(r.verified, "3-dim: close box");
    r = sys.verify(params, {unsafe_box(2.25, 4, -1, 3)}, alg::ReachAvoidZonotope{});
    check(r.verified, "3-dim: box at y1 >= 2.25");
    r = sys.verify(params, {unsafe_box(2.21, 4, -1, 3)}, alg::ReachAvoidZonotope{});
    check(r.verified, "3-dim: box at y1 >= 2.21");
    r = sys.verify(params, {unsafe_box(2.01, 4, -1, 3)}, alg::ReachAvoidZonotope{});
    check(!r.verified, "3-dim: box that is hit");
}

/// The verdicts on the two benchmark instances.
void rand_instances() {
    // RAND01 is verified, RAND02 is falsified (specifications of the JSON files).
    const Rand a = rand01();
    const std::vector<Specification> sa = rand_specs(
        {-0.13277811847534904, 1.1563179372961301, 1.291179775894248, 0.081110909094638917},
        {-0.13364078500531718, -0.10831831265012903, 3.4980176475574227, 2.9104983884835862});
    const VerifyResult ra = a.sys.verify(a.params, sa, alg::ReachAvoidZonotope{});
    check(ra.verified, "RAND01 is verified");
    check(ra.iterations == 1 && ra.num_steps > 0, "RAND01: one run");

    const Rand b = rand02();
    const std::vector<Specification> sb = rand_specs(
        {0.9169328405934547, 1.2718590603285376, 3.4231642934567788, 0.93525050715654323},
        {1.3912151812820812, 1.1973152756325354, 0.67874974623608941, 1.0925786681947902});
    const VerifyResult rb = b.sys.verify(b.params, sb, alg::ReachAvoidZonotope{});
    check(!rb.verified, "RAND02 is falsified");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    rand_instances();
    refinement_cases_match_matlab();
    reduction_case_matches_matlab();
    return test::finish("linear_sys verify (zonotope)");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
