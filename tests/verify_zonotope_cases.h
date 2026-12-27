// verify_zonotope_cases - runs of verify's zonotope algorithm for its tests
//
// A damped rotation of two states against halfspaces, boxes and corners that it passes by a little:
// verified and falsified, in one to many passes.
//
// Syntax:
//           for (const Case &k : aux_cases()) { aux_run(k, trace); }
//
// See also: testing.h, test_linear_sys_verify_record, test_lean_linear_sys_verify_zonotope_search

// Authors:       Claude Sonnet 5.6, Claude Opus 5.6
// Written:       25-December-2026
// Last update:   27-December-2026
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "dynamics/linear_sys/private/priv_verify.h"
#include "dynamics/linear_sys/private/priv_verify_zonotope_pass.h"

#include <cstdint>
#include <string>
#include <vector>

namespace test::zonotope_cases {

using Vec = std::vector<double>;

/// The halfspaces a y <= b of a safe or unsafe set.
struct Part {
    bool safe;
    std::vector<Vec> a;
    Vec b;
};

struct Case {
    std::string name;
    std::vector<Part> sets;
    Vec c, G;      ///< the initial set of two states, its generators one per row
    double uc, gu; ///< the input's center and generator
    double t_final;
};

/// verify by the zonotope algorithm of a damped rotation with one input on both states.
inline cora::dynamics::VerifyResult aux_run(const Case &k,
                                            cora::dynamics::VerifyZonotopeTrace &trace) {
    using cora::Tensor;
    const cora::dynamics::LinearSys sys(Tensor({{-0.3, 2.0}, {-2.0, -0.3}}), Tensor({{0.5}, {1.0}}),
                                        Tensor({{1.0, 0.0}, {0.5, 1.0}}));
    const cora::sets::Zonotope R0(Tensor::from_data(k.c, {2}),
                                  Tensor::from_data(k.G, {int64_t(k.G.size()) / 2, 2}));
    const cora::sets::Zonotope U(Tensor::from_data({k.uc}, {1}), Tensor::from_data({k.gu}, {1, 1}));
    std::vector<cora::specification::Specification> specs;
    for (const Part &s : k.sets) {
        Vec flat;
        for (const Vec &row : s.a) {
            flat.insert(flat.end(), row.begin(), row.end());
        }
        const auto rows = int64_t(s.a.size());
        const cora::sets::Polytope P(Tensor::from_data(flat, {rows, 2}),
                                     Tensor::from_data(s.b, {rows}));
        specs.push_back(s.safe ? cora::specification::Specification::safe_set(P)
                               : cora::specification::Specification::unsafe_set(P));
    }
    return cora::dynamics::priv_verify_ra_zonotope(sys, R0, U, k.t_final, specs, &trace);
}

// clang-format off
/// Runs of one to many passes, verified, falsified and with unsafe boxes.
inline std::vector<Case> aux_chosen_cases() {
    const Vec c{1.0, 0.0}, box{0.1, 0.0, 0.0, 0.1}, skew{0.2, 0.05, -0.05, 0.1}, zero{0.0, 0.0},
        none{0.0, 0.0};
    const auto safe = [](double a1, double a2, double b) {
        return Part{true, {{a1, a2}}, {b}};
    };
    const auto unsafe = [](double x0, double x1, double y0, double y1) {
        return Part{false, {{-1, 0}, {1, 0}, {0, -1}, {0, 1}}, {-x0, x1, -y0, y1}};
    };
    return {
        {"input, four passes", {safe(1.0, 0.0, 0.9)}, zero, none, 0.5, 0.5, 2.0},
        {"input, violated after two", {safe(1.0, 0.0, 0.7)}, zero, none, 0.5, 0.5, 2.0},
        {"input, above", {safe(1.0, 0.0, 0.8)}, zero, none, 0.5, 0.5, 2.0},
        {"both, two passes", {safe(1.0, 0.0, 1.2)}, c, box, 0.5, 0.5, 2.0},
        {"safe, violated", {safe(-1.0, 0.0, 0.55)}, c, box, 0.2, 0.1, 2.0},
        {"box grazed", {unsafe(0.0, 0.5, -1.05, -0.9)}, c, skew, 0.0, 0.05, 2.0},
        {"corner", {Part{false, {{-1, -1}, {-1, 1}}, {-1.25, -0.2}}}, c, box, 0.2, 0.1, 2.0},
        {"two safe and a box",
         {safe(1.0, 0.0, 1.2), safe(0.0, -1.0, 2.0), unsafe(-0.7, -0.62, 0.0, 0.3)},
         c, box, 0.2, 0.1, 2.0},
        {"no input", {safe(0.0, 1.0, 0.80)}, c, skew, 0.0, 1e-9, 3.0},
    };
}
// clang-format on

// clang-format off
/// Cases drawn at random and kept for their several passes.
inline std::vector<Case> aux_swept_cases() {
    return {
        // cases 1 and on
        {"swept 270",
         {Part{true, {{-0.78973843182334935, -0.61344372953123982}}, {0.55260914975213749}}},
         {0.0, 0.0}, {0.2, 0.05, -0.05, 0.1}, 0.2, 0.5, 2.0},
        {"swept 166",
         {Part{true, {{0.99990711138732458, 0.013629695413193373}}, {0.51717939529404955}}},
         {0.0, 0.0}, {0.2, 0.05, -0.05, 0.1}, 0.5, 0.1, 2.0},
        {"swept 176",
         {Part{true, {{0.99886013353461778, -0.047732940776843348}}, {0.37467778860066525}}},
         {0.0, 0.0}, {0.1, 0.0, 0.0, 0.1}, 0.5, 0.1, 2.0},
        {"swept 564",
         {Part{true, {{0.99999373785204837, -0.0035389626571700372}}, {0.59796599093538827}}},
         {0.0, 0.0}, {0.2, 0.05, -0.05, 0.1}, 0.5, 0.1, 2.0},
        // cases 5 and on
        {"swept 430",
         {Part{true, {{0.97729648129735325, 0.21187634989260121}}, {0.62120954733294986}}},
         {1.0, 0.0}, {0.0, 0.0}, 0.2, 0.5, 2.0},
        {"swept 354",
         {Part{true, {{0.81675844305917933, 0.57697976194277845}}, {0.29113113268349211}}},
         {0.0, 0.0}, {0.0, 0.0}, 0.5, 0.1, 2.0},
        {"swept 24",
         {Part{true, {{0.9875834561856176, 0.15709524839558395}}, {0.94680416633759501}}},
         {1.0, 0.0}, {0.0, 0.0}, 0.5, 0.1, 2.0},
        {"swept 50",
         {Part{true, {{-0.30049664794931585, -0.95378287076840762}}, {0.92813469546159122}}},
         {0.0, 0.0}, {0.2, 0.05, -0.05, 0.1}, 0.2, 0.5, 2.0},
        // cases 9 and on
        {"swept 240",
         {Part{true, {{0.72771726602579345, 0.68587723444355875}}, {0.86337446819953545}}},
         {0.0, 0.0}, {0.1, 0.0, 0.0, 0.1}, 0.5, 0.1, 2.0},
        {"swept 36",
         {Part{true, {{-0.21604654060105224, -0.97638306637011985}}, {1.1901048428832912}}},
         {1.0, 0.0}, {0.0, 0.0}, 0.2, 0.5, 2.0},
        {"swept 16",
         {Part{true, {{0.034121656281884301, 0.99941768674192522}}, {0.8677520629526303}}},
         {1.0, 0.0}, {0.0, 0.0}, 0.2, 0.5, 2.0},
        {"swept 17",
         {Part{false, {{-1, 0}, {1, 0}, {0, -1}, {0.0, 1}}, {0.58652187711813142,
          -0.13015644577597485, -0.5533249771046258, 1.0096904084467824}}},
         {1.0, 0.0}, {0.0, 0.0}, 0.2, 0.5, 2.0},
        // cases 13 and on
        {"swept 223",
         {Part{false, {{-1, 0}, {1, 0}, {0, -1}, {0.5, 1}}, {0.13658384166184145,
          0.17521705158154982, -0.6109175649180234, 0.92271845816141473}}},
         {1.0, 0.0}, {0.1, 0.0, 0.0, 0.1}, 0.2, 0.5, 2.0},
        {"swept 555",
         {Part{false, {{-1, 0}, {1, 0}, {0, -1}, {0.5, 1}}, {-0.13156352530543836,
          0.65694944340028227, -0.41252594839684731, 0.93791186649169123}}},
         {0.0, 0.0}, {0.3, 0.0, 0.0, 0.02}, 0.5, 0.1, 2.0},
        {"swept 557",
         {Part{false, {{-1, 0}, {1, 0}, {0, -1}, {0.5, 1}}, {-0.19487110539468122,
          0.48106721844964268, 0.99598302750206735, -0.70978691444710584}}},
         {1.0, 0.0}, {0.3, 0.0, 0.0, 0.02}, 0.5, 0.1, 2.0},
        {"swept 277",
         {Part{false, {{-1, 0}, {1, 0}, {0, -1}, {0.0, 1}}, {-0.12618502789233155,
          0.60040254153372186, 0.51410320558859857, -0.039885691947208257}}},
         {0.0, 0.0}, {0.0, 0.0}, 0.5, 0.1, 2.0},
        // cases 17 and on
        {"swept 411",
         {Part{false, {{-1, 0}, {1, 0}, {0, -1}, {0.0, 1}}, {-0.26889347702938959,
          0.76871287418881173, 0.18073751612055133, 0.31908188103887081}}},
         {0.0, 0.0}, {0.0, 0.0}, 0.5, 0.1, 2.0},
        {"swept 171",
         {Part{false, {{-1, 0}, {1, 0}, {0, -1}, {0.0, 1}}, {-0.21533672836858497,
          0.27171651015867115, -0.24886423490283982, 0.305244016692926}}},
         {1.0, 0.0}, {0.2, 0.05, -0.05, 0.1}, 0.5, 0.1, 2.0},
        {"swept 401",
         {Part{false, {{-1, 0}, {1, 0}, {0, -1}, {0.0, 1}}, {-0.47677290828319752,
          0.70843547029494092, -0.93180940399309953, 1.1634719660048429}}},
         {0.0, 0.0}, {0.1, 0.0, 0.0, 0.1}, 0.2, 0.5, 2.0},
        {"swept 231",
         {Part{false, {{-1, 0}, {1, 0}, {0, -1}, {0.0, 1}}, {-1.0234557432342137,
          1.2007344190107823, -0.74933794949745591, 0.92661662527402455}}},
         {0.0, 0.0}, {0.3, 0.0, 0.0, 0.02}, 0.5, 0.5, 2.0},
        // cases 21 and on
        {"swept 35",
         {Part{false, {{-1, 0}, {1, 0}, {0, -1}, {0.0, 1}}, {0.43244292696653397,
          0.086598702202775879, -0.97884217875727164, 1.4978838079265815}}},
         {1.0, 0.0}, {0.2, 0.05, -0.05, 0.1}, 0.2, 0.5, 2.0},
        {"swept 265",
         {Part{false, {{-1, 0}, {1, 0}, {0, -1}, {0.0, 1}}, {-0.058241958092961399,
          0.57013241137795589, -0.39431592258453207, 0.90620637586952657}}},
         {1.0, 0.0}, {0.2, 0.05, -0.05, 0.1}, 0.5, 0.1, 2.0},
        {"swept 53",
         {Part{false, {{-1, 0}, {1, 0}, {0, -1}, {0.0, 1}}, {0.16309231336095897,
          0.25657317094986609, 0.70098213271539467, -0.2813166484045696}}},
         {0.0, 0.0}, {0.1, 0.0, 0.0, 0.1}, 0.5, 0.1, 2.0},
    };
}
// clang-format on

/// Every case.
inline std::vector<Case> aux_cases() {
    std::vector<Case> cases = aux_chosen_cases();
    const std::vector<Case> swept = aux_swept_cases();
    cases.insert(cases.end(), swept.begin(), swept.end());
    return cases;
}

} // namespace test::zonotope_cases

// ---------------------------------------  END OF CODE  ---------------------------------------- //
