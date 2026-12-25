// test_linear_sys_verify_record - the whole record of reachavoid:zonotope, pinned
//
// CORALean replays the grids and witnesses of a run, so what chooses them (the first error bound,
// the distances of the inner and outer sets to the specification and the refinement by them) shows
// in the verdict alone, and an error there costs steps or a verdict. Here the record of runs that
// take several passes is held: the steps, budgets and witnesses of every pass, the statistics and
// the counterexample. These are REGRESSION VALUES, taken from the code itself on 25-December-2026;
// a change of the search changes them, and they are then to be taken anew. What has a meaning of
// its own is test_linear_sys_verify_margins.

// Authors:       Claude Sonnet 5.6
// Written:       25-December-2026
// Last update:   25-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA keeps no record of the passes

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/polytope/polytope.h"
#include "cora/sets/zonotope/zonotope.h"
#include "cora/specification/specification.h"
#include "dynamics/linear_sys/private/priv_verify.h"
#include "dynamics/linear_sys/private/priv_verify_zonotope_pass.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::sets;
using namespace cora::dynamics;
using namespace cora::specification;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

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

/// A damped rotation with one input on the second state.
VerifyResult aux_run(const Case &k, VerifyZonotopeTrace &trace) {
    const LinearSys sys(Tensor({{-0.3, 2.0}, {-2.0, -0.3}}), Tensor({{0.5}, {1.0}}),
                        Tensor({{1.0, 0.0}, {0.5, 1.0}}));
    const Zonotope R0(Tensor::from_data(k.c, {2}),
                      Tensor::from_data(k.G, {int64_t(k.G.size()) / 2, 2}));
    const Zonotope U(Tensor::from_data({k.uc}, {1}), Tensor::from_data({k.gu}, {1, 1}));
    std::vector<Specification> specs;
    for (const Part &s : k.sets) {
        Vec flat;
        for (const Vec &row : s.a) {
            flat.insert(flat.end(), row.begin(), row.end());
        }
        const auto rows = int64_t(s.a.size());
        const Polytope P(Tensor::from_data(flat, {rows, 2}), Tensor::from_data(s.b, {rows}));
        specs.push_back(s.safe ? Specification::safe_set(P) : Specification::unsafe_set(P));
    }
    return priv_verify_ra_zonotope(sys, R0, U, k.t_final, specs, &trace);
}

/// The record as numbers: the statistics, the counterexample, then of every pass its steps, the
/// full ones, the sums of the step sizes weighted by the place and of the budgets, and of every
/// witness its specification, time and coefficients.
Vec aux_record(const VerifyResult &r, const VerifyZonotopeTrace &trace) {
    Vec out{double(r.verified), double(r.iterations), double(r.num_steps), r.time_step};
    if (r.falsification) {
        out.push_back(r.falsification->time);
        const Vec x0 = r.falsification->x0.data();
        out.insert(out.end(), x0.begin(), x0.end());
    }
    // the passes, then the witnesses
    for (const std::vector<VerifyGridStep> &grid : trace.passes) {
        double full = 0, place = 0, budget = 0;
        for (std::size_t j = 0; j < grid.size(); ++j) {
            full += grid[j].full;
            place += double(j + 1) * grid[j].dt;
            budget += grid[j].budget;
        }
        out.insert(out.end(), {double(grid.size()), full, place, budget});
    }
    // every witness tried, in order
    for (const VerifyZonoWitness &w : trace.witnesses) {
        out.insert(out.end(), {double(w.spec), w.t});
        out.insert(out.end(), w.b.begin(), w.b.end());
        // the coefficients of the input
        out.insert(out.end(), w.beta.begin(), w.beta.end());
    }
    return out;
}

// clang-format off
/// Runs of one to many passes, verified, falsified and with unsafe boxes.
std::vector<Case> aux_cases() {
    const Vec c{1.0, 0.0}, box{0.1, 0.0, 0.0, 0.1}, skew{0.2, 0.05, -0.05, 0.1}, zero{0.0, 0.0},
        none{0.0, 0.0};
    const auto safe = [](double a1, double a2, double b) { return Part{true, {{a1, a2}}, {b}}; };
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
         c,
         box,
         0.2,
         0.1,
         2.0},
        {"no input", {safe(0.0, 1.0, 0.80)}, c, skew, 0.0, 1e-9, 3.0},
    };
}
// clang-format on

// clang-format off
/// Cases drawn at random and kept for their several passes.
std::vector<Case> aux_swept_cases() {
    return {
        // cases 1 and on
        {"swept 270",
         {Part{true, {{-0.78973843182334935, -0.61344372953123982}}, {0.55260914975213749}}},
         {0.0, 0.0},
         {0.2, 0.05, -0.05, 0.1},
         0.2,
         0.5,
         2.0},
        {"swept 166",
         {Part{true, {{0.99990711138732458, 0.013629695413193373}}, {0.51717939529404955}}},
         {0.0, 0.0},
         {0.2, 0.05, -0.05, 0.1},
         0.5,
         0.1,
         2.0},
        {"swept 176",
         {Part{true, {{0.99886013353461778, -0.047732940776843348}}, {0.37467778860066525}}},
         {0.0, 0.0},
         {0.1, 0.0, 0.0, 0.1},
         0.5,
         0.1,
         2.0},
        {"swept 564",
         {Part{true, {{0.99999373785204837, -0.0035389626571700372}}, {0.59796599093538827}}},
         {0.0, 0.0},
         {0.2, 0.05, -0.05, 0.1},
         0.5,
         0.1,
         2.0},
        // cases 5 and on
        {"swept 430",
         {Part{true, {{0.97729648129735325, 0.21187634989260121}}, {0.62120954733294986}}},
         {1.0, 0.0},
         {0.0, 0.0},
         0.2,
         0.5,
         2.0},
        {"swept 354",
         {Part{true, {{0.81675844305917933, 0.57697976194277845}}, {0.29113113268349211}}},
         {0.0, 0.0},
         {0.0, 0.0},
         0.5,
         0.1,
         2.0},
        {"swept 24",
         {Part{true, {{0.9875834561856176, 0.15709524839558395}}, {0.94680416633759501}}},
         {1.0, 0.0},
         {0.0, 0.0},
         0.5,
         0.1,
         2.0},
        {"swept 50",
         {Part{true, {{-0.30049664794931585, -0.95378287076840762}}, {0.92813469546159122}}},
         {0.0, 0.0},
         {0.2, 0.05, -0.05, 0.1},
         0.2,
         0.5,
         2.0},
        // cases 9 and on
        {"swept 240",
         {Part{true, {{0.72771726602579345, 0.68587723444355875}}, {0.86337446819953545}}},
         {0.0, 0.0},
         {0.1, 0.0, 0.0, 0.1},
         0.5,
         0.1,
         2.0},
        {"swept 36",
         {Part{true, {{-0.21604654060105224, -0.97638306637011985}}, {1.1901048428832912}}},
         {1.0, 0.0},
         {0.0, 0.0},
         0.2,
         0.5,
         2.0},
        {"swept 16",
         {Part{true, {{0.034121656281884301, 0.99941768674192522}}, {0.8677520629526303}}},
         {1.0, 0.0},
         {0.0, 0.0},
         0.2,
         0.5,
         2.0},
        {"swept 17",
         {Part{
             false,
             {{-1, 0}, {1, 0}, {0, -1}, {0.0, 1}},
             {0.58652187711813142, -0.13015644577597485, -0.5533249771046258, 1.0096904084467824}}},
         {1.0, 0.0},
         {0.0, 0.0},
         0.2,
         0.5,
         2.0},
        // cases 13 and on
        {"swept 223",
         {Part{
             false,
             {{-1, 0}, {1, 0}, {0, -1}, {0.5, 1}},
             {0.13658384166184145, 0.17521705158154982, -0.6109175649180234, 0.92271845816141473}}},
         {1.0, 0.0},
         {0.1, 0.0, 0.0, 0.1},
         0.2,
         0.5,
         2.0},
        {"swept 555",
         {Part{false,
               {{-1, 0}, {1, 0}, {0, -1}, {0.5, 1}},
               {-0.13156352530543836, 0.65694944340028227, -0.41252594839684731,
                0.93791186649169123}}},
         {0.0, 0.0},
         {0.3, 0.0, 0.0, 0.02},
         0.5,
         0.1,
         2.0},
        {"swept 557",
         {Part{false,
               {{-1, 0}, {1, 0}, {0, -1}, {0.5, 1}},
               {-0.19487110539468122, 0.48106721844964268, 0.99598302750206735,
                -0.70978691444710584}}},
         {1.0, 0.0},
         {0.3, 0.0, 0.0, 0.02},
         0.5,
         0.1,
         2.0},
        {"swept 277",
         {Part{false,
               {{-1, 0}, {1, 0}, {0, -1}, {0.0, 1}},
               {-0.12618502789233155, 0.60040254153372186, 0.51410320558859857,
                -0.039885691947208257}}},
         {0.0, 0.0},
         {0.0, 0.0},
         0.5,
         0.1,
         2.0},
        // cases 17 and on
        {"swept 411",
         {Part{false,
               {{-1, 0}, {1, 0}, {0, -1}, {0.0, 1}},
               {-0.26889347702938959, 0.76871287418881173, 0.18073751612055133,
                0.31908188103887081}}},
         {0.0, 0.0},
         {0.0, 0.0},
         0.5,
         0.1,
         2.0},
        {"swept 171",
         {Part{
             false,
             {{-1, 0}, {1, 0}, {0, -1}, {0.0, 1}},
             {-0.21533672836858497, 0.27171651015867115, -0.24886423490283982, 0.305244016692926}}},
         {1.0, 0.0},
         {0.2, 0.05, -0.05, 0.1},
         0.5,
         0.1,
         2.0},
        {"swept 401",
         {Part{false,
               {{-1, 0}, {1, 0}, {0, -1}, {0.0, 1}},
               {-0.47677290828319752, 0.70843547029494092, -0.93180940399309953,
                1.1634719660048429}}},
         {0.0, 0.0},
         {0.1, 0.0, 0.0, 0.1},
         0.2,
         0.5,
         2.0},
        {"swept 231",
         {Part{
             false,
             {{-1, 0}, {1, 0}, {0, -1}, {0.0, 1}},
             {-1.0234557432342137, 1.2007344190107823, -0.74933794949745591, 0.92661662527402455}}},
         {0.0, 0.0},
         {0.3, 0.0, 0.0, 0.02},
         0.5,
         0.5,
         2.0},
        // cases 21 and on
        {"swept 35",
         {Part{false,
               {{-1, 0}, {1, 0}, {0, -1}, {0.0, 1}},
               {0.43244292696653397, 0.086598702202775879, -0.97884217875727164,
                1.4978838079265815}}},
         {1.0, 0.0},
         {0.2, 0.05, -0.05, 0.1},
         0.2,
         0.5,
         2.0},
        {"swept 265",
         {Part{false,
               {{-1, 0}, {1, 0}, {0, -1}, {0.0, 1}},
               {-0.058241958092961399, 0.57013241137795589, -0.39431592258453207,
                0.90620637586952657}}},
         {1.0, 0.0},
         {0.2, 0.05, -0.05, 0.1},
         0.5,
         0.1,
         2.0},
        {"swept 53",
         {Part{
             false,
             {{-1, 0}, {1, 0}, {0, -1}, {0.0, 1}},
             {0.16309231336095897, 0.25657317094986609, 0.70098213271539467, -0.2813166484045696}}},
         {0.0, 0.0},
         {0.1, 0.0, 0.0, 0.1},
         0.5,
         0.1,
         2.0},
    };
}
// clang-format on

// clang-format off
/// The pinned record of every case, in the order of the cases. A safe set without a witness in the
/// first violating step also has the witnesses of the step furthest outside (swept 270).
std::vector<std::vector<double>> aux_expected() {
    return {
        // records 1 and on
        {1,    4,   1947,          0.00048828125,    12,  12, 14,           0.15,
         41,   17,  46.65625,      0.0379206866027,  201, 69, 219.85546875, 0.00749645704749,
         1947, 214, 2122.68505859, 0.000749645704749},
        {0, 2, 52, 0.015625, 0.9375, 0, 0, 15, 15, 18.1875, 0.116666666667, 52, 29, 57.828125,
         0.0303303990915, 0, 0.9375, 1, 1},
        {0,
         4,
         373,
         0.00390625,
         1.015625,
         0,
         0,
         13,
         13,
         15.375,
         0.133333333333,
         21,
         10,
         24.4375,
         0.0784686692046,
         41,
         20,
         46.71875,
         0.037627214233,
         373,
         173,
         409.85546875,
         0.0040153248332,
         0,
         1.015625,
         1,
         1},
        {1, 2, 92, 0.015625, 11, 11, 13.375, 0.166666666667, 92, 7, 101.71875, 0.0166666666667},
        // records 5 and on
        {0, 1, 668, 0.001953125, 1.2421875, 1.1, -0.1, 668, 668, 645.91796875, 0.000515469551165, 0,
         1.2421875, 1, -1, -1},
        {0, 1, 72, 0.015625, 0.6875, 1.25, -0.05, 72, 72, 66, 0.00428002650308, 0, 0.6875, 1, -1,
         -1},
        {0, 1, 167, 0.0078125, 0.0078125, 1.1, -0.00937505907186, 167, 167, 162.0078125,
         0.00208843698259, 0, 0.0078125, 1, -0.0937505907186, 1},
        {1, 1, 43, 0.03125, 43, 43, 42.46875, 0.00858876182504},
        // records 9 and on
        {1, 1, 11, 0.1875, 11, 11, 20.4375, 0.0589428945103},
        {0,           2,           194,        0.0078125,
         22,          22,          25.25,      0.0752149000475,
         194,         97,          212.609375, 0.00775545327363,
         0,           1.546875,    1,          -1,
         -1,          0,           1.5390625,  1,
         -1,          -1,          0,          1.54296875,
         1,           -1,          -1,         0,
         1.541015625, 1,           -1,         -1,
         0,           1.544921875, 1,          -1,
         -1,          0,           2,          1,
         1,           -1,          0,          1.984375,
         1,           1,           -1,         0,
         1.9921875,   1,           1,          -1,
         0,           1.98828125,  1,          1,
         -1,          0,           1.99609375, 1,
         1,           -1},
        {0,  2,  31,      0.0625,          1.0625, -0.25,  0.05, 8, 8, 9, 0.0713849996509,
         31, 24, 31.4375, 0.0143580452545, 0,      1.0625, -1,   1, 1},
        {0,  2,  60,     0.03125,          0.65625, 0.1,     0.1, 9, 9, 10.875, 0.0559824193016,
         60, 52, 59.875, 0.00617681524667, 0,       0.65625, 1,   1, 1},
        // records 13 and on
        {0,
         3,
         38,
         0.03125,
         1.25,
         -0.25,
         0.05,
         8,
         8,
         9,
         0.0846793277666,
         12,
         9,
         12,
         0.0450498839884,
         38,
         29,
         35.75,
         0.0112952962106,
         0,
         1.25,
         -1,
         1,
         1},
        {0,
         3,
         109,
         0.0078125,
         0.328125,
         1,
         0,
         29,
         29,
         32.96875,
         0.0551281671501,
         53,
         20,
         59.421875,
         0.029141285921,
         109,
         38,
         119.9375,
         0.0138357972264,
         0,
         0.328125,
         1,
         1},
        {0,
         8,
         15,
         0.0625,
         1.125,
         0,
         0,
         9,
         9,
         10.875,
         0.0485218554472,
         9,
         7,
         10.875,
         0.0436696699025,
         10,
         8,
         12,
         0.0393027029123,
         10,
         8,
         12.5,
         0.035372432621,
         11,
         8,
         13.625,
         0.0318351893589,
         12,
         9,
         14.5,
         0.028651670423,
         14,
         10,
         17.0625,
         0.0257865033807,
         15,
         11,
         18.1875,
         0.0232078530427,
         0,
         1.125,
         1,
         1},
        {0,
         15,
         120,
         0.0078125,
         0.046875,
         1,
         0,
         29,
         29,
         33.21875,
         0.0108771845841,
         32,
         6,
         35.9375,
         0.00978946612566,
         35,
         7,
         39.8125,
         0.00881051951309,
         39,
         7,
         44.28125,
         0.00792946756178,
         44,
         8,
         49.5,
         0.00713652080561,
         48,
         8,
         53.9375,
         0.00642286872504,
         54,
         9,
         59.703125,
         0.00578058185254,
         59,
         10,
         65.09375,
         0.00520252366729,
         64,
         12,
         71.09375,
         0.00468227130056,
         71,
         12,
         79.765625,
         0.0042140441705,
         80,
         13,
         89.46875,
         0.00379263975345,
         89,
         14,
         99.390625,
         0.00341337577811,
         99,
         15,
         108.734375,
         0.0030720382003,
         109,
         17,
         119.96875,
         0.00276483438027,
         120,
         20,
         131.8046875,
         0.00248835094224,
         0,
         0.046875,
         1,
         1},
        // records 17 and on
        {1, 2, 49, 0.03125, 13, 13, 15.125, 0.138063370512, 49, 7, 54.28125, 0.0319161697056},
        {1, 2, 27, 0.0625, 5, 5, 6.75, 0.132383557873, 27, 14, 29.8125, 0.0132383557873},
        {1, 3, 102, 0.0078125, 9, 9, 10.875, 0.223834095673, 22, 10, 25.125, 0.0755993806656, 102,
         18, 113.0078125, 0.0148209838605},
        {1, 3, 256, 0.00390625, 16, 16, 18.5625, 0.107359323724, 53, 2, 58.984375, 0.029461783327,
         256, 6, 280.9609375, 0.00568817307456},
        // records 21 and on
        {0, 2, 70, 0.015625, 30, 30, 33.65625, 0.0528918647815, 70, 9, 77.9375, 0.021534728393},
        {0, 3, 52, 0.015625, 22, 22, 25.75, 0.0726511412968, 25, 4, 28.1875, 0.0653860271672, 52, 6,
         58.390625, 0.0299912199543},
        {0,
         2,
         28,
         0.0625,
         0.5625,
         -0.260087625522,
         0.02,
         16,
         16,
         17,
         0.0293449414028,
         28,
         18,
         32.3125,
         0.0146194847636,
         0,
         0.5625,
         -0.866958751741,
         1,
         1},
        {0,
         2,
         130,
         0.0078125,
         0.828125,
         1.3,
         0.0155661516348,
         71,
         71,
         65.765625,
         0.00630301912516,
         130,
         8,
         143.3984375,
         0.00225711286638,
         0,
         0.828125,
         1,
         0.778307581739,
         -1},
        // records 25 and on
        {0,
         5,
         22,
         0.0625,
         2,
         0,
         0,
         16,
         16,
         18.3125,
         0.0220564488468,
         17,
         3,
         20.5,
         0.0198508039621,
         19,
         4,
         21.8125,
         0.0178657235659,
         20,
         4,
         23.5,
         0.0160791512093,
         22,
         4,
         25.875,
         0.0144712360884,
         0,
         2,
         -1,
         1},
        {0,
         7,
         15,
         0.0625,
         1.125,
         0,
         0,
         9,
         9,
         10.875,
         0.0448155795049,
         9,
         6,
         10.875,
         0.0403340215544,
         10,
         6,
         12.5,
         0.036300619399,
         11,
         7,
         13.375,
         0.0326705574591,
         12,
         8,
         14.25,
         0.0294035017132,
         13,
         9,
         15.625,
         0.0264631515418,
         15,
         10,
         17.9375,
         0.0238168363877,
         0,
         1.125,
         -1,
         -0.57402159353},
        {1, 2, 31, 0.03125, 8, 8, 9, 0.0712943674107, 31, 8, 28.9375, 0.0130419620478},
        {1, 2, 36, 0.03125, 11, 11, 13.625, 0.159821571464, 36, 4, 39.9375, 0.04380637391},
        // records 29 and on
        {1, 3, 86, 0.015625, 11, 11, 13.625, 0.156577473735, 33, 15, 36.25, 0.0486548423072, 86, 19,
         95.71875, 0.0177944978253},
        {1,  4, 62,        0.015625,        16, 16, 18.3125, 0.109650673447,
         28, 2, 31.28125,  0.0595133559249, 40, 1,  45.375,  0.0390268795003,
         62, 2, 68.109375, 0.0248084119874},
        {1,  6, 92,      0.0078125,       16, 16, 17,       0.0301502968025,
         15, 2, 15.5625, 0.0271352671222, 17, 1,  18.125,   0.02442174041,
         18, 1, 19,      0.0201752787166, 22, 2,  23.34375, 0.0166894757784,
         92, 4, 99.4375, 0.00341338132266},
        {1,  8, 82,       0.015625,         15, 15, 15.625, 0.0293157905664,
         16, 1, 18.3125,  0.0236368896333,  20, 2,  22.125, 0.017244375537,
         26, 1, 28.75,    0.0126441332821,  35, 2,  38.25,  0.00925557835096,
         42, 1, 46.75,    0.00751751613741, 56, 2,  60.125, 0.00574094816384,
         82, 1, 90.53125, 0.00375887204065},
    };
}
// clang-format on

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    // 1. the record of every case against its pinned values
    const std::vector<std::vector<double>> expected = aux_expected();
    // 2. run every case and compare
    std::vector<Case> cases = aux_cases();
    const std::vector<Case> swept = aux_swept_cases();
    cases.insert(cases.end(), swept.begin(), swept.end());
    for (std::size_t k = 0; k < cases.size(); ++k) {
        VerifyZonotopeTrace trace;
        const VerifyResult r = aux_run(cases[k], trace);
        const Vec got = aux_record(r, trace);
        check(k < expected.size() && got.size() == expected[k].size(),
              cases[k].name + ": the record's size " + std::to_string(got.size()));
        bool same = k < expected.size() && got.size() == expected[k].size();
        for (std::size_t i = 0; same && i < got.size(); ++i) {
            same = std::abs(got[i] - expected[k][i]) <= 1e-6 * (1.0 + std::abs(expected[k][i]));
            check(same, cases[k].name + ": value " + std::to_string(i));
        }
        // the record itself, to take the values anew after a change of the search
        for (std::size_t i = 0; !same && i < got.size(); ++i) {
            std::fprintf(stderr, "%.12g%s", got[i], i + 1 < got.size() ? ", " : "\n");
        }
    }
    return test::finish("linearSys verify record");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
