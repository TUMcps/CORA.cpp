// test_linear_sys_verify_record - the whole record of reachavoid:zonotope, pinned
//
// CORALean replays the grids and witnesses of a run, so what chooses them (the first error bound,
// the distances of the inner and outer sets to the specification and the refinement by them) shows
// in the verdict alone, and an error there costs steps or a verdict. Here the record of runs that
// take several passes is held: the steps, budgets and witnesses of every pass, the statistics and
// the counterexample. These are REGRESSION VALUES, taken from the code itself on 27-December-2026;
// a change of the search changes them, and they are then to be taken anew. The search itself is
// compared with CORALean's in test_lean_linear_sys_verify_zonotope_search, on the same cases.

// Authors:       Claude Sonnet 5.6, Claude Opus 5.6
// Written:       25-December-2026
// Last update:   27-December-2026
// Reviewed:      ---

// CORA.cpp only: CORA keeps no record of the passes

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/linear_sys/linear_sys.h"
#include "dynamics/linear_sys/private/priv_verify.h"
#include "dynamics/linear_sys/private/priv_verify_zonotope_pass.h"
#include "testing.h"
#include "verify_zonotope_cases.h"

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using namespace test::zonotope_cases;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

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
/// The pinned record of every case, in the order of the cases. A safe set without a witness in the
/// first violating step also has the witnesses of the step furthest outside (swept 270).
std::vector<std::vector<double>> aux_expected() {
    return {
        // records 1 and on
        {1, 4, 1947, 0.00048828125, 12, 12, 14, 0.15, 41, 17, 46.65625, 0.0379206866027, 201, 69,
         219.85546875, 0.00749645704749, 1947, 214, 2122.68505859, 0.000749645704749},
        {0, 2, 52, 0.015625, 0.9375, 0, 0, 15, 15, 18.1875, 0.116666666667, 52, 29, 57.828125,
         0.0303303990915, 0, 0.9375, 1, 1},
        {0, 4, 373, 0.00390625, 1.015625, 0, 0, 13, 13, 15.375, 0.133333333333, 21, 10, 24.4375,
         0.0784686692046, 41, 20, 46.71875, 0.037627214233, 373, 173, 409.85546875,
         0.0040153248332, 0, 1.015625, 1, 1},
        {1, 2, 92, 0.015625, 11, 11, 13.375, 0.166666666667, 92, 7, 101.71875, 0.0166666666667},
        // records 5 and on
        {0, 1, 668, 0.001953125, 1.2421875, 1.1, -0.1, 668, 668, 645.91796875, 0.000515469551165,
         0, 1.2421875, 1, -1, -1},
        {0, 1, 72, 0.015625, 0.6875, 1.25, -0.05, 72, 72, 66, 0.00428002650308, 0, 0.6875, 1, -1,
         -1},
        {0, 1, 167, 0.0078125, 0.0078125, 1.1, -0.00937505907186, 167, 167, 162.0078125,
         0.00208843698259, 0, 0.0078125, 1, -0.0937505907186, 1},
        {1, 1, 35, 0.03125, 35, 35, 36.78125, 0.0102293805923},
        // records 9 and on
        {1, 1, 11, 0.1875, 11, 11, 20.4375, 0.0589428945103},
        {0, 2, 194, 0.0078125, 22, 22, 25.25, 0.0752149000475, 194, 97, 212.609375,
         0.00775545327363, 0, 1.546875, 1, -1, -1, 0, 1.5390625, 1, -1, -1, 0, 1.54296875, 1, -1,
         -1, 0, 1.541015625, 1, -1, -1, 0, 1.544921875, 1, -1, -1, 0, 2, 1, 1, -1, 0, 1.984375, 1,
         1, -1, 0, 1.9921875, 1, 1, -1, 0, 1.98828125, 1, 1, -1, 0, 1.99609375, 1, 1, -1},
        {0, 2, 31, 0.0625, 1.0625, -0.25, 0.05, 8, 8, 9, 0.0713849996509, 31, 24, 31.4375,
         0.0143580452545, 0, 1.0625, -1, 1, 1},
        {0, 2, 60, 0.03125, 0.65625, 0.1, 0.1, 9, 9, 10.875, 0.0559824193016, 60, 52, 59.875,
         0.00617681524667, 0, 0.65625, 1, 1, 1},
        // records 13 and on
        {0, 3, 38, 0.03125, 1.25, -0.25, 0.05, 8, 8, 9, 0.0846793277666, 12, 9, 12,
         0.0450498839884, 38, 29, 35.75, 0.0112952962106, 0, 1.25, -1, 1, 1},
        {0, 3, 109, 0.0078125, 0.328125, 1, 0, 29, 29, 32.96875, 0.0551281671501, 53, 20,
         59.421875, 0.029141285921, 109, 38, 119.9375, 0.0138357972264, 0, 0.328125, 1, 1},
        {0, 8, 15, 0.0625, 1.125, 0, 0, 9, 9, 10.875, 0.0485218554472, 9, 7, 10.875,
         0.0436696699025, 10, 8, 12, 0.0393027029123, 10, 8, 12.5, 0.035372432621, 11, 8, 13.625,
         0.0318351893589, 12, 9, 14.5, 0.028651670423, 14, 10, 17.0625, 0.0257865033807, 15, 11,
         18.1875, 0.0232078530427, 0, 1.125, 1, 1},
        {0, 15, 120, 0.0078125, 0.046875, 1, 0, 29, 29, 33.21875, 0.0108771845841, 32, 6, 35.9375,
         0.00978946612566, 35, 7, 39.8125, 0.00881051951309, 39, 7, 44.28125, 0.00792946756178, 44,
         8, 49.5, 0.00713652080561, 48, 8, 53.9375, 0.00642286872504, 54, 9, 59.703125,
         0.00578058185254, 59, 10, 65.09375, 0.00520252366729, 64, 12, 71.09375, 0.00468227130056,
         71, 12, 79.765625, 0.0042140441705, 80, 13, 89.46875, 0.00379263975345, 89, 14, 99.390625,
         0.00341337577811, 99, 15, 108.734375, 0.0030720382003, 109, 17, 119.96875,
         0.00276483438027, 120, 20, 131.8046875, 0.00248835094224, 0, 0.046875, 1, 1},
        // records 17 and on
        {1, 2, 49, 0.03125, 13, 13, 15.125, 0.138063370512, 49, 7, 54.28125, 0.0319161697056},
        {1, 2, 27, 0.0625, 5, 5, 6.75, 0.132383557873, 27, 14, 29.8125, 0.0132383557873},
        {1, 3, 102, 0.0078125, 9, 9, 10.875, 0.223834095673, 22, 10, 25.125, 0.0755993806656, 102,
         18, 113.0078125, 0.0148209838605},
        {1, 3, 256, 0.00390625, 16, 16, 18.5625, 0.107359323724, 53, 2, 58.984375, 0.029461783327,
         256, 6, 280.9609375, 0.00568817307456},
        // records 21 and on
        {0, 2, 70, 0.015625, 30, 30, 33.65625, 0.0528918647815, 70, 9, 77.9375, 0.021534728393},
        {0, 4, 45, 0.03125, 20, 20, 23.375, 0.0831514200405, 22, 3, 25.25, 0.0748362780364, 24, 3,
         27.625, 0.0673526502328, 45, 7, 50.34375, 0.0350296260325},
        {0, 2, 28, 0.0625, 0.625, -0.292311884135, 0.02, 16, 16, 17, 0.030324595697, 28, 18,
         32.3125, 0.0152213940399, 0, 0.625, -0.974372947116, 1, 1},
        {0, 2, 130, 0.0078125, 0.828125, 1.3, 0.0155661516348, 71, 71, 65.765625, 0.00630301912516,
         130, 8, 143.3984375, 0.00225711286638, 0, 0.828125, 1, 0.778307581739, -1},
        // records 25 and on
        {0, 7, 22, 0.0625, 2, 0, 0, 13, 13, 15.125, 0.0276784533066, 15, 3, 17.6875,
         0.0249106079759, 15, 3, 18.1875, 0.0224195471783, 17, 4, 18.9375, 0.0201775924605, 18, 4,
         20.75, 0.0181598332145, 20, 4, 23.375, 0.016343849893, 22, 4, 25.625, 0.0147094649037, 0,
         2, -1, 1},
        {0, 7, 15, 0.0625, 1.125, 0, 0, 9, 9, 10.875, 0.0448155795049, 9, 6, 10.875,
         0.0403340215544, 10, 6, 12.5, 0.036300619399, 11, 7, 13.375, 0.0326705574591, 12, 8,
         14.25, 0.0294035017132, 13, 9, 15.625, 0.0264631515418, 15, 10, 17.9375, 0.0238168363877,
         0, 1.125, -1, -0.57402159353},
        {1, 2, 30, 0.03125, 8, 8, 9, 0.0761512520398, 30, 8, 28.25, 0.01366960253},
        {1, 2, 32, 0.03125, 9, 9, 10.875, 0.208550813463, 32, 7, 35.8125, 0.0498809161453},
        // records 29 and on
        {1, 3, 89, 0.015625, 9, 9, 10.875, 0.220465615455, 33, 15, 36.125, 0.0497788533257, 89, 17,
         98.796875, 0.017214550121},
        {1, 4, 62, 0.015625, 16, 16, 18.3125, 0.109650673447, 28, 2, 31.28125, 0.0595133559249, 40,
         1, 45.375, 0.0390268795003, 62, 2, 68.109375, 0.0248084119874},
        {1, 6, 25, 0.03125, 16, 16, 17, 0.0331972518678, 14, 2, 14.4375, 0.029877526681, 15, 1,
         15.5625, 0.0268897740129, 17, 1, 18.125, 0.0242007966116, 19, 1, 20.6875, 0.0200450219171,
         25, 2, 26.53125, 0.014306045479},
        {1, 8, 82, 0.015625, 15, 15, 15.625, 0.0293157905664, 16, 1, 18.3125, 0.0236368896333, 20,
         2, 22.125, 0.017244375537, 26, 1, 28.75, 0.0126441332821, 35, 2, 38.25, 0.00925557835096,
         42, 1, 46.75, 0.00751751613741, 56, 2, 60.125, 0.00574094816384, 82, 1, 90.53125,
         0.00375887204065},
    };
}
// clang-format on

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    // 1. the record of every case against its pinned values
    const std::vector<std::vector<double>> expected = aux_expected();
    // 2. run every case and compare
    const std::vector<Case> cases = aux_cases();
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
