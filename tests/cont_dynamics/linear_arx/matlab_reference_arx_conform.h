// matlab_reference_arx_conform - values of MATLAB CORA (R2024b, v2026.1.0) for linearARX conform
//
// CORA's linearARX example (A_bar = {[-0.4 0.6; 0.6 -0.4]; [0.1 0; 0.2 -0.5]}, B_bar = {[0; 0];
// [0.3; -0.7]; [0.1; 0]}, dt 0.1): one test case of 3 realizations and 6 time points, the window of
// the first two outputs of the first realization as the initial state, and conform ('interval',
// robustness 1e-9) from R0 = zonotope([0 I]) (4) and U = zonotope([0 1]) with 'gen' and 'half'.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <vector>

namespace matlab_reference_arx_conform {

/// The rows one after the other.
inline std::vector<double> flat(const std::vector<std::vector<double>> &rows) {
    std::vector<double> out;
    for (const std::vector<double> &r : rows) {
        out.insert(out.end(), r.begin(), r.end());
    }
    return out;
}

// E_y: the outputs (1, 3, 6, 2)
inline const std::vector<double> E_y = flat({
    {1.1000000000000001, 2.1000000000000001, -0.90000000000000002, 0.59999999999999998},
    {0.81952128817549319, -1.525304295705699, -1.4617727784925294, 0.89409318995360509},
    {1.0744337824297534, -0.09863623641142294, -0.64540669184345223, -0.10114944896938072},
    {1.2, 2.2000000000000002, -0.80000000000000004, 0.69999999999999996, 0.82486892155357805},
    {-1.4769907984310229, -1.4395622656835076, 0.86269511378964303, 1.0713352285432518},
    {-0.15695354618974189, -0.66198225370867758, -0.074062127478250583, 1.3},
    {2.2999999999999998, -0.69999999999999996, 0.80000000000000004, 0.85818883941638391},
    {-1.5036993433298376, -1.4461554150307636, 0.83916679304642861, 1.043756190070352},
    {-0.078072260717007458, -0.5939962035280244, -0.15351734753555524},
});

// E_u: the inputs (1, 6, 1)
inline const std::vector<double> E_u = flat({
    {0.21612092234725591, -0.16645873461885696, -0.39599699864017818, -0.26145744834544477},
    {0.1134648741852905, 0.38406811466014645},
});

/// the cost, 'gen'
inline constexpr double E_gen_fval = 1.2770614778976204;

// E_gen_p: its factors and center moves (5 + 5)
inline const std::vector<double> E_gen_p = flat({
    {0.10000000099999998, 0.10000000099999987, 0.10000000100000003, 0.10000000100000003},
    {0.025220292280986281, 0.099999999999999978, 0.099999999999999867, 0.10000000000000003},
    {0.10000000000000003, -0.010079474586285796},
});

/// the cost, 'half'
inline constexpr double E_half_fval = 1.2770614761799677;

// E_half_p: its factors and center moves (5 + 5)
inline const std::vector<double> E_half_p = flat({
    {0.10000000100000009, 0.10000000099999973, 0.10000000100000006, 0.10000000099999998},
    {0.025220292075505774, 0.099999999999998743, 0.099999999999999672, 0.099999999999999936},
    {0.10000000000000017, -0.010079474728598173},
});

} // namespace matlab_reference_arx_conform

// ---------------------------------------  END OF CODE  ---------------------------------------- //
