// matlab_reference - values computed by MATLAB CORA (R2024b, v2026.1.0) for `linearSys`, without
//
// inputs, to check against: the correction matrix `F` of `taylorMatrices`, and the support function
// of every reachable set along fixed directions (`reach`, `linAlg = 'wrapping-free'`; without
// inputs CORA's `standard` gives the same sets).
//
// Each system is the MATLAB call `linearSys(A)`, the initial set `zonotope(c, G)`, and the
// step size and Taylor order below.

// Authors:       Claude Sonnet 5.5
// Written:       02-November-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <vector>

namespace matlab_reference {

struct System {
    int n, m;
    std::vector<double> A, c, G; // row-major: n×n, n, n×m
    double time_step;
    int taylor_terms;
    std::vector<double> F_inf, F_sup; // n×n
    std::vector<double> dirs;         // one direction per row
    // The support along each direction: per step, and for the time points per time point.
    std::vector<std::vector<double>> time_interval, time_point;
};

/// A damped oscillator, step 0.1, order 8, five steps.
inline const System &oscillator() {
    static const System s{
        // the oscillator of the MATLAB reference
        2,
        2,
        {-0.2, 1.0, -1.0, -0.2},
        {1.0, 0.5},
        {0.1, 0.0, 0.0, 0.2},
        0.1,
        8,
        {-3.9476137617237179e-05, -1.5390117296157174e-06, -0.0005564528717124116,
         -3.9476137617237179e-05},
        {0.0012000413732381331, 0.0005564528717124116, 1.5390117296157174e-06,
         0.0012000413732381331},
        // the directions, then the supports of the time intervals and of the time points
        {1, 0, 0, 1, 1, 1, 1, -2},
        {{1.14551093304521, 0.710682871515058, 1.81718295345275, 0.765085217909499},
         {1.17453307773407, 0.60483335615097, 1.73067562161623, 0.983574784598129},
         {1.1904535553181, 0.49697347929813, 1.62993177830263, 1.18347864499177},
         {1.20249549452805, 0.3882807197523, 1.51653581320245, 1.36348935159334},
         {1.20352688786842, 0.279894870376489, 1.39214903709877, 1.52255335260261}},
        {{1.1, 0.7, 1.8, 0.5},
         {1.14133154679847, 0.59464030962414, 1.71640053991283, 0.732292337742362},
         {1.16941695585957, 0.487354876938997, 1.6185959538163, 0.948017296106397},
         {1.18448954012092, 0.379312011536149, 1.50813946173885, 1.14562713552654},
         {1.18690601169904, 0.271641928077119, 1.38665225230257, 1.32381932321135},
         {1.17713800989948, 0.165426727747973, 1.25580430434923, 1.48154018593495}}};
    return s;
}

/// Three dimensions with mixed signs, step 0.2, order 6, five steps.
inline const System &three_dimensional() {
    // three states with mixed signs
    static const System s{3,
                          3,
                          {-0.3, 1.0, 0.0, -1.0, -0.2, 0.4, 0.0, -0.5, -0.1},
                          {1.0, -0.5, 0.2},
                          {0.2, 0.1, 0.0, 0.0, 0.1, 0.3, 0.1, 0.0, 0.1},
                          0.2,
                          6,
                          {-0.00042122090693077189, -3.5568565301228018e-05, -0.0020006949304483047,
                           -0.0030184306093590002, -0.00044040581779091495, -1.1968832800093533e-05,
                           -0.0025008686630603729, -0.0010400033572963055, -4.7413680734117169e-05},
                          {0.0045519218543668832, 0.003018430609359028, 0.00013514010751758312,
                           3.5568565301200255e-05, 0.0058021703810981666, 0.00083200268583706952,
                           0.00016892513439697112, 1.4961041000085691e-05, 0.00095029964997380941},
                          // the directions, then the supports of the time intervals and points
                          {1, 0, 0, 0, 1, -1, 1, 1, 1},
                          {{1.37574147500652, -0.243327651818315, 1.62670556210996},
                           {1.24729211171551, -0.421329212907627, 1.2982077551965},
                           {1.0866903707742, -0.577905530499162, 1.00900967924585},
                           {0.908915427389632, -0.710387714054761, 0.75395961998395},
                           {0.718713594351591, -0.818913645606407, 0.540786908586265}},
                          {{1.3, -0.3, 1.6},
                           {1.18393222706289, -0.461747871409684, 1.28819866376388},
                           {1.03759441162134, -0.610003512122886, 1.00058364887793},
                           {0.870221724737951, -0.738334413907686, 0.747137682446962},
                           {0.691234861044643, -0.841842952048673, 0.535371444114894},
                           {0.509776133492265, -0.901272586984239, 0.37018651148704}}};
    return s;
}

/// `x' = -x` on `[1, 3]`, step 0.05, order 8, ten steps; the directions are `+1` and `-1`,
/// so the support along `-1` is minus the lower bound. No time points recorded.
inline const System &scalar() {
    // one state with a negative drift
    static const System s{1,
                          1,
                          {-1.0},
                          {2.0},
                          {1.0},
                          0.05,
                          8,
                          {-0.00031262305180381335},
                          {8.0201470440000716e-06},
                          // the directions, then the supports of the time intervals
                          {1, -1},
                          {{3.00032866334589, -0.901520979846017},
                           {2.85400090774751, -0.857553282834246},
                           {2.71480964100118, -0.815729915709118},
                           {2.58240681243854, -0.775946298268},
                           {2.45646134602264, -0.738102950744929},
                           {2.33665831248536, -0.702105245059378},
                           {2.22269814184026, -0.667863168196765},
                           {2.11429587430152, -0.635291097129032},
                           {2.01118044773607, -0.604307584712476},
                           {1.91309401986707, -0.574835156027466}},
                          {}};
    return s;
}

} // namespace matlab_reference

// ---------------------------------------  END OF CODE  ---------------------------------------- //
