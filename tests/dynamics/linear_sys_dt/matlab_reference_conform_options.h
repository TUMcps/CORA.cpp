// matlab_reference_conform_options - values of MATLAB CORA for the options of conform
//
// MATLAB R2024b, CORA v2026.1.0.
// On the pedestrian suite of matlab_reference_conform with the estimates zonotope([0 I 1]) of R0
// and U (robustness 1e-9): the cost 'frob' with the constraints 'gen' and 'half'; the recursion
// 'recAlpha' ('half', batchSize 1, forgetting 0.9, forgettingCost 0.5) and 'recUnSiCo' ('half',
// batchSize 1, numCluster 1000: no clustering). A suite of 12 single time points of the pedestrian
// (two of them moved far off) with R0 = zonotope([0 I]), U = zonotope([0 I]): conform ('gen')
// without outliers and with numOutlier 2 by 'RMSE'.

// Authors:       Claude Opus 5.5
// Written:       30-November-2026
// Last update:   ---
// Reviewed:      ---

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include <vector>

namespace matlab_reference_conform_options {

/// The rows one after the other.
inline std::vector<double> flat(const std::vector<std::vector<double>> &rows) {
    std::vector<double> out;
    for (const std::vector<double> &r : rows) {
        out.insert(out.end(), r.begin(), r.end());
    }
    return out;
}

/// the cost 'frob', 'gen'
inline constexpr double A_frob_gen_fval = 0.023802899487516592;

// A_frob_gen_p: its factors alpha (10)
inline const std::vector<double> A_frob_gen_p = flat({
    {0.048952900282904464, 0.048721552913120782, 0.0015681371904598795},
    {0.0015817316451114424, 0.023755471588663306, 0.23078673489739265, 0.22792578589234547},
    {0.04895290107910226, 0.048721553713138986, 0.024476450224030746},
});

/// the cost 'frob', 'half'
inline constexpr double A_frob_half_fval = 0.02380288935121538;

// A_frob_half_p: its factors alpha (10)
inline const std::vector<double> A_frob_half_p = flat({
    {0.04895289665911999, 0.048721557658159186, 0.00010891455733597554},
    {0.0001078885890537513, 0.023755469820504752, 0.034375878355791312, 0.025757127435616201},
    {0.04895289665911999, 0.048721557658159186, 0.02447644762585887},
});

/// 'recAlpha': the cost of the last batch
inline constexpr double A_rec_alpha_fval = 2.52254281844565;

// A_rec_alpha_p: its factors (10)
inline const std::vector<double> A_rec_alpha_p = flat({
    {0.21708181847434985, 0.14845715728850659, 0, 0.41153549317812649, 0, 0, 0, 0, 0, 0},
});

/// 'recUnSiCo': the cost of the last batch
inline constexpr double A_rec_unsico_fval = 2.5114313781298407;

// A_rec_unsico_p: its factors (10)
inline const std::vector<double> A_rec_unsico_p = flat({
    {0.21708181847434985, 0.14845715728850659, 0, 0.41153549317812649, 0, 0, 0, 0, 0, 0},
});

// B_y: the outputs (12, 2)
inline const std::vector<double> B_y = flat({
    {0.034147588153254485, 0.0037576554177955745, 0.090487177218047984},
    {-0.033018395969929171, 0.064107593811350089, 0.10934917528303348, 1.4252048467244778},
    {-1.2226995424206466, -0.14588018613424486, -0.11202984546955386, -0.029269107521090926},
    {0.041495241210999831, 0.11567466780091548, -0.036044651225626723, 0.10070573979902123},
    {-0.1431093485698991, 1.491251506814858, -1.1701731890106157, -0.056614244993190524},
    {0.022443639658604377, -0.050058259418891374, -0.097120956372007503},
    {-0.051003112442740584, 0.06600051541176663},
});

// B_x0: the initial states (12, 4)
inline const std::vector<double> B_x0 = flat({
    {0.084147098480789662, -0.041614683654714241, 0.014112000805986721, 0.054030230586813978},
    {0.090929742682568176, -0.065364362086361191, -0.027941549819892587},
    {-0.041614683654714241, 0.014112000805986721, 0.096017028665036613, 0.041211848524175664},
    {-0.098999249660044544, -0.075680249530792831, -0.014550003380861355},
    {-0.0536572918000435, -0.065364362086361191, -0.095892427466313851},
    {-0.083907152907645249, 0.065028784015711688, 0.028366218546322625},
    {-0.027941549819892587, 0.084385395873249225, -0.075098724677167619},
    {0.096017028665036613, 0.065698659871878909, 0.013673721820783361, 0.083665563853605615},
    {0.075390225434330466, 0.09893582466233819, -0.095765948032338469, -0.090557836200662378},
    {-0.014550003380861355, 0.041211848524175664, 0.066031670824408015, 0.095637592840450314},
    {-0.0911130261884677, -0.054402111088936979, 0.0408082061813392, -0.098803162409286188},
    {-0.083907152907645249, -0.099999020655070353, -0.099996082639463718},
    // entries 42 on
    {0.099991186010726721, 0.00044256979880507859, -0.0536572918000435, 0.0424179007336997},
    {-0.099177885344311587, 0.084385395873249225},
});

// B_u: the inputs (12, 2)
inline const std::vector<double> B_u = flat({
    {-0.1917848549326277, 0.15078045086866093, -0.10880422217787396, 0.027347443641566722},
    {0.13005756803142338, -0.10954585204485368, 0.18258905014552554, -0.19252117326271334},
    {-0.026470350019554608, -0.18073844101830136, -0.19760632481857238, -0.07999706299767026},
    {-0.085636533899230205, 0.060118508748727421, 0.14902263209586977, 0.17064402154451683},
    {0.17018070490682369, 0.19717931631650995, -0.052474970740785755, 0.12666384061725997},
    {-0.19995103467172398, -0.0061950063462432921, -0.060962124220443337},
    {-0.13600469911746776},
});

/// the cost without outliers
inline constexpr double B_none_fval = 1.4162309067451697;

/// the cost with two outliers by 'RMSE'
inline constexpr double B_rmse_fval = 0.097542911725909218;

} // namespace matlab_reference_conform_options

// ---------------------------------------  END OF CODE  ---------------------------------------- //
