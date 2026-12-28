// test_road_crash_check - whether a follower reaches its leader
//
// The verdicts of MATLAB, an explicit time stepping of the same model and the errors.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: discrDynamics/ProbOccupancyPrediction/interaction/crashCheck.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/interaction/crashCheck.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/road/occupancy.h"
#include "cora/dynamics/road/road.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "testing.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using test::check;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Whether a crash of MATLAB's crashCheck (follower, leader, inputs, horizon) is found too.
void aux_matlab_crash() {
    struct Case {
        double xf, vf, xl, vl, uf, ul, t;
        bool crash;
    };
    // both verdicts of MATLAB
    const std::vector<Case> cases = {
        {1.1099658554486975, 17.414646123547527, 3.5905957195218146, 7.3488872635033724,
         -0.023177622410341714, 0.22348772580529142, 2.5977235694409466, true},
        {2.5920899393647163, 5.9360100315244395, 4.8447446832997354, 0.6459301501189989,
         0.47688059239794001, -0.11738155420809382, 0.77492960313795356, true},
        {4.3996851560063943, 5.4817292398444923, 9.3705053849790101, 2.3686394618691837,
         0.25757581775896665, 0.15967562037909011, 2.0997875898749627, true},
        {4.8011335764284695, 3.7682931119187035, 5.0928123159823127, 1.6364443710396053,
         0.39968722825311498, 0.55902917111105954, 0.36879927731724443, true},
        {2.88831429064878, 0.032843454320905519, 9.0739856335135016, 5.118361409046857,
         0.97124880560837767, -0.48180480717778851, 2.7074906557886105, true},
        {4.3524154350074156, 18.454992278913398, 4.3789859853967386, 3.7559069740606184,
         0.962937475212021, -0.20211039219429905, 2.741197432760754, true},
        {2.7322824898623885, 15.417081742804491, 8.5514553897238841, 0.23289250938174177,
         -0.82694862319558982, -0.77709237524395336, 1.053735335071643, true},
        {4.8245764626318248, 12.635321054754909, 14.624498894016167, 4.5286559687420507,
         0.27071241116378619, 0.62380478236082126, 3.0800478457316229, true},
        // and cases without a crash
        {1.3290955876775361, 5.6937176128272764, 4.3721540569629855, 2.6205115815098727,
         -0.7116713986931591, -0.66877427759746477, 3.1917915872038254, false},
        {2.4670752594837984, 11.66999487440113, 13.738667483062017, 7.5483206561270366,
         -0.77661514563285716, 0.68710993222044747, 1.3380844552678572, false},
        {0.55555374770182631, 9.566780879735699, 10.755314136336148, 4.1179037360054327,
         -0.10678434415537352, 0.60095284150113937, 0.36117413534445192, false},
        {2.8630932440389962, 8.2276723155875313, 14.684734816388652, 6.4112122432885608,
         -0.8920757957097063, -0.6190444530889947, 1.6572565374509265, false},
        {1.6512662597975314, 1.6547713815997533, 7.9718770453006282, 5.2867551276670826,
         0.78596858871059672, 0.93031509402868129, 2.6097980306739439, false},
        {1.1982021980611246, 4.4296552008599033, 5.5613997597103975, 6.4825138568988141,
         -0.8798076602673004, -0.10051288420688786, 2.7395115824500347, false},
        {4.0732100577893018, 16.205710583649914, 11.145696596594213, 7.3178747209396962,
         -0.88035672649073082, 0.92999328054066455, 2.0129256505674173, false},
        {1.5125905625019715, 16.514116529967012, 9.4255979267418262, 7.8920115312271673,
         -0.78502093284980212, 0.16183705526679071, 1.7184844651718605, false},
    };
    // each case as MATLAB decides it
    for (const Case &c : cases) {
        check(crash_check(Tensor({c.xf, c.vf}), Tensor({c.xl, c.vl}), c.uf, c.ul, c.t) == c.crash,
              "crash of MATLAB");
    }
}

/// The acceleration of the model.
double aux_accelerate(double v, double u) {
    if (v <= 0.0) {
        return 0.0;
    }
    return v < 7.32 || u < 0.0 ? 7.0 * u : 7.0 * 7.32 / v * u;
}

/// The smallest gap of an explicit time stepping of the same two phases.
double aux_stepped_gap(double xf, double vf, double xl, double vl, double uf, double ul,
                       double horizon) {
    const double h = 1e-4;
    double gap = xl - xf, smallest = gap;
    for (double t = 0.0; t < 101.0 * horizon; t += h) {
        const bool braking = t >= horizon;
        const double a = aux_accelerate(vf, braking ? -1.0 : uf);
        const double b = aux_accelerate(vl, braking ? -1.0 : ul);
        const double nf = std::max(vf + h * a, a < 0.0 ? 0.0 : vf);
        const double nl = std::max(vl + h * b, b < 0.0 ? 0.0 : vl);
        xf += 0.5 * h * (vf + nf);
        xl += 0.5 * h * (vl + nl);
        const bool stood = vf > 0.0 && nf <= 0.0;
        vf = nf;
        vl = nl;
        gap = xl - xf;
        smallest = std::min(smallest, gap);
        if (stood) {
            break;
        }
    }
    return smallest;
}

/// Random followers behind leaders: the closed form agrees with the stepping away from a touch.
void aux_stepping() {
    Rng rng(5);
    int crashes = 0;
    for (int run = 0; run < 60; ++run) {
        const double xf = rng.uniform(0.0, 5.0), vf = rng.uniform(0.0, 20.0);
        const double xl = xf + rng.uniform(0.0, 20.0), vl = rng.uniform(0.0, 12.0);
        const double uf = rng.uniform(-1.0, 1.0), ul = rng.uniform(-1.0, 1.0);
        const double t = rng.uniform(0.2, 2.0);
        const double gap = aux_stepped_gap(xf, vf, xl, vl, uf, ul, t);
        if (std::abs(gap) < 0.01) {
            continue;
        }
        const bool crash = crash_check(Tensor({xf, vf}), Tensor({xl, vl}), uf, ul, t);
        check(crash == (gap < 0.0), "stepping");
        crashes += crash ? 1 : 0;
    }
    check(crashes > 5, "both verdicts occur");
}

/// A follower that stands never crashes; the checked errors.
void aux_crash_edges() {
    check(!crash_check(Tensor({0.0, 0.0}), Tensor({1.0, 0.0}), 1.0, 0.0, 1.0), "standing");
    check(crash_check(Tensor({0.0, 10.0}), Tensor({1.0, 0.0}), 0.0, 0.0, 1.0), "into it");
    check(raises([] { crash_check(Tensor({0.0}), Tensor({1.0, 0.0}), 0.0, 0.0, 1.0); },
                 Error::dimension_mismatch),
          "state");
    check(raises([] { crash_check(Tensor({0.0, 1.0}), Tensor({1.0, 0.0}), 0.0, 0.0, 0.0); },
                 Error::wrong_value),
          "horizon");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    aux_matlab_crash();
    aux_stepping();
    test::for_each_backend([](const std::string &) { aux_crash_edges(); });
    // the same with the checks off
    ChecksScope off(false);
    check(crash_check(Tensor({0.0, 10.0}), Tensor({1.0, 0.0}), 0.0, 0.0, 1.0),
          "the same with the checks off");
    return test::finish("road crash_check");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
