// test_plot_road - the layers of road plots
//
// Counts and coordinates of the layers of each plot on a straight road, and the checked errors.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: discrDynamics/ProbOccupancyPrediction/@road/plot.m
// CORA: discrDynamics/ProbOccupancyPrediction/plotPositionDistribution.m
// CORA: discrDynamics/ProbOccupancyPrediction/@road/plotPath.m
// CORA: discrDynamics/ProbOccupancyPrediction/@road/plot3Lanes.m
// CORA: discrDynamics/ProbOccupancyPrediction/@road/plotCrossing.m
// CORA: discrDynamics/ProbOccupancyPrediction/@road/plotVehSeg.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@road/plot.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/plotPositionDistribution.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@road/plotPath.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@road/plot3Lanes.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@road/plotCrossing.m
// PROPERTY: discrDynamics/ProbOccupancyPrediction/@road/plotVehSeg.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/road/road.h"
#include "cora/global/error.h"
#include "cora/global/plot/figure.h"
#include "cora/global/plot/plot.h"
#include "cora/global/plot/road.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/zonotope/zonotope.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

using namespace cora;
using namespace cora::dynamics;
using namespace cora::sets;
using test::check;
using test::close;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Four segments straight along x, two deviation segments of 1 each.
Road aux_road() { return Road(2.0, 3.0, 2).create_path(Tensor({0.0, 0.0, 0.0}), {0.0}, {3}); }

/// The shaded segments, one layer per deviation segment of a probable segment.
void aux_shading() {
    plotting::Figure fig;
    const Tensor p({0.5, 0.0, 0.5, 0.0}), dev({0.25, 0.75});
    plotting::plot(fig, aux_road(), p, dev);
    check(fig.layers().size() == 4, "two segments by two deviations");
    check(close(fig.layers()[0].face_alpha, 0.25 / (1.02 * 0.75), 1e-12), "shade");
    plotting::Figure one;
    plotting::plot(one, aux_road(), p, dev, {.segments = std::vector<int64_t>{2, 3}});
    check(one.layers().size() == 2, "the segments given, those of probability");
    check(raises([&] { plotting::plot(fig, aux_road(), dev, dev); }, Error::dimension_mismatch),
          "one probability per segment");
}

/// The path, the lanes, the crossing and a vehicle, by the points of their layers.
void aux_lines() {
    const Road R = aux_road();
    plotting::Figure path;
    plotting::plot_path(path, R);
    check(path.layers().size() == 1 && path.layers()[0].polygons[0].size() == 4, "path");
    plotting::Figure lanes;
    plotting::plot_lanes(lanes, R, 2);
    check(lanes.layers().size() == 4 && !lanes.layers()[0].dashed && lanes.layers()[1].dashed,
          "three lanes");
    // the offset -1/2 is left of a road heading along x, at y = +1
    check(close(lanes.layers()[0].polygons[0][0][1], 1.0, 1e-12), "border");
    plotting::Figure crossing;
    plotting::plot_crossing(crossing, R, 1, 2);
    check(crossing.layers().size() == 6 && crossing.layers()[3].polygons[0].size() == 2,
          "before and after");
    plotting::Figure car;
    plotting::plot_vehicle(car, R, 1, 0,
                           Zonotope(Tensor({0.0, 0.0}), Tensor({{1.0, 0.0}, {0.0, 0.5}})));
    check(car.layers().size() == 1, "vehicle");
    check(raises([&] { plotting::plot_lanes(lanes, R, 5); }, Error::out_of_domain), "count");
}

/// Random roads: every vertex of the path is a point of the road.
void aux_random() {
    Rng rng(19);
    for (int run = 0; run < 10; ++run) {
        const Road R = Road(1.0, rng.uniform(0.5, 3.0), 3)
                           .create_path(Tensor({rng.uniform(-3.0, 3.0), 0.0, 0.0}),
                                        {rng.uniform(-0.3, 0.3)}, {6});
        plotting::Figure fig;
        plotting::plot_path(fig, R);
        const std::vector<double> xy = R.points().data();
        for (std::size_t k = 0; k < 7; ++k) {
            const auto &point = fig.layers()[0].polygons[0][k];
            check(close(point[0], xy[2 * k]) && close(point[1], xy[2 * k + 1]), "point");
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) {
        aux_shading();
        aux_lines();
    });
    aux_random();
    ChecksScope off(false);
    check(aux_road().nr_of_segments() == 4, "the same with the checks off");
    return test::finish("plot road");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
