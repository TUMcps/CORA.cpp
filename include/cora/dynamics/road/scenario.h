// scenario - traffic scenarios of CommonRoad and CommonOcean XML files
//
// A scenario holds the obstacles as planar sets, the moving ones over time intervals, the lanes
// (lanelets or waterways) as polygons, and the start and goals of the first planning problem.
// Lengths are in m, times in s.
//
// Syntax:
//           Scenario s = commonroad2cora(file);
//           Scenario s = commonroad2cora(file, road_boundary);
//           Scenario s = commonocean2cora(file);
//
// Inputs:
//           file - the XML file; the ending .xml may be left out
//           road_boundary - add the area around the lanes as a static obstacle; default: true
//
// Outputs:
//           s - the scenario
//
// See also: cora/sets/polygon/polygon.h
//
// References:
//    [1] M. Althoff et al. "CommonRoad: Composable benchmarks for motion planning on roads",
//        Proc. IEEE Intelligent Vehicles Symposium, 2017.
//    [2] H. Krasowski et al. "CommonOcean: Composable benchmarks for motion planning on
//        oceans", Proc. IEEE Intelligent Transportation Systems Conference, 2022.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Matthias Althoff
// CORA: converter/commonroad2cora/commonroad2cora.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/display.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polygon/polygon.h"

#include <optional>
#include <ostream>
#include <string>
#include <vector>

namespace cora::dynamics {

/// The place of a moving obstacle over a time interval.
struct DynamicObstacle {
    /// The occupied set.
    sets::Polygon set;
    /// The time in s.
    sets::Interval time;
};

/// The start of a planning problem.
struct InitialState {
    /// The position along x [m].
    double x;
    /// The position along y [m].
    double y;
    /// The time step of the start, or an interval of steps.
    sets::Interval time;
    /// The speed [m/s].
    double velocity;
    /// The heading [rad].
    double orientation;
};

/// A goal of a planning problem; what the file does not give is missing.
struct GoalState {
    /// The goal area.
    std::optional<sets::Polygon> set;
    /// The time of arrival in s.
    sets::Interval time;
    /// The speed [m/s].
    std::optional<sets::Interval> velocity;
    /// The heading [rad].
    std::optional<sets::Interval> orientation;
};

/// Where on Earth a scenario plays.
struct GeoLocation {
    /// The id of the place in GeoNames.
    double geo_name_id;
    /// The latitude [degrees].
    double latitude;
    /// The longitude [degrees].
    double longitude;
};

/// A traffic scenario.
struct Scenario {
    /// The obstacles at rest, one region each.
    std::vector<sets::Polygon> static_obstacles;
    /// The obstacles that move, obstacle by obstacle and time by time.
    std::vector<DynamicObstacle> dynamic_obstacles;
    /// The start of the first planning problem.
    std::optional<InitialState> initial_state;
    /// The goals of the first planning problem.
    std::vector<GoalState> goals;
    /// The lanelets or waterways.
    std::vector<sets::Polygon> lanes;
    /// The shallows of a waterway scenario.
    std::vector<sets::Polygon> shallows;
    /// The tags of the scenario.
    std::vector<std::string> tags;
    /// The place on Earth.
    std::optional<GeoLocation> location;
    /// The length of a time step [s].
    double time_step = 0.0;

    /// The sizes of the scenario as data, for display and JSON.
    Record record() const;

    /// The block that operator<< prints.
    std::string display() const;
};

/// Prints the block of the scenario (display).
std::ostream &operator<<(std::ostream &out, const Scenario &s);

/// Reads a CommonRoad file (version 2018b or 2020a).
Scenario commonroad2cora(const std::string &file, bool road_boundary = true);

/// Reads a CommonOcean file (version 2022a).
Scenario commonocean2cora(const std::string &file);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
