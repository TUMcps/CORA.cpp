// priv_scenario - what the two scenario converters share: XML lookup, shapes, lanes, goals
//
// See also: cora/dynamics/road/scenario.h

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Matthias Althoff
// CORA: converter/commonroad2cora/commonroad2cora.m

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/road/scenario.h"
#include "cora/sets/polygon/polygon.h"
#include "global/private/priv_xml.h"

#include <array>
#include <string>
#include <vector>

namespace cora::dynamics {

/// A ring of points of the plane.
using Ring = std::vector<std::array<double, 2>>;

/// The pose of an obstacle.
struct Pose {
    double x = 0.0, y = 0.0, orientation = 0.0;
};

/// All elements of the name below a node, in the order of the file.
std::vector<const XmlNode *> priv_all(const XmlNode &node, const std::string &name);

/// The first element of each name in turn below a node; a missing one is an error.
const XmlNode &priv_first(const XmlNode &node, const std::vector<std::string> &path);

/// The number that the text of the element at the path is.
double priv_number(const XmlNode &node, const std::vector<std::string> &path = {});

/// The value of an element: <exact> or <intervalStart> and <intervalEnd>.
sets::Interval priv_range(const XmlNode &node, double factor = 1.0);

/// The convex pieces of the shapes of an element <shape> at a pose.
std::vector<sets::Polytope> priv_shape(const XmlNode &shape, const Pose &pose = {});

/// The pieces of the region that a ring bounds; none if it has no area.
std::vector<sets::Polytope> priv_ring(const Ring &ring);

/// A lane (lanelet or waterway) of a file.
struct Lane {
    const XmlNode *node;
    std::string id;
    Ring left, right;
};

/// The lanes of the name that have an id, in the order of the file; their areas go to the
/// scenario.
std::vector<Lane> priv_lanes(const XmlNode &root, const std::string &name, Scenario &scenario);

/// The area of a lane: the left bound, then the right bound backwards.
sets::Polygon priv_lane_area(const Lane &lane);

/// The obstacles of a <staticObstacle>: one polygon per region.
void priv_static(const XmlNode &obstacle, Scenario &scenario);

/// The places of a moving obstacle over time.
void priv_dynamic(const XmlNode &obstacle, Scenario &scenario);

/// The first planning problem: its start and goals. `lanes` answers references of the name.
void priv_planning(const XmlNode &root, const std::vector<Lane> &lanes, const std::string &name,
                   Scenario &scenario);

/// The tags and the place on Earth.
void priv_information(const XmlNode &root, Scenario &scenario);

/// The root of the scenario file; raises unless it is named `root` and has the time step.
XmlNode priv_scenario_root(const std::string &file, const std::string &root, Scenario &scenario);

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
