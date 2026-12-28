// commonroad2cora - a CommonRoad XML file as obstacles, lanes and a planning problem
//
// Obstacles are read with their shapes (rectangles, circles as 50-gons, polygons) at the poses of
// their initial state, occupancy sets or trajectory. With road_boundary the box of the lanes,
// enlarged by 1 m, minus the lanes, the gaps between adjacent lanes, the joints to predecessors
// and successors and 4 m beyond open ends is one more static obstacle.
//
// Syntax:
//           Scenario s = commonroad2cora(file);
//           Scenario s = commonroad2cora(file, road_boundary);
//
// Inputs:
//           file - a CommonRoad file of version 2018b or 2020a, any string
//           road_boundary - optional, add the boundary, default: true
//
// Outputs:
//           s - the scenario; its lanes are the lanelets
//
// See also: cora/dynamics/road/scenario.h

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Matthias Althoff
// CORA: converter/commonroad2cora/commonroad2cora.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/road/scenario.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/polytope/polytope.h"
#include "dynamics/road/private/priv_scenario.h"
#include "global/private/priv_xml.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {
// The Road Boundary -------------------------------------------------------------------------------

/// The free length beyond the open end of a lane.
constexpr double kOvershoot = 4.0;

/// The quadrilateral of the open end a-b of a lane, `sign` -1 before its start, +1 behind it.
Ring aux_beyond(const std::array<double, 2> &l, const std::array<double, 2> &r, double sign) {
    const double length = std::hypot(r[0] - l[0], r[1] - l[1]);
    const double x = (r[0] - l[0]) / length * kOvershoot;
    const double y = (r[1] - l[1]) / length * kOvershoot;
    return {l, r, {r[0] - sign * y, r[1] + sign * x}, {l[0] - sign * y, l[1] + sign * x}};
}

/// The lane of the id among the first `count`, or nullptr.
const Lane *aux_find(const std::vector<Lane> &lanes, std::size_t count, const std::string &id) {
    for (std::size_t j = 0; j < count; ++j) {
        if (lanes[j].id == id) {
            return &lanes[j];
        }
    }
    return nullptr;
}

/// Adds the gap between a bound of lane i and the lane beside it, if that one came before.
void aux_gap(const std::vector<Lane> &lanes, std::size_t i, bool left, std::vector<Ring> &rings) {
    const std::string tag = left ? "adjacentLeft" : "adjacentRight";
    const std::vector<const XmlNode *> beside = priv_all(*lanes[i].node, tag);
    if (beside.size() > 1) {
        priv_fail(Error::converter_issue, lanes[i].node->place, "more than one " + tag);
    }
    if (beside.empty()) {
        return;
    }
    const Lane *other = aux_find(lanes, i, beside.front()->at("ref"));
    const std::string &direction = beside.front()->at("drivingDir");
    if (other == nullptr || (direction != "same" && direction != "opposite")) {
        return;
    }
    // the bound of the other lane that faces this one, taken against the direction of this one
    const bool same = direction == "same";
    const Ring &facing = same == left ? other->right : other->left;
    Ring ring = left ? lanes[i].left : lanes[i].right;
    if (same) {
        ring.insert(ring.end(), facing.rbegin(), facing.rend());
    } else {
        ring.insert(ring.end(), facing.begin(), facing.end());
    }
    rings.push_back(std::move(ring));
}

/// Adds the joints of lane i to its predecessors or successors, or the space beyond its end.
void aux_joints(const std::vector<Lane> &lanes, std::size_t i, bool before,
                std::vector<Ring> &rings) {
    const Lane &lane = lanes[i];
    const std::string tag = before ? "predecessor" : "successor";
    const std::vector<const XmlNode *> neighbours = priv_all(*lane.node, tag);
    const std::array<double, 2> &l = before ? lane.left.front() : lane.left.back();
    const std::array<double, 2> &r = before ? lane.right.front() : lane.right.back();
    if (neighbours.empty()) {
        rings.push_back(aux_beyond(l, r, before ? -1.0 : 1.0));
    }
    for (const XmlNode *neighbour : neighbours) {
        if (const Lane *k = aux_find(lanes, i, neighbour->at("ref"))) {
            rings.push_back({l, r, before ? k->right.back() : k->right.front(),
                             before ? k->left.back() : k->left.front()});
        }
    }
}

/// The box around the lanes without the lanes, their gaps, joints and open ends.
sets::Polygon aux_boundary(const std::vector<Lane> &lanes) {
    std::array<double, 2> low{1e300, 1e300}, high{-1e300, -1e300};
    std::vector<sets::Polytope> covered;
    std::vector<Ring> rings;
    // every lane widens the box, covers its area and adds its gaps and joints
    for (std::size_t i = 0; i < lanes.size(); ++i) {
        for (const Ring *bound : {&lanes[i].left, &lanes[i].right}) {
            for (const auto &p : *bound) {
                low = {std::min(low[0], p[0]), std::min(low[1], p[1])};
                high = {std::max(high[0], p[0]), std::max(high[1], p[1])};
            }
        }
        const sets::Polygon area = priv_lane_area(lanes[i]);
        covered.insert(covered.end(), area.pieces().begin(), area.pieces().end());
        aux_gap(lanes, i, true, rings);
        aux_gap(lanes, i, false, rings);
        aux_joints(lanes, i, true, rings);
        aux_joints(lanes, i, false, rings);
    }
    for (const Ring &ring : rings) {
        const std::vector<sets::Polytope> part = priv_ring(ring);
        covered.insert(covered.end(), part.begin(), part.end());
    }
    const sets::Polygon box(priv_ring({{low[0] - 1, low[1] - 1},
                                       {low[0] - 1, high[1] + 1},
                                       {high[0] + 1, high[1] + 1},
                                       {high[0] + 1, low[1] - 1}}));
    // one difference: a second one would first have to make the parts of the first disjoint
    return box.set_difference(sets::Polygon(covered));
}

/// The version of the file; raises for one that is not read.
const std::string &aux_version(const XmlNode &root) {
    const std::string &version = root.at("commonRoadVersion");
    if (version != "2018b" && version != "2020a") {
        CORA_FAIL(Error::not_supported,
                  "CommonRoad version '" + version + "' is not read: only 2018b and 2020a");
    }
    return version;
}

/// Adds the road boundary as a static obstacle if it is asked for and there are lanes.
void aux_add_boundary(const std::vector<Lane> &lanes, bool road_boundary, Scenario &scenario) {
    if (road_boundary && !lanes.empty()) {
        scenario.static_obstacles.push_back(aux_boundary(lanes));
    }
}


// The Obstacles -----------------------------------------------------------------------------------

/// The obstacles of either version.
void aux_obstacles(const XmlNode &root, const std::string &version, Scenario &scenario) {
    if (version == "2020a") {
        for (const XmlNode *obstacle : priv_all(root, "dynamicObstacle")) {
            priv_dynamic(*obstacle, scenario);
        }
        for (const XmlNode *obstacle : priv_all(root, "staticObstacle")) {
            priv_static(*obstacle, scenario);
        }
        return;
    }
    for (const XmlNode *obstacle : priv_all(root, "obstacle")) {
        if (priv_first(*obstacle, {"role"}).text.text == "dynamic") {
            priv_dynamic(*obstacle, scenario);
        } else {
            priv_static(*obstacle, scenario);
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Scenario commonroad2cora(const std::string &file, bool road_boundary) {
    // check inputs
    InputChecks checks;

    // 1. the file and its version
    Scenario scenario;
    const XmlNode root = priv_scenario_root(file, "commonRoad", scenario);
    const std::string &version = aux_version(root);
    // 2. the obstacles
    aux_obstacles(root, version, scenario);
    // 3. the lanelets
    const std::vector<Lane> lanes = priv_lanes(root, "lanelet", scenario);
    // 4. the planning problem and the information
    priv_planning(root, lanes, "lanelet", scenario);
    priv_information(root, scenario);
    // 5. the road boundary
    aux_add_boundary(lanes, road_boundary, scenario);
    return scenario;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
