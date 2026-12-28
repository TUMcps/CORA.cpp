// priv_scenario - what the two scenario converters share: XML lookup, shapes, lanes, goals
//
// See also: private/priv_scenario.h

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Matthias Althoff
// CORA: converter/commonroad2cora/commonroad2cora.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "dynamics/road/private/priv_scenario.h"
#include "cora/dynamics/road/scenario.h"
#include "cora/global/error.h"
#include "cora/global/tensor/tensor.h"
#include "cora/sets/interval/interval.h"
#include "cora/sets/polygon/polygon.h"
#include "cora/sets/polytope/polytope.h"
#include "global/private/priv_xml.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <numbers>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The number of corners of a circle.
constexpr int kCircle = 50;
/// Twice the area below which a ring is a sliver without a region.
constexpr double kSliver = 1e-9; // NOLINT(tolerance): twice the area of a sliver


// The Elements ------------------------------------------------------------------------------------

/// A tensor of numbers on the current backend.
CORA_FROM_NUMBERS Tensor aux_numbers(const std::vector<double> &v, const Shape &shape) {
    return Tensor::from_data(v, shape);
}

/// Raises a converter error at an element.
[[noreturn]] void aux_fail(const XmlNode &node, const std::string &message) {
    priv_fail(Error::converter_issue, node.place, message);
}

/// Collects the elements of the name below node, in document order.
void aux_collect(const XmlNode &node, const std::string &name, std::vector<const XmlNode *> &out) {
    for (const XmlNode &child : node.children) {
        if (child.name == name) {
            out.push_back(&child);
        }
        aux_collect(child, name, out);
    }
}


// The Shapes --------------------------------------------------------------------------------------

/// The (p, 2) tensor of a ring.
Tensor aux_tensor(const Ring &ring) {
    std::vector<double> v;
    for (const auto &p : ring) {
        v.push_back(p[0]);
        v.push_back(p[1]);
    }
    return aux_numbers(v, {int64_t(ring.size()), 2});
}

/// The ring turned by the pose's orientation and moved to (x, y).
Ring aux_placed(const Ring &local, double orientation, double x, double y) {
    const double c = std::cos(orientation), s = std::sin(orientation);
    Ring placed;
    for (const auto &p : local) {
        placed.push_back({c * p[0] - s * p[1] + x, s * p[0] + c * p[1] + y});
    }
    return placed;
}

/// The point of an element <x>, <y>.
std::array<double, 2> aux_point(const XmlNode &node) {
    return {priv_number(node, {"x"}), priv_number(node, {"y"})};
}

/// The points <point> below a node.
Ring aux_points(const XmlNode &node) {
    Ring ring;
    for (const XmlNode *point : priv_all(node, "point")) {
        ring.push_back(aux_point(*point));
    }
    return ring;
}

/// The center of a shape moved by the pose, not turned about the origin of the pose, as the
/// reference reader of CommonRoad places it.
std::array<double, 2> aux_center(const XmlNode &shape, const Pose &pose) {
    const std::vector<const XmlNode *> centers = priv_all(shape, "center");
    const std::array<double, 2> c =
        centers.empty() ? std::array<double, 2>{} : aux_point(*centers.front());
    return {c[0] + pose.x, c[1] + pose.y};
}

/// The center of mass of the region that a ring bounds, the mean of the points of a flat one.
std::array<double, 2> aux_centroid(const Ring &ring) {
    double twice = 0, x = 0, y = 0, mx = 0, my = 0;
    for (std::size_t i = 0; i < ring.size(); ++i) {
        // about the first point, so that large coordinates cancel
        const double ax = ring[i][0] - ring[0][0], ay = ring[i][1] - ring[0][1];
        const auto &n = ring[(i + 1) % ring.size()];
        const double bx = n[0] - ring[0][0], by = n[1] - ring[0][1];
        const double cross = ax * by - bx * ay;
        twice += cross;
        x += (ax + bx) * cross;
        y += (ay + by) * cross;
        mx += ax / double(ring.size());
        my += ay / double(ring.size());
    }
    if (std::abs(twice) <= kSliver) {
        return {ring[0][0] + mx, ring[0][1] + my};
    }
    return {ring[0][0] + x / (3 * twice), ring[0][1] + y / (3 * twice)};
}

/// The points of a <polygon>, turned about its center of mass and moved by the pose.
Ring aux_polygon(const XmlNode &polygon, const Pose &pose) {
    Ring ring = aux_points(polygon);
    if (ring.empty()) {
        return ring;
    }
    const std::array<double, 2> c = aux_centroid(ring);
    for (auto &p : ring) {
        p = {p[0] - c[0], p[1] - c[1]};
    }
    return aux_placed(ring, pose.orientation, c[0] + pose.x, c[1] + pose.y);
}

/// The corners of a <rectangle>.
Ring aux_rectangle(const XmlNode &rectangle, const Pose &pose) {
    const double l = 0.5 * priv_number(rectangle, {"length"});
    const double w = 0.5 * priv_number(rectangle, {"width"});
    double orientation = pose.orientation;
    const std::vector<const XmlNode *> own = priv_all(rectangle, "orientation");
    if (!own.empty()) {
        const bool exact = !priv_all(*own.front(), "exact").empty();
        orientation += exact ? priv_number(*own.front(), {"exact"}) : priv_number(*own.front());
    }
    const std::array<double, 2> center = aux_center(rectangle, pose);
    return aux_placed({{-l, -w}, {l, -w}, {l, w}, {-l, w}}, orientation, center[0], center[1]);
}

/// The corners of a <circle>.
Ring aux_circle(const XmlNode &circle, const Pose &pose) {
    const double radius = priv_number(circle, {"radius"});
    const std::array<double, 2> center = aux_center(circle, pose);
    Ring ring;
    for (int k = 0; k < kCircle; ++k) {
        const double angle = k * (2.0 * std::numbers::pi / kCircle);
        ring.push_back(
            {center[0] + radius * std::cos(angle), center[1] + radius * std::sin(angle)});
    }
    return ring;
}


// Poses -------------------------------------------------------------------------------------------

/// The pose of a state: position, orientation.
Pose aux_pose(const XmlNode &state) {
    const XmlNode *point = &priv_first(state, {"position", "point"});
    return {priv_number(*point, {"x"}), priv_number(*point, {"y"}),
            priv_number(state, {"orientation", "exact"})};
}


// The Obstacles and Goals -------------------------------------------------------------------------

/// The set and time of one place of a moving obstacle.
void aux_add(const std::vector<sets::Polytope> &pieces, const XmlNode &time, Scenario &scenario) {
    scenario.dynamic_obstacles.push_back(
        {sets::Polygon(pieces), priv_range(time, scenario.time_step)});
}

/// The goal area: the lanes referred to, else the shapes of the position.
std::optional<sets::Polygon> aux_goal_area(const XmlNode &goal, const std::vector<Lane> &lanes,
                                           const std::string &name) {
    const std::vector<const XmlNode *> positions = priv_all(goal, "position");
    if (positions.size() > 1) {
        aux_fail(goal, "more than one position of a goal");
    }
    if (positions.empty()) {
        return std::nullopt;
    }
    const std::vector<const XmlNode *> references = priv_all(*positions.front(), name);
    if (references.empty()) {
        return sets::Polygon(priv_shape(*positions.front()));
    }
    std::vector<sets::Polytope> pieces;
    for (const XmlNode *reference : references) {
        const std::string &id = reference->at("ref");
        for (const Lane &lane : lanes) {
            if (lane.id == id) {
                const sets::Polygon area = priv_lane_area(lane);
                pieces.insert(pieces.end(), area.pieces().begin(), area.pieces().end());
            }
        }
    }
    return sets::Polygon(pieces);
}

/// The range of a goal attribute that is a direct child, if it has one.
std::optional<sets::Interval> aux_child_range(const XmlNode &goal, const std::string &name) {
    for (const XmlNode &child : goal.children) {
        if (child.name == name) {
            return priv_range(child);
        }
    }
    return std::nullopt;
}

} // namespace


// ===========================================  MAIN  =========================================== //

std::vector<const XmlNode *> priv_all(const XmlNode &node, const std::string &name) {
    // 1. the matches in the order of the file
    std::vector<const XmlNode *> out;
    aux_collect(node, name, out);
    return out;
}

const XmlNode &priv_first(const XmlNode &node, const std::vector<std::string> &path) {
    // 1. one name after the other
    const XmlNode *at = &node;
    // 2. follow each name in turn
    for (const std::string &name : path) {
        const std::vector<const XmlNode *> found = priv_all(*at, name);
        if (found.empty()) {
            aux_fail(*at, "<" + at->name + "> has no <" + name + ">");
        }
        at = found.front();
    }
    // 3. the element
    return *at;
}

double priv_number(const XmlNode &node, const std::vector<std::string> &path) {
    // 1. the element and its text
    const XmlNode &at = priv_first(node, path);
    const char *text = at.text.text.c_str();
    char *end = nullptr;
    // 2. the number, with nothing but space behind
    const double value = std::strtod(text, &end);
    const std::string rest(end == nullptr ? "" : end);
    // 3. refused otherwise
    if (end == text || rest.find_first_not_of(" \t\r\n") != std::string::npos) {
        aux_fail(at, "<" + at.name + "> holds no number");
    }
    // 4. the number
    return value;
}

sets::Interval priv_range(const XmlNode &node, double factor) {
    // 1. one value or two
    double low = 0.0, high = 0.0;
    // 2. an exact value, else both ends
    if (!priv_all(node, "exact").empty()) {
        low = high = priv_number(node, {"exact"});
    } else {
        low = priv_number(node, {"intervalStart"});
        high = priv_number(node, {"intervalEnd"});
    }
    // 3. as an interval
    return {aux_numbers({low * factor}, {1}), aux_numbers({high * factor}, {1})};
}

std::vector<sets::Polytope> priv_ring(const Ring &ring) {
    // 1. twice the signed area
    double area = 0.0;
    // 2. the sum over the edges
    for (std::size_t i = 0; i < ring.size(); ++i) {
        const auto &a = ring[i];
        const auto &b = ring[(i + 1) % ring.size()];
        area +=
            (a[0] - ring[0][0]) * (b[1] - ring[0][1]) - (b[0] - ring[0][0]) * (a[1] - ring[0][1]);
    }
    // 3. a ring without area has no piece
    if (ring.size() < 3 || std::abs(area) <= kSliver) {
        return {};
    }
    // 4. else its convex pieces
    return sets::Polygon(aux_tensor(ring)).pieces();
}

std::vector<sets::Polytope> priv_shape(const XmlNode &shape, const Pose &pose) {
    // 1. the boundaries of the rectangles, circles and polygons
    std::vector<Ring> rings;
    // 2. the rectangles
    for (const XmlNode *rectangle : priv_all(shape, "rectangle")) {
        rings.push_back(aux_rectangle(*rectangle, pose));
    }
    // 3. the circles
    for (const XmlNode *circle : priv_all(shape, "circle")) {
        rings.push_back(aux_circle(*circle, pose));
    }
    // 4. the polygons
    for (const XmlNode *polygon : priv_all(shape, "polygon")) {
        rings.push_back(aux_polygon(*polygon, pose));
    }
    // 5. the pieces of all of them
    std::vector<sets::Polytope> pieces;
    // 6. the convex pieces of each
    for (const Ring &ring : rings) {
        const std::vector<sets::Polytope> part = priv_ring(ring);
        pieces.insert(pieces.end(), part.begin(), part.end());
    }
    // 7. their union
    return pieces;
}

std::vector<Lane> priv_lanes(const XmlNode &root, const std::string &name, Scenario &scenario) {
    // 1. the elements of the name with an id
    std::vector<Lane> lanes;
    // 2. each element with an id
    for (const XmlNode *node : priv_all(root, name)) {
        const std::string *id = node->find("id");
        if (id != nullptr && !id->empty()) {
            lanes.push_back({node, *id, aux_points(priv_first(*node, {"leftBound"})),
                             aux_points(priv_first(*node, {"rightBound"}))});
            scenario.lanes.push_back(priv_lane_area(lanes.back()));
        }
    }
    // 3. the lanes
    return lanes;
}

sets::Polygon priv_lane_area(const Lane &lane) {
    // 1. the two bounds as one boundary
    Ring ring = lane.left;
    ring.insert(ring.end(), lane.right.rbegin(), lane.right.rend());
    // 2. its area
    return sets::Polygon(priv_ring(ring));
}

void priv_static(const XmlNode &obstacle, Scenario &scenario) {
    // 1. the shape at the initial pose
    const XmlNode *shape = &priv_first(obstacle, {"shape"});
    const Pose pose = aux_pose(priv_first(obstacle, {"initialState"}));
    // 2. one obstacle per region
    for (sets::Polygon &region : sets::Polygon(priv_shape(*shape, pose)).get_regions()) {
        scenario.static_obstacles.push_back(std::move(region));
    }
}

void priv_dynamic(const XmlNode &obstacle, Scenario &scenario) {
    // 1. the shape and the start
    const XmlNode *shape = &priv_first(obstacle, {"shape"});
    const XmlNode *start = &priv_first(obstacle, {"initialState"});
    // 2. the initial place at time 0
    scenario.dynamic_obstacles.push_back(
        {sets::Polygon(priv_shape(*shape, aux_pose(*start))),
         sets::Interval(aux_numbers({0.0}, {1}), aux_numbers({0.0}, {1}))});
    // 3. then the occupancies, else the states of the trajectory
    const std::vector<const XmlNode *> occupancies = priv_all(obstacle, "occupancySet");
    const std::vector<const XmlNode *> trajectories = priv_all(obstacle, "trajectory");
    // 4. the later places
    if (!occupancies.empty()) {
        for (const XmlNode *occupancy : priv_all(*occupancies.front(), "occupancy")) {
            aux_add(priv_shape(priv_first(*occupancy, {"shape"})), priv_first(*occupancy, {"time"}),
                    scenario);
        }
    } else if (!trajectories.empty()) {
        for (const XmlNode *state : priv_all(*trajectories.front(), "state")) {
            aux_add(priv_shape(*shape, aux_pose(*state)), priv_first(*state, {"time"}), scenario);
        }
    } else {
        priv_warn(Warning::ignored_input, obstacle.place,
                  "a moving obstacle without occupancy set or trajectory: only its start is kept");
    }
}

void priv_planning(const XmlNode &root, const std::vector<Lane> &lanes, const std::string &name,
                   Scenario &scenario) {
    // 1. only the first problem is read
    const std::vector<const XmlNode *> problems = priv_all(root, "planningProblem");
    // 2. nothing to read without a problem
    if (problems.empty()) {
        return;
    }
    // 3. its start
    const XmlNode *start = &priv_first(*problems.front(), {"initialState"});
    const XmlNode *point = &priv_first(*start, {"position", "point"});
    // 4. as numbers
    scenario.initial_state = InitialState{priv_number(*point, {"x"}), priv_number(*point, {"y"}),
                                          priv_range(priv_first(*start, {"time"})),
                                          priv_number(*start, {"velocity", "exact"}),
                                          priv_number(*start, {"orientation", "exact"})};
    // 5. its goals
    for (const XmlNode *goal : priv_all(*problems.front(), "goalState")) {
        scenario.goals.push_back({aux_goal_area(*goal, lanes, name),
                                  priv_range(priv_first(*goal, {"time"}), scenario.time_step),
                                  aux_child_range(*goal, "velocity"),
                                  aux_child_range(*goal, "orientation")});
    }
}

void priv_information(const XmlNode &root, Scenario &scenario) {
    // 1. the tags
    const std::vector<const XmlNode *> tags = priv_all(root, "scenarioTags");
    // 2. the names of the tag elements
    if (!tags.empty()) {
        for (const XmlNode &tag : tags.front()->children) {
            scenario.tags.push_back(tag.name);
        }
    }
    // 3. the place on Earth
    const std::vector<const XmlNode *> location = priv_all(root, "location");
    // 4. the place, if the file gives it
    if (!location.empty()) {
        const XmlNode &at = *location.front();
        scenario.location =
            GeoLocation{priv_number(at, {"geoNameId"}), priv_number(at, {"gpsLatitude"}),
                        priv_number(at, {"gpsLongitude"})};
    }
}

XmlNode priv_scenario_root(const std::string &file, const std::string &root, Scenario &scenario) {
    // 1. the root element
    XmlNode node = priv_read_xml(file);
    // 2. the name of the root
    if (node.name != root) {
        aux_fail(node, "the root element must be <" + root + ">, not <" + node.name + ">");
    }
    // 3. the length of a time step
    const std::string &step = node.at("timeStepSize");
    scenario.time_step = std::atof(step.c_str());
    // 4. positive
    if (!(scenario.time_step > 0.0)) {
        aux_fail(node, "timeStepSize must be a positive number");
    }
    // 5. the root
    return node;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
