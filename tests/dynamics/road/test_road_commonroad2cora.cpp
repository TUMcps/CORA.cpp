// test_road_commonroad2cora - CommonRoad files as obstacles, lanes and planning problems
//
// A small scenario against the values of MATLAB, random boxes and the refused files.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: converter/commonroad2cora/commonroad2cora.m
// PROPERTY: converter/commonroad2cora/commonroad2cora.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/road/scenario.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "dynamics/road/road_fixtures.h"
#include "testing.h"

#include <cmath>
#include <string>

using namespace cora;
using namespace cora::dynamics;
using test::check;
using test::close;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Obstacles, lanes, problem and information, with the values of MATLAB except the gap between
/// the lanes, of which CORA removes only half (31 m^2 instead of 26).
void aux_values() {
    const std::string file = road_test::scenario_file("cora_road.xml", road_test::scenario_text());
    const Scenario s = commonroad2cora(file);
    check(s.static_obstacles.size() == 3 && close(s.static_obstacles[1].volume(), 2.0) &&
              close(s.static_obstacles[2].volume(), 26.0, 1e-9),
          "static obstacles and road boundary");
    check(s.dynamic_obstacles.size() == 5 && close(s.dynamic_obstacles[2].set.volume(), 8.0),
          "a car at three times, one with an occupancy set");
    check(close(s.dynamic_obstacles[4].time.sup(), {0.3}, 1e-12), "time of the occupancy");
    check(s.lanes.size() == 2 && close(s.lanes[1].volume(), 30.0), "lanelets");
    check(s.initial_state && close(s.initial_state->velocity, 3.5), "start");
    check(s.goals.size() == 2 && close(s.goals[0].set->volume(), 40.0) &&
              close(s.goals[0].time.sup(), {2.0}) && close(s.goals[1].time.inf(), {3.0}) &&
              s.goals[1].orientation && !s.goals[1].velocity,
          "each goal keeps its own attributes");
    check(s.tags.size() == 2 && s.location && close(s.location->latitude, 48.1), "information");
    check(commonroad2cora(file, false).static_obstacles.size() == 2, "no boundary");
    check(s.display().find("5 dynamic") != std::string::npos, "display");
}

/// A polygon given in the frame of the obstacle moves with it (CORA leaves it at the origin).
void aux_polygon_frame() {
    const std::string car =
        "<?xml version=\"1.0\"?><commonRoad commonRoadVersion=\"2020a\" timeStepSize=\"1\">"
        "<dynamicObstacle><shape><polygon><point><x>-1</x><y>-1</y></point><point><x>1</x>"
        "<y>-1</y></point><point><x>0</x><y>1</y></point></polygon></shape><initialState>"
        "<position><point><x>10</x><y>0</y></point></position><orientation><exact>0</exact>"
        "</orientation></initialState></dynamicObstacle></commonRoad>";
    const Scenario s = commonroad2cora(road_test::scenario_file("cora_car.xml", car));
    check(close(s.dynamic_obstacles[0].set.interval().inf(), {9.0, -1.0}, 1e-12), "at its pose");
}

/// Off-centre shapes of a turned obstacle, placed as commonroad-io does: a centre is only moved, a
/// rectangle turns about its centre, a polygon about its centre of mass.
void aux_off_centre() {
    const auto box = [](const std::string &shape) {
        const std::string text =
            "<commonRoad commonRoadVersion=\"2018b\" timeStepSize=\"1\"><obstacle><role>static"
            "</role><shape>" +
            shape +
            "</shape><initialState><position><point><x>10</x><y>0</y></point></position>"
            "<orientation><exact>1.5707963267948966</exact></orientation></initialState>"
            "</obstacle></commonRoad>";
        return commonroad2cora(road_test::scenario_file("cora_off.xml", text))
            .static_obstacles[0]
            .interval();
    };
    const auto rect = box("<rectangle><length>4</length><width>2</width><center><x>2</x><y>1</y>"
                          "</center></rectangle>");
    check(close(rect.inf(), {11.0, -1.0}, 1e-9) && close(rect.sup(), {13.0, 3.0}, 1e-9),
          "rectangle");
    const auto circle = box("<circle><radius>1</radius><center><x>2</x><y>0</y></center></circle>");
    check(close(circle.inf(), {11.0, -1.0}, 1e-2) && close(circle.sup(), {13.0, 1.0}, 1e-2),
          "circle");
    // the centre of mass (3, 0) of this triangle: (2, -1), (4, -1), (3, 2)
    const auto triangle = box("<polygon><point><x>2</x><y>-1</y></point><point><x>4</x><y>-1</y>"
                              "</point><point><x>3</x><y>2</y></point></polygon>");
    check(close(triangle.inf(), {11.0, -1.0}, 1e-9) && close(triangle.sup(), {14.0, 1.0}, 1e-9),
          "polygon");
}

/// Random static boxes: the area of each is length times width, wherever it stands.
void aux_random() {
    Rng rng(67);
    for (int run = 0; run < 10; ++run) {
        const double l = rng.uniform(0.5, 6.0), w = rng.uniform(0.5, 3.0);
        const std::string text = "<commonRoad commonRoadVersion=\"2018b\" "
                                 "timeStepSize=\"1\"><obstacle><role>static</role>"
                                 "<shape><rectangle><length>" +
                                 std::to_string(l) + "</length><width>" + std::to_string(w) +
                                 "</width></rectangle></shape><initialState><position><point><x>" +
                                 std::to_string(rng.uniform(-9.0, 9.0)) + "</x><y>" +
                                 std::to_string(rng.uniform(-9.0, 9.0)) +
                                 "</y></point></position><orientation><exact>" +
                                 std::to_string(rng.uniform(-3.0, 3.0)) +
                                 "</exact></orientation></initialState></obstacle></commonRoad>";
        const Scenario s = commonroad2cora(road_test::scenario_file("cora_box.xml", text));
        check(close(s.static_obstacles[0].volume(),
                    std::stod(std::to_string(l)) * std::stod(std::to_string(w)), 1e-6),
              "area");
    }
}

/// A missing file, another root and a version that is not read.
void aux_refused() {
    check(raises([] { commonroad2cora("no_such_file.xml"); }, Error::file_not_found), "missing");
    const std::string other = road_test::scenario_file("cora_other.xml", "<a timeStepSize=\"1\"/>");
    check(raises([&] { commonroad2cora(other); }, Error::converter_issue), "root");
    const std::string old = road_test::scenario_file(
        "cora_old.xml", road_test::replaced(road_test::scenario_text(), "2020a", "2017a"));
    check(raises([&] { commonroad2cora(old); }, Error::not_supported), "version");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) { aux_values(); });
    aux_polygon_frame();
    aux_off_centre();
    aux_random();
    aux_refused();
    // the same with the checks off
    ChecksScope off(false);
    aux_values();
    return test::finish("road commonroad2cora");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
