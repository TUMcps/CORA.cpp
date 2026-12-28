// road_fixtures - the road, database and scenario file that the tests of the road share
//
// The scenario: two adjacent lanes of 4 m and 3 m with a gap of 1 m, an obstacle of two regions,
// a car on a trajectory, one with an occupancy set and a planning problem with two goals.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA.cpp only: test fixtures.

#pragma once

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/road/intersection_database.h"
#include "cora/dynamics/road/road.h"
#include "cora/global/tensor/tensor.h"

#include <filesystem>
#include <fstream>
#include <numbers>
#include <string>

namespace road_test {

/// The road of the MATLAB reference: 4 segments straight up, then 3 turning left by 0.1.
inline cora::dynamics::Road reference_road() {
    return cora::dynamics::Road(4.0, 5.0, 8)
        .create_path(cora::Tensor({std::numbers::pi / 2, 0.0, 0.0}), {0.0, 0.1}, {4, 3});
}

/// The coarse database of the MATLAB reference.
inline const cora::dynamics::IntersectionDatabase &coarse_database() {
    static const cora::dynamics::IntersectionDatabase D =
        cora::dynamics::intersection_database({.deviation_segments = 3,
                                               .nr_of_x_segments = 5,
                                               .nr_of_y_segments = 4,
                                               .nr_of_angle_segments = 6});
    return D;
}

/// The small CommonRoad scenario.
inline std::string scenario_text() {
    return R"(<?xml version="1.0"?>)"
           R"(<commonRoad commonRoadVersion="2020a" timeStepSize="0.1">)"
           R"(<location><geoNameId>-999</geoNameId><gpsLatitude>48.1</gpsLatitude>)"
           R"(<gpsLongitude>11.5</gpsLongitude></location>)"
           R"(<scenarioTags><urban/><intersection/></scenarioTags>)"
           // the two lanelets, adjacent with a gap
           R"(<lanelet id="1"><leftBound><point><x>0</x><y>4</y></point><point><x>10</x><y>)"
           R"(4</y></point></leftBound><rightBound><point><x>0</x><y>0</y></point><point><x>)"
           R"(10</x><y>0</y></point></rightBound><adjacentLeft ref="2" drivingDir="same"/>)"
           R"(</lanelet>)"
           R"(<lanelet id="2"><leftBound><point><x>0</x><y>8</y></point><point><x>10</x><y>)"
           R"(8</y></point></leftBound><rightBound><point><x>0</x><y>5</y></point><point><x>)"
           R"(10</x><y>5</y></point></rightBound><adjacentRight ref="1" drivingDir="same"/>)"
           R"(</lanelet>)"
           // the obstacle at rest, then the two moving ones
           R"(<staticObstacle id="3"><type>parkedVehicle</type><shape><circle><radius>)"
           R"(1</radius></circle><polygon><point><x>2</x><y>0</y></point><point><x>4</x><y>)"
           R"(0</y></point><point><x>4</x><y>2</y></point></polygon></shape><initialState>)"
           R"(<position><point><x>5</x><y>1</y></point></position><orientation><exact>)"
           R"(0</exact></orientation><time><exact>0</exact></time><velocity><exact>5.0</exact>)"
           R"(</velocity></initialState></staticObstacle>)"
           // a car on a trajectory
           R"(<dynamicObstacle id="4"><type>car</type><shape><rectangle><length>4</length>)"
           R"(<width>2</width></rectangle></shape><initialState><position><point><x>2</x><y>)"
           R"(2</y></point></position><orientation><exact>0</exact></orientation><time><exact>)"
           R"(0</exact></time><velocity><exact>5.0</exact></velocity></initialState>)"
           R"(<trajectory><state><position><point><x>4</x><y>2</y></point></position>)"
           R"(<orientation><exact>0</exact></orientation><time><exact>1</exact></time>)"
           R"(<velocity><exact>5.0</exact></velocity></state><state><position><point><x>6</x>)"
           R"(<y>2.5</y></point></position><orientation><exact>0.2</exact></orientation><time>)"
           R"(<exact>2</exact></time><velocity><exact>5.0</exact></velocity></state>)"
           R"(</trajectory></dynamicObstacle>)"
           // a car with an occupancy set
           R"(<dynamicObstacle id="5"><type>car</type><shape><circle><radius>0.5</radius>)"
           R"(</circle></shape><initialState><position><point><x>8</x><y>6</y></point>)"
           R"(</position><orientation><exact>0</exact></orientation><time><exact>0</exact>)"
           R"(</time><velocity><exact>5.0</exact></velocity></initialState><occupancySet>)"
           R"(<occupancy><shape><polygon><point><x>8</x><y>6</y></point><point><x>9</x><y>)"
           R"(6</y></point><point><x>9</x><y>7</y></point><point><x>8</x><y>7</y></point>)"
           R"(</polygon></shape><time><intervalStart>1</intervalStart><intervalEnd>)"
           R"(3</intervalEnd></time></occupancy></occupancySet></dynamicObstacle>)"
           // the planning problem with its two goals
           R"(<planningProblem id="9"><initialState><position><point><x>1</x><y>2</y></point>)"
           R"(</position><orientation><exact>0</exact></orientation><time><exact>0</exact>)"
           R"(</time><velocity><exact>3.5</exact></velocity></initialState>)"
           R"(<goalState><position><lanelet ref="1"/></position><time><intervalStart>)"
           R"(10</intervalStart><intervalEnd>20</intervalEnd></time><velocity><intervalStart>)"
           R"(1</intervalStart><intervalEnd>2</intervalEnd></velocity></goalState>)"
           R"(<goalState><position><rectangle><length>2</length><width>1</width><center><x>)"
           R"(5</x><y>6</y></center></rectangle></position><time><intervalStart>)"
           R"(30</intervalStart><intervalEnd>40</intervalEnd></time><orientation><exact>)"
           R"(0.5</exact></orientation></goalState></planningProblem>)"
           R"(</commonRoad>)";
}

/// Writes a text to a file of the temporary folder and returns its path.
inline std::string scenario_file(const std::string &name, const std::string &text) {
    const std::filesystem::path path = std::filesystem::temp_directory_path() / name;
    std::ofstream(path) << text;
    return path.string();
}

/// The text with every `from` replaced by `to`.
inline std::string replaced(std::string text, const std::string &from, const std::string &to) {
    for (auto at = text.find(from); at != std::string::npos; at = text.find(from, at + to.size())) {
        text.replace(at, from.size(), to);
    }
    return text;
}

} // namespace road_test

// ---------------------------------------  END OF CODE  ---------------------------------------- //
