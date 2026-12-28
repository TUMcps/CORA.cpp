// test_road_commonocean2cora - CommonOcean files as obstacles, waterways and planning problems
//
// The small scenario as a sea chart, random shallows and the refused files.

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Matthias Althoff, Tobias Ladner
// CORA: converter/commonocean2cora/commonocean2cora.m
// PROPERTY: converter/commonocean2cora/commonocean2cora.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/road/scenario.h"
#include "cora/global/error.h"
#include "cora/global/rng.h"
#include "cora/global/settings.h"
#include "dynamics/road/road_fixtures.h"
#include "testing.h"

#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <string>

using namespace cora;
using namespace cora::dynamics;
using test::check;
using test::close;
using test::raises;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// The small scenario as a CommonOcean file with a shallow.
std::string aux_text() {
    std::string text =
        road_test::replaced(road_test::scenario_text(), "commonRoad commonRoadVersion=\"2020a\"",
                            "commonOcean commonOceanVersion=\"2022a\"");
    text = road_test::replaced(text, "</commonRoad>",
                               "<shallow><shape><rectangle><length>2</length><width>2</width>"
                               "</rectangle></shape></shallow></commonOcean>");
    return road_test::replaced(text, "lanelet", "waterway");
}

/// Waterways and shallows, no road boundary.
void aux_values() {
    const Scenario s = commonocean2cora(road_test::scenario_file("cora_ocean.xml", aux_text()));
    check(s.static_obstacles.size() == 2 && s.dynamic_obstacles.size() == 5, "obstacles");
    check(s.lanes.size() == 2 && close(s.lanes[0].volume(), 40.0), "waterways");
    check(s.shallows.size() == 1 && close(s.shallows[0].volume(), 4.0), "shallows");
    check(s.goals.size() == 2 && close(s.goals[0].set->volume(), 40.0), "goal in a waterway");
}

/// A version that is not read, and random shallows.
void aux_edges() {
    Rng rng(71);
    for (int run = 0; run < 5; ++run) {
        const std::string side = std::to_string(rng.uniform(1.0, 9.0));
        const std::string text = road_test::replaced(aux_text(), "<length>2</length><width>2",
                                                     "<length>" + side + "</length><width>2");
        const Scenario s = commonocean2cora(road_test::scenario_file("cora_sea.xml", text));
        check(close(s.shallows[0].volume(), 2.0 * std::stod(side), 1e-9), "area");
    }
    const std::string old = road_test::scenario_file(
        "cora_sea_old.xml", road_test::replaced(aux_text(), "2022a", "2021a"));
    check(raises([&] { commonocean2cora(old); }, Error::not_supported), "version");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &) { aux_values(); });
    aux_edges();
    // the same with the checks off
    ChecksScope off(false);
    aux_values();
    return test::finish("road commonocean2cora");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
