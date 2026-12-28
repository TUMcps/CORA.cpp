// commonocean2cora - a CommonOcean XML file as obstacles, waterways, shallows and a problem
//
// Obstacles are read as in commonroad2cora. A waterway is the area between its bounds; a goal
// refers to waterways.
//
// Syntax:
//           Scenario s = commonocean2cora(file);
//
// Inputs:
//           file - a CommonOcean file of version 2022a, any string
//
// Outputs:
//           s - the scenario; its lanes are the waterways
//
// See also: cora/dynamics/road/scenario.h

// Authors:       Claude Sonnet 5.6
// Written:       28-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Niklas Kochdumper, Matthias Althoff
// CORA: converter/commonocean2cora/commonocean2cora.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/road/scenario.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/sets/polygon/polygon.h"
#include "dynamics/road/private/priv_scenario.h"
#include "global/private/priv_xml.h"

#include <string>
#include <utility>
#include <vector>

namespace cora::dynamics {

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// Raises for a version that is not read.
void aux_check_version(const XmlNode &root) {
    const std::string &version = root.at("commonOceanVersion");
    if (version != "2022a") {
        CORA_FAIL(Error::not_supported,
                  "CommonOcean version '" + version + "' is not read: only 2022a");
    }
}

/// The moving obstacles, then those at rest.
void aux_obstacles(const XmlNode &root, Scenario &scenario) {
    for (const XmlNode *obstacle : priv_all(root, "dynamicObstacle")) {
        priv_dynamic(*obstacle, scenario);
    }
    for (const XmlNode *obstacle : priv_all(root, "staticObstacle")) {
        priv_static(*obstacle, scenario);
    }
}

/// The shallows, one polygon per region.
void aux_shallows(const XmlNode &root, Scenario &scenario) {
    for (const XmlNode *shallow : priv_all(root, "shallow")) {
        const sets::Polygon area(priv_shape(priv_first(*shallow, {"shape"})));
        for (sets::Polygon &region : area.get_regions()) {
            scenario.shallows.push_back(std::move(region));
        }
    }
}

} // namespace


// ===========================================  MAIN  =========================================== //

Scenario commonocean2cora(const std::string &file) {
    // check inputs
    InputChecks checks;

    // 1. the file and its version
    Scenario scenario;
    const XmlNode root = priv_scenario_root(file, "commonOcean", scenario);
    aux_check_version(root);
    // 2. the obstacles
    aux_obstacles(root, scenario);
    // 3. the waterways and shallows
    const std::vector<Lane> waterways = priv_lanes(root, "waterway", scenario);
    aux_shallows(root, scenario);
    // 4. the planning problem and the information
    priv_planning(root, waterways, "waterway", scenario);
    priv_information(root, scenario);
    return scenario;
}

} // namespace cora::dynamics

// ---------------------------------------  END OF CODE  ---------------------------------------- //
