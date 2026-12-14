// test_neur_net_contr_sys_display - the block and the JSON of a neural-network control system

// Authors:       Claude Opus 5.5
// Written:       14-December-2026
// Last update:   ---
// Reviewed:      ---

// CORA authors: Tobias Ladner
// CORA: contDynamics/@neurNetContrSys/display.m

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/dynamics/dynamics/dynamics.h"
#include "cora/dynamics/neur_net_contr_sys/neur_net_contr_sys.h"
#include "cora/global/display.h"
#include "cora/global/error.h"
#include "cora/global/settings.h"
#include "cora/global/terminal.h"
#include "dynamics/neur_net_contr_sys/neur_net_contr_sys_fixture.h"
#include "testing.h"

#include <sstream>
#include <string>

using namespace cora;
using namespace cora::dynamics;
using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

/// No colour, Unicode borders.
const terminal::Style kPlain{0, true, false};

/// The plant as its own block inside, the network, the control period; JSON has all three; the
/// plant's functions have no code.
void the_plant_the_network_and_the_period(const std::string &b) {
    const NeurNetContrSys sys(fixture::plant(), fixture::network(), 0.05);
    const std::string text = display(sys.record(), kPlain);
    check(text.starts_with("NeurNetContrSys (2 states, 1 input, 2 outputs):\n"
                           "│ plant  NonlinearSys (2 states, 2 inputs, 2 outputs)\n"),
          b + ": the header and the plant: " + text);
    check(text.find("│ nn     ") != std::string::npos && text.ends_with("╰ dt     0.05"),
          b + ": the network and the period: " + text);
    const std::string json = to_json(sys);
    check(json.find("\"plant\":{\"kind\":\"object\",\"type\":\"NonlinearSys\"") !=
                  std::string::npos &&
              json.find("\"dt\":0.05") != std::string::npos,
          b + ": the JSON: " + json);
    check(test::raises([&] { (void)print(sys, Format::python); }, Error::not_supported),
          b + ": no code");
    // the stream; the same with the checks off
    std::ostringstream out;
    out << static_cast<const Dynamics &>(sys);
    check(out.str() == text, b + ": the stream");
    const std::string on = sys.display();
    ChecksScope off(false);
    check(sys.display() == on, b + ": the same with the checks off");
}

} // namespace


// ===========================================  MAIN  =========================================== //

int main() {
    test::for_each_backend([](const std::string &b) { the_plant_the_network_and_the_period(b); });
    return test::finish("neur_net_contr_sys display");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
