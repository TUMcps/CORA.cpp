// test_settings_environment - CORACPP_CHECKS sets the default of the input checks
//
// The default is read once, at the first question: a process started with CORACPP_CHECKS set to 0,
// off, OFF or false asks with checks off, any other value (or none) with checks on. The test starts
// itself with each value and reads what the child says.

// Authors:       Claude Sonnet 5.5
// Written:       21-December-2026
// Last update:   21-December-2026
// Reviewed:      ---

// ----------------------------------------  BEGIN CODE  ---------------------------------------- //

#include "cora/global/settings.h"
#include "testing.h"

#include <array>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <stdio.h>
#include <string>

using test::check;

// ----------------------------------------  AUXILIARY  ----------------------------------------- //

namespace {

#ifndef _WIN32
/// What a child of this program answers when started with the environment `prefix`.
std::string aux_ask(const std::string &prefix, const char *self) {
    const std::string command = prefix + " '" + self + "' --checks";
    FILE *pipe = popen(command.c_str(), "r");
    std::array<char, 16> buffer{};
    std::string answer;
    while (pipe && fgets(buffer.data(), static_cast<int>(buffer.size()), pipe)) {
        answer += buffer.data();
    }
    if (pipe) {
        pclose(pipe);
    }
    return answer;
}
#endif

} // namespace


// ===========================================  MAIN  =========================================== //

int main(int argc, char **argv) {
    // the child: says whether the checks are on
    if (argc > 1 && std::strcmp(argv[1], "--checks") == 0) {
        std::cout << (cora::checks_enabled() ? "on" : "off");
        return 0;
    }
#ifndef _WIN32
    // the parent: each value of the variable, and none
    for (const char *off : {"0", "off", "OFF", "false"}) {
        check(aux_ask(std::string("CORACPP_CHECKS=") + off, argv[0]) == "off",
              std::string("CORACPP_CHECKS=") + off + ": the checks are off");
    }
    for (const char *on : {"1", "on", "true", "yes"}) {
        check(aux_ask(std::string("CORACPP_CHECKS=") + on, argv[0]) == "on",
              std::string("CORACPP_CHECKS=") + on + ": the checks are on");
    }
    check(aux_ask("env -u CORACPP_CHECKS", argv[0]) == "on", "no variable: the checks are on");
#endif
    return test::finish("settings environment");
}

// ---------------------------------------  END OF CODE  ---------------------------------------- //
