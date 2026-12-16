#pragma once
// --load: execute graphs trained in Python against a reference table.
//
// Bit graphs are checked against the task truth table, concept graphs against a
// deduction table rebuilt here, word graphs against the row generator.

#include "json.h"
#include "options.h"

#include <vector>

int runLoadMode(const Options& opt);
