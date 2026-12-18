//
// This file is distributed under the MIT License. See LICENSE.md for details.
//

#include <fstream>
#include <iostream>

#include "revng/Support/CommandLine.h"

namespace cl = llvm::cl;

cl::OptionCategory MainCategory("Options", "");

cl::opt<bool> ExpensiveChecks("expensive-checks",
                              cl::desc("Enable expensive consistency checks"),
                              cl::cat(MainCategory),
                              cl::init(false));
