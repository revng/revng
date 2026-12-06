#pragma once

//
// This file is distributed under the MIT License. See LICENSE.md for details.
//

#include <iosfwd>

#include "llvm/Support/CommandLine.h"

extern llvm::cl::OptionCategory MainCategory;

/// Enable additional verification independently of diagnostic logging.
extern llvm::cl::opt<bool> ExpensiveChecks;
