#pragma once

//
// This file is distributed under the MIT License. See LICENSE.md for details.
//

#include "llvm/Support/Progress.h"

#include "revng/Support/Error.h"

namespace revng::pypeline::helpers::python {

class Task : public llvm::Task {
public:
  Task(std::optional<int64_t> Steps, const std::string &Name) :
    llvm::Task(Steps, Name) {}

  static llvm::Error
  create(Task *Self, std::optional<int64_t> Steps, const std::string &Name) {
    if (Steps and *Steps < 0)
      return revng::createError("total_steps must be nonnegative");
    new (Self) Task(Steps, Name);
    return llvm::Error::success();
  };

  llvm::Error advance(const std::string &Name, bool SingleSubtask) {
    if (completed())
      return revng::createError("Cannot advance a completed task");
    if (totalSteps() and stepIndex() + 1 >= *totalSteps())
      return revng::createError("Task has no remaining steps");
    llvm::Task::advance(Name, SingleSubtask);
    return llvm::Error::success();
  }
};

} // namespace revng::pypeline::helpers::python
