#pragma once

//
// This file is distributed under the MIT License. See LICENSE.md for details.
//

#include <map>
#include <utility>

#include "llvm/ADT/SmallSet.h"

#include "revng/ADT/ConstantRangeSet.h"
#include "revng/MFP/Graph.h"
#include "revng/MFP/MFP.h"
#include "revng/ValueMaterializer/ControlFlowEdgesGraph.h"
#include "revng/ValueMaterializer/DataFlowRangeAnalysis.h"

namespace llvm {
class Instruction;
class LazyValueInfo;
class DominatorTree;
} // namespace llvm

class DataFlowGraph;

/// For each instruction tracked by AVI, the instructions whose constraints are
/// considered for it: the instruction itself and, if ZeroExtendConstraints is
/// set, its truncations and their zero extensions.
///
/// Collecting them visits all the users of the instruction, and in a large
/// function some instructions have a number of users proportional to the size
/// of the function. Since the same instructions are tracked by many AVI runs on
/// the same function, they are collected the first time they are needed and
/// shared among all the runs using this object.
///
/// The results stay valid as long as no truncation or zero extension is added
/// to or removed from the users of an instruction already requested.
class ConstraintCandidatesCache {
public:
  using CandidatesSet = llvm::SmallSet<llvm::Instruction *, 4>;

private:
  using Key = std::pair<llvm::Instruction *, bool>;

private:
  std::map<Key, CandidatesSet> Cache;

public:
  /// \return the candidates for \p I, valid as long as this object
  const CandidatesSet &get(llvm::Instruction *I, bool ZeroExtendConstraints);
};

class AdvancedValueInfoMFI {
public:
  using LatticeElement = std::map<llvm::Instruction *, ConstantRangeSet>;
  using GraphType = const ControlFlowEdgesGraph *;
  using Label = const ControlFlowEdgesGraph::Node *;
  using ResultsMap = std::map<Label, mfp::MFPResult<LatticeElement>>;
  using InstructionsSet = llvm::SmallPtrSetImpl<llvm::Instruction *>;
  using ExtraStateType = mfp::NoExtraState;

private:
  using CandidatesSet = ConstraintCandidatesCache::CandidatesSet;

private:
  llvm::LazyValueInfo &LVI;
  DataFlowRangeAnalysis &DFRA;
  const llvm::DominatorTree &DT;
  llvm::Instruction *Context;
  llvm::SmallPtrSetImpl<llvm::Instruction *> &Instructions;
  bool ZeroExtendConstraints = false;

  /// The candidates of each instruction in Instructions, taken from a
  /// ConstraintCandidatesCache in the constructor, since they do not depend on
  /// the node the transfer function is applied to
  std::map<llvm::Instruction *, const CandidatesSet *> Candidates;

public:
  AdvancedValueInfoMFI(llvm::LazyValueInfo &LVI,
                       DataFlowRangeAnalysis &DFRA,
                       const llvm::DominatorTree &DT,
                       llvm::Instruction *Context,
                       InstructionsSet &Instructions,
                       ConstraintCandidatesCache &CandidatesCache,
                       bool ZeroExtendConstraints);

public:
  LatticeElement combineValues(const LatticeElement &LHS,
                               const LatticeElement &RHS) const;

  bool isLessOrEqual(const LatticeElement &LHS,
                     const LatticeElement &RHS) const;

  LatticeElement applyTransferFunction(Label L,
                                       const LatticeElement &E,
                                       mfp::NoExtraState &) const;

public:
  static void dump(GraphType CFEG, const ResultsMap &AllResults);
};

static_assert(mfp::MonotoneFrameworkInstance<AdvancedValueInfoMFI>);

/// \p DFG the data flow graph containing the instructions we're interested in.
/// \p Context the position in the function for the current query.
std::tuple<
  std::map<llvm::Instruction *, ConstantRangeSet>,
  ControlFlowEdgesGraph,
  std::map<const ForwardNode<ControlFlowEdgesNode> *,
           mfp::MFPResult<std::map<llvm::Instruction *, ConstantRangeSet>>>>
runAVI(const DataFlowGraph &DFG,
       llvm::Instruction *Context,
       const llvm::DominatorTree &DT,
       llvm::LazyValueInfo &LVI,
       DataFlowRangeAnalysis &DFRA,
       ConstraintCandidatesCache &CandidatesCache,
       bool ZeroExtendConstraints);

template<>
void mfp::dump(llvm::raw_ostream &Stream,
               unsigned Indent,
               const std::map<llvm::Instruction *, ConstantRangeSet> &Element);

template<>
void mfp::dumpLabel(llvm::raw_ostream &Stream,
                    const ControlFlowEdgesGraph::Node *const &Label);
