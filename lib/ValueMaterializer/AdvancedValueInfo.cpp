//
// This file is distributed under the MIT License. See LICENSE.md for details.
//

#include <algorithm>
#include <bitset>
#include <cmath>
#include <compare>
#include <iterator>
#include <memory>
#include <optional>
#include <variant>

#include "llvm/ADT/GraphTraits.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/LazyValueInfo.h"
#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/CFG.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/InstrTypes.h"
#include "llvm/IR/Instruction.h"
#include "llvm/IR/Instructions.h"
#include "llvm/Support/GraphWriter.h"

#include "revng/ADT/ConstantRangeSet.h"
#include "revng/ADT/Queue.h"
#include "revng/MFP/DOTGraphTraits.h"
#include "revng/MFP/Graph.h"
#include "revng/MFP/MFP.h"
#include "revng/Support/GraphAlgorithms.h"
#include "revng/Support/IRHelpers.h"
#include "revng/Support/Statistics.h"
#include "revng/ValueMaterializer/AdvancedValueInfo.h"
#include "revng/ValueMaterializer/DataFlowGraph.h"
#include "revng/ValueMaterializer/DataFlowRangeAnalysis.h"
#include "revng/ValueMaterializer/Helpers.h"

using namespace llvm;
using std::map;

static Logger AVILogger("avi");

inline RunningStatistics AVICFEGSizeStatitistics("avi-cfeg-size");

/// Values of the selector that reach Destination. Unlike LVI's single
/// ConstantRange, retain holes between cases sharing a successor.
static ConstantRangeSet switchEdgeRange(const SwitchInst &Switch,
                                        const BasicBlock *Destination) {
  bool IsDefault = Switch.getDefaultDest() == Destination;
  APIntVector Values;
  for (auto Case : Switch.cases()) {
    bool Matches = Case.getCaseSuccessor() == Destination;
    // The default edge excludes only cases going elsewhere. Explicit cases
    // sharing its successor must remain included.
    if (Matches != IsDefault)
      Values.push_back(Case.getCaseValue()->getValue());
  }

  unsigned Width = Switch.getCondition()->getType()->getIntegerBitWidth();
  auto Cases = ConstantRangeSet::fromValues(Width, std::move(Values));
  return IsDefault ? ~Cases : Cases;
}

AdvancedValueInfoMFI::LatticeElement
AdvancedValueInfoMFI::combineValues(const LatticeElement &LHS,
                                    const LatticeElement &RHS) const {
  LatticeElement Result = LHS;

  for (auto &[Key, Value] : RHS) {
    auto &ResultEntry = Result[Key];
    ResultEntry = ResultEntry.unionWith(Value);
  }

  return Result;
}

bool AdvancedValueInfoMFI::isLessOrEqual(const LatticeElement &LHS,
                                         const LatticeElement &RHS) const {
  for (const auto &[LeftEntry, RightEntry] : zipmap_range(LHS, RHS)) {
    if (LeftEntry != nullptr and RightEntry != nullptr) {
      if (not RightEntry->second.contains(LeftEntry->second)) {
        return false;
      } else {
        // All good
      }
    } else if (LeftEntry == nullptr) {
      // All good
    } else if (RightEntry == nullptr) {
      // An element is present only in the LHS
      return false;
    }
  }

  return true;
}

AdvancedValueInfoMFI::LatticeElement
AdvancedValueInfoMFI::applyTransferFunction(Label L,
                                            const LatticeElement &E,
                                            mfp::NoExtraState &) const {
  revng_log(AVILogger, "   " << L->toString());
  LoggerIndent Indent(AVILogger);

  LatticeElement Result = E;

  for (Value *V : Values) {
    if (AVILogger.isEnabled()) {
      AVILogger << "Considering constraints on " << getName(V);
      if (L->Destination != nullptr) {
        AVILogger << " on " << getName(L->Source) << " -> "
                  << getName(L->Destination);
      } else {
        AVILogger << " in " << getName(L->Source);
      }
      AVILogger << DoLog;
    }

    LoggerIndent Indent(AVILogger);
    auto *ValueInstruction = dyn_cast<Instruction>(V);
    revng_assert(ValueInstruction != nullptr or isa<Argument>(V));
    if (ValueInstruction != nullptr
        and ValueInstruction->getParent() != L->Source
        and not DT.dominates(ValueInstruction, L->Source)) {
      revng_log(AVILogger,
                "Skipping " << getName(V) << ": not dominated by "
                            << getName(L->Source));
      continue;
    }

    ConstantRangeSet Range(V->getType()->getIntegerBitWidth(), true);
    if (L->Destination != nullptr) {
      // TODO: extend DataFlowRangeAnalysis so we no longer need to rely on
      //       LVI too.
      Range = LVI.getConstantRangeOnEdge(V, L->Source, L->Destination, Context);

      // LVI already handles switch edges, but its single ConstantRange loses
      // holes between case groups. Refine it here; moving this precision into
      // LVI would require a disjoint-range representation and query interface.
      if (auto *Switch = dyn_cast<SwitchInst>(L->Source->getTerminator())) {
        if (Switch->getCondition() == V)
          Range = Range & switchEdgeRange(*Switch, L->Destination);
      }

      auto *Branch = dyn_cast<BranchInst>(L->Source->getTerminator());
      if (Branch != nullptr and Branch->isConditional()) {
        BasicBlock *TrueBranch = Branch->getSuccessor(0);
        BasicBlock *FalseBranch = Branch->getSuccessor(1);
        if (TrueBranch != FalseBranch) {
          if (auto MaybeRange = DFRA.visit(*Branch->getCondition(), *V)) {
            if (TrueBranch == L->Destination) {
              Range = Range & *MaybeRange;
            } else if (FalseBranch == L->Destination) {
              Range = Range & ~*MaybeRange;
            }
          }
        }
      }
    } else {
      Range = LVI.getConstantRange(V, L->Source->getTerminator());
    }

    if (AVILogger.isEnabled()) {
      AVILogger << "Range for " << getName(V) << ": ";
      Range.dump(AVILogger);
      AVILogger << DoLog;
    }

    auto It = Result.find(V);
    if (It != Result.end())
      It->second = It->second.intersectWith(Range);
    else
      Result[V] = Range;
  }

  return Result;
}

void AdvancedValueInfoMFI::dump(GraphType CFEG, const ResultsMap &AllResults) {
  mfp::Graph<AdvancedValueInfoMFI> MFPGraph(CFEG, AllResults);
  llvm::WriteGraph(&MFPGraph, "cfeg");
}

/// \p DFG the data flow graph containing the values we're interested
/// in. \p Context the position in the function for the current query.
std::tuple<std::map<llvm::Value *, ConstantRangeSet>,
           ControlFlowEdgesGraph,
           map<const ForwardNode<ControlFlowEdgesNode> *,
               mfp::MFPResult<map<llvm::Value *, ConstantRangeSet>>>>
runAVI(const DataFlowGraph &DFG,
       llvm::Instruction *Context,
       const llvm::DominatorTree &DT,
       llvm::LazyValueInfo &LVI,
       DataFlowRangeAnalysis &DFRA) {
  using namespace llvm;

  //
  // Identify the integer values to track in the DFG
  //

  SmallPtrSet<BasicBlock *, 4> Whitelist;

  BasicBlock *ContextBB = Context->getParent();
  SmallPtrSet<llvm::Value *, 8> Targets;

  // Identify integer instructions and arguments in the DFG
  for (const DataFlowGraph::Node *Node : post_order(&DFG)) {
    Value *V = Node->Value;

    // LVI can only work on integer types
    if (not V->getType()->isIntegerTy() or isa<Constant>(V))
      continue;

    revng_assert(isa<Instruction>(V) or isa<Argument>(V));
    Targets.insert(V);
  }

  if (Targets.size() == 0) {
    return { std::map<llvm::Value *, ConstantRangeSet>{},
             ControlFlowEdgesGraph(),
             map<const ForwardNode<ControlFlowEdgesNode> *,
                 mfp::MFPResult<map<llvm::Value *, ConstantRangeSet>>>{} };
  }

  //
  // Collect nodes from which we should start the exploration
  //
  SmallPtrSet<BasicBlock *, 4> DFGEntryPoints;

  // Arguments are available from entry; instructions from their own blocks.
  SmallVector<BasicBlock *> InstructionBlocks;
  for (Value *V : Targets) {
    if (auto *I = dyn_cast<Instruction>(V)) {
      InstructionBlocks.push_back(I->getParent());
    } else {
      revng_assert(isa<Argument>(V));
      InstructionBlocks.push_back(&Context->getFunction()->getEntryBlock());
    }
  }

  // Ensure we start from nodes dominating others
  llvm::sort(InstructionBlocks, [&DT](BasicBlock *LHS, BasicBlock *RHS) {
    if (LHS == RHS)
      return false;
    else if (DT.dominates(LHS, RHS))
      return true;
    else if (DT.dominates(RHS, LHS))
      return false;
    else
      return LHS < RHS;
  });

  SmallPtrSet<BasicBlock *, 16> NodeSet;
  for (BasicBlock *BB : InstructionBlocks) {

    // Is the block of the current instruction already whitelisted?
    if (NodeSet.contains(BB))
      continue;

    DFGEntryPoints.insert(BB);

    // Taint all the nodes to go from ContextBB to LimitedStartBB
    auto Nodes = nodesBetweenReverse(ContextBB, BB);

    NodeSet.insert(Nodes.begin(), Nodes.end());
  }

  NodeSet.insert(ContextBB);

  //
  // Create the subgraph of the CFG containing Whitelist
  //
  auto CFEG = ControlFlowEdgesGraph::fromNodeSet(NodeSet);
  ControlFlowEdgesGraph::InstructionSet Interesting;
  for (Value *V : Targets) {
    if (auto *I = dyn_cast<Instruction>(V))
      Interesting.insert(I);
    else
      revng_assert(isa<Argument>(V));
  }
  CFEG.setInterestingInstructions(Interesting);

  revng_log(ValueMaterializerLogger,
            "The CFG subset we're interested in has " << CFEG.size()
                                                      << " nodes");
  AVICFEGSizeStatitistics.push(CFEG.size());

  //
  // Run the MFP
  //

  // Identify initial nodes for the monotone framework
  std::vector<const ControlFlowEdgesGraph::Node *> InitialNodes;
  for (BasicBlock *Entry : DFGEntryPoints)
    InitialNodes.push_back(CFEG.at(Entry));

  revng_assert(InitialNodes.size() > 0);

  // Run MFP
  AdvancedValueInfoMFI AVIMFI(LVI, DFRA, DT, Context, Targets);

  AdvancedValueInfoMFI::LatticeElement ExtremalValue;
  for (Value *V : Targets)
    ExtremalValue[V] = ConstantRangeSet(V->getType()->getIntegerBitWidth(),
                                        true);

  mfp::MFPConfiguration<AdvancedValueInfoMFI> Configuration{
    .Instance = &AVIMFI,
    .Flow = &CFEG,
    .ExtremalValue = &ExtremalValue,
    .ExtremalLabels = &InitialNodes,
    .EntryLabels = &InitialNodes,
    .Logger = &AVILogger
  };

  auto GetMaximalFixedPoint = mfp::getMaximalFixedPoint<AdvancedValueInfoMFI>;
  auto AllResults = GetMaximalFixedPoint(Configuration);

  if (AVILogger.isEnabled()) {
    AVILogger << "Dumping MFP results:" << DoLog;
    LoggerIndent Indent(AVILogger);
    for (const auto &[Node, AnalysisResults] : AllResults) {
      AVILogger << Node->toString() << ":\n";
      AVILogger << "  Initial value:\n";
      mfp::dump(*AVILogger.getAsLLVMStream().get(), 2, AnalysisResults.InValue);
      AVILogger << "  Final value:\n";
      mfp::dump(*AVILogger.getAsLLVMStream().get(),
                2,
                AnalysisResults.OutValue);
    }
    AVILogger << DoLog;
  }

  auto &ResultsOnTarget = AllResults.at(CFEG.at(ContextBB)).OutValue;

  return { ResultsOnTarget, std::move(CFEG), std::move(AllResults) };
}

template<>
void mfp::dump(llvm::raw_ostream &Stream,
               unsigned Indent,
               const std::map<llvm::Value *, ConstantRangeSet> &Element) {
  for (const auto &[I, Range] : Element) {
    for (unsigned I = 0; I < Indent; ++I)
      Stream << "  ";
    Stream << getName(I) << ": ";
    Range.dump(Stream, aviFormatter);
    Stream << "\n";
  }
}

template<>
void mfp::dumpLabel(llvm::raw_ostream &Stream,
                    const ControlFlowEdgesGraph::Node *const &Label) {
  Stream << Label->toString();
}
