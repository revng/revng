//
// This file is distributed under the MIT License. See LICENSE.md for details.
//

// Without this Pass the devirtualization process effectively handles indirect
// jumps, particularly those arising from C's switch statement. However, the
// output is too low-level, especially when switch statements involve jump
// tables. This results in emitted memory accesses instead of clear switch
// statements based on variable values. For instance, rather than a readable
// switch statement reflecting _argument_rdi values, the code directly accesses
// the jump table's entries. To address this readability issue, we propose
// introducing the SimplifySwtichPass. This pass should refine the output of
// switch statements by re-running the devirtualization process and adjusting
// them to a more human-readable format. This enhancement is crucial for
// improving code comprehension.

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/Triple.h"
#include "llvm/Analysis/AssumptionCache.h"
#include "llvm/Analysis/LazyValueInfo.h"
#include "llvm/Analysis/TargetLibraryInfo.h"
#include "llvm/IR/CFG.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/GenericDomTreeConstruction.h"

#include "revng/Canonicalize/SimplifySwitch.h"
#include "revng/Model/Architecture.h"
#include "revng/Model/IRHelpers.h"
#include "revng/Pipebox/Helpers.h"
#include "revng/Support/IRHelpers.h"
#include "revng/ValueMaterializer/DataFlowRangeAnalysis.h"
#include "revng/ValueMaterializer/ValueMaterializer.h"

using namespace llvm;

static Logger Log("switch-opt");

class RawBinaryMemoryOracle final : public MemoryOracle {
private:
  RawBinaryView &BinaryView;
  model::Architecture::Values Architecture = model::Architecture::Invalid;

public:
  RawBinaryMemoryOracle(RawBinaryView &BinaryView,
                        model::Architecture::Values Architecture) :
    BinaryView(BinaryView), Architecture(Architecture) {}

  MaterializedValue load(uint64_t LoadAddress, unsigned LoadSize) final {
    auto Address = MetaAddress::fromGeneric(Architecture, LoadAddress);
    return BinaryView
      .loadConstant(Address,
                    LoadSize,
                    model::Architecture::isLittleEndian(Architecture));
  }
};

static BasicBlock *getBlockFor(SwitchInst *Switch, Constant *C) {
  for (const auto &I : Switch->cases()) {
    const ConstantInt *CaseValue = I.getCaseValue();
    if (CaseValue == C)
      return I.getCaseSuccessor();
  }

  return nullptr;
}

static const DataFlowGraph::Node *findStartNode(DataFlowGraph &DFG) {
  using Node = DataFlowGraph::Node;
  DominatorTreeBase<Node, false> DFGDT;
  DFGDT.recalculate(DFG);

  // DFG edges go from a result to its operands. The nearest common dominator
  // of all varying inputs is the earliest expression that captures them all.
  // PHIs/selects introduce a choice of their own: binding x in
  // `table[flag ? 1 : x]` still leaves two targets, so bind the select instead.
  const Node *Result = nullptr;
  SmallPtrSet<const Node *, 16> Visited;
  SmallVector<const Node *, 16> Worklist{ DFG.getEntryNode() };
  while (not Worklist.empty()) {
    const Node *N = Worklist.pop_back_val();
    if (not Visited.insert(N).second or isa<ConstantInt>(N->Value))
      continue;

    if (N->UseOracle or isPhiLike(N->Value)) {
      if (Result == nullptr)
        Result = N;
      else
        while (not DFGDT.dominates(Result, N))
          Result = DFGDT.getNode(Result)->getIDom()->getBlock();
    }

    // Materialization stops at an oracle node; inputs below it do not affect
    // how the rest of the graph is evaluated.
    if (not N->UseOracle)
      for (const Node *Operand : N->successors())
        Worklist.push_back(Operand);
  }

  // Selecting the original condition would leave the switch unchanged.
  if (Result == nullptr or Result == DFG.getEntryNode()
      or not Result->Value->getType()->isIntegerTy())
    return nullptr;

  return Result;
}

static bool handleSwitch(SwitchInst *Switch,
                         LazyValueInfo &LVI,
                         DataFlowRangeAnalysis &DFRA,
                         DominatorTree &DT,
                         RawBinaryMemoryOracle &MO) {
  // Skip empty switches.
  if (Switch->getNumCases() == 0)
    return false;

  Value *Condition = Switch->getCondition();
  DataFlowGraph::Limits Limits(1000 /*MaxPhiLike*/, 1 /*MaxLoad*/);

  auto AVIOracle = Oracle::AdvancedValueInfo;
  ::ValueMaterializer Results = ::ValueMaterializer::getValuesFor(Switch,
                                                                  Condition,
                                                                  MO,
                                                                  LVI,
                                                                  DFRA,
                                                                  DT,
                                                                  Limits,
                                                                  AVIOracle);
  // We can not do too much without any values materialized.
  if (not Results.values())
    return false;

  // The number of values materialized should match the number of cases in
  // the switch.
  if (Results.values()->size() != Switch->getNumCases()) {
    revng_log(Log, "Unexpected number of values found!");
    return false;
  }

  DataFlowGraph &DFG = Results.dataFlowGraph();
  // Select an expression that captures every varying input and choice.
  const BidirectionalNode<DataFlowNode> *StartNode = findStartNode(DFG);
  if (!StartNode) {
    revng_log(Log, "Have not found a proper start node!");
    return false;
  }

  if (auto *I = dyn_cast<Instruction>(StartNode->Value))
    if (not DT.dominates(I, Switch))
      return false;

  // A composed selector can have holes in its range. Enumerate its actual
  // materialized values rather than the enclosing oracle interval.
  auto Inputs = DFG.materialize(StartNode, MO);
  if (not Inputs or Inputs->empty())
    return false;

  // Order the cases by the value each one matches, for determinism
  std::map<ConstantInt *, BasicBlock *, ConstantIntLess> NewLabels;
  SmallPtrSet<Constant *, 8> CoveredCases;
  for (const MaterializedValue &Input : *Inputs) {
    if (Input.hasSymbol() or Input.isMutable())
      return false;
    const APInt &Value = Input.value();
    std::optional<MaterializedValue>
      OldValue = DFG.bindAndMaterialize(DFG.getEntryNode(),
                                        StartNode,
                                        MO,
                                        Value);
    if (not OldValue or OldValue->hasSymbol() or OldValue->isMutable()) {
      revng_log(Log,
                "Have not found materialized value for "
                  << Value.getZExtValue());
      return false;
    }
    Constant *ConstantForOld = toLLVMConstant(Switch->getContext(),
                                              (*OldValue).value());
    Constant *ConstantForTheValue = toLLVMConstant(Switch->getContext(), Value);

    BasicBlock *BlockForValue = getBlockFor(Switch, ConstantForOld);

    if (not BlockForValue) {
      revng_log(Log,
                "Have not found case/BB for "
                  << ConstantForOld->getUniqueInteger().getZExtValue());
      return false;
    }
    NewLabels[cast<ConstantInt>(ConstantForTheValue)] = BlockForValue;
    CoveredCases.insert(ConstantForOld);
  }

  // Multiple inputs may reach the same target, for example table[x >> 1].
  // Require coverage of the original targets, not a one-to-one mapping.
  if (Switch->getNumCases() != CoveredCases.size())
    return false;

  // Recreate the new switch.
  auto *NewSwitch = SwitchInst::Create(StartNode->Value,
                                       Switch->getDefaultDest(),
                                       NewLabels.size(),
                                       Switch);

  for (auto &NewLabel : NewLabels)
    NewSwitch->addCase(NewLabel.first, NewLabel.second);

  // PHIs have one incoming entry per edge, even when several switch labels
  // share a successor. Coverage preserves every old edge; duplicate its value
  // for each additional input label reaching that successor.
  SmallDenseMap<BasicBlock *, unsigned, 8> AdditionalEdges;
  for (BasicBlock *Successor : successors(NewSwitch))
    ++AdditionalEdges[Successor];
  for (BasicBlock *Successor : successors(Switch)) {
    revng_assert(AdditionalEdges[Successor] > 0);
    --AdditionalEdges[Successor];
  }
  for (auto [Successor, Count] : AdditionalEdges) {
    for (PHINode &Phi : Successor->phis()) {
      Value *Incoming = Phi.getIncomingValueForBlock(Switch->getParent());
      for (unsigned Index = 0; Index < Count; ++Index)
        Phi.addIncoming(Incoming, Switch->getParent());
    }
  }

  NewSwitch->setDebugLoc(Switch->getDebugLoc());
  Switch->replaceAllUsesWith(NewSwitch);

  return true;
}

namespace revng::pypeline::piperuns {

SimplifySwitch::SimplifySwitch(const class Model &Model,
                               llvm::StringRef Config,
                               llvm::StringRef DynamicConfig,
                               const BinariesContainer &BinariesContainer,
                               LLVMFunctionContainer &ModuleContainer) :
  ModuleContainer(ModuleContainer),
  Binary(*Model.get().get()),
  BinaryView(makeBinaryView(Model, BinariesContainer)) {
}

void SimplifySwitch::runOnFunction(const model::Function &ModelFunction) {
  MetaAddress Entry = ModelFunction.Entry();
  llvm::Module &M = ModuleContainer.getModule(ObjectID(Entry));
  llvm::Function &Function = getUniqueIsolatedFunction(M, Entry);

  // LazyValueInfo is usually handed out by an analysis pass, but the things it
  // needs are few and cheap enough to build here, which saves us from running
  // a pass manager just for this.
  TargetLibraryInfoImpl TLIImpl(Triple(M.getTargetTriple()));
  TargetLibraryInfo TLI(TLIImpl, &Function);
  AssumptionCache AC(Function);
  LazyValueInfo LVI(&AC, &M.getDataLayout(), &TLI);

  DominatorTree DT(Function);
  DataFlowRangeAnalysis DFRA(M);
  RawBinaryMemoryOracle MO(BinaryView, Binary.Architecture());

  for (BasicBlock &BB : Function) {
    for (Instruction &I : make_early_inc_range(BB)) {
      SwitchInst *Switch = dyn_cast<SwitchInst>(&I);
      if (not Switch)
        continue;

      if (handleSwitch(Switch, LVI, DFRA, DT, MO)) {
        Switch->eraseFromParent();
        LVI.clear(&M);
      }
    }
  }
}

} // namespace revng::pypeline::piperuns
