//
// This file is distributed under the MIT License. See LICENSE.md for details.
//

#include "llvm/IR/PatternMatch.h"
#include "llvm/Support/GenericDomTreeConstruction.h"

#include "revng/Support/Debug.h"
#include "revng/ValueMaterializer/ValueMaterializer.h"

void ValueMaterializer::run() {
  revng_log(ValueMaterializerLogger,
            "Evaluating " << getName(V) << " using " << getName(Context)
                          << " as context");
  LoggerIndent Indent(ValueMaterializerLogger);

  DataFlowGraph = DataFlowGraph::fromValue(V, TheLimits);

  revng_log(ValueMaterializerLogger,
            "The data-flow graph has " << DataFlowGraph.size() << " nodes");
  DFGSizeStatitistics.push(DataFlowGraph.size());

  //
  // Prepare the data-flow graph
  //

  // Drop all the SCCs: we want to have a DAG.
  // Note that dropping part of the data flow graph does not affect
  // correctness.
  DataFlowGraph.removeCycles();

  DataFlowGraph.enforceLimits(TheLimits);

  DataFlowGraph.purgeUnreachable();

  computeOracleConstraints();

  applyOracleResultsToDataFlowGraph();

  computeSizeLowerBound();

  electMaterializationStartingPoints();

  Values = DataFlowGraph.materialize(DataFlowGraph.getEntryNode(), MO);
}

void ValueMaterializer::computeOracleConstraints() {
  using namespace llvm;

  switch (Oracle) {
  case Oracle::None:
    break;

  case Oracle::LazyValueInfo:
    for (DataFlowGraph::Node *Node : DataFlowGraph.nodes()) {
      Value *V = Node->Value;
      if (not V->getType()->isIntegerTy() or isa<Constant>(V))
        continue;
      revng_assert(isa<Instruction>(V) or isa<Argument>(V));
      OracleConstraints[V] = LVI.getConstantRange(V, Context);
    }
    break;

  case Oracle::AdvancedValueInfo:
    std::tie(OracleConstraints,
             CFEG,
             MFIResults) = runAVI(DataFlowGraph, Context, DT, LVI, DFRA);
    break;

  default:
    revng_abort();
  }
}

constexpr unsigned MaxBitmaskPopulationForEnumeration = 16;

/// Refine an AND's range by enumerating the smaller of its known range and
/// all sub-masks. Keep the existing range if both would be too expensive.
static std::optional<ConstantRangeSet>
subMaskRange(const DataFlowGraph::Node &Node) {
  using namespace llvm;
  using namespace llvm::PatternMatch;

  const APInt *Mask = nullptr;
  if (not match(Node.Value, m_And(m_Value(), m_APInt(Mask))))
    return std::nullopt;

  // A low-bits mask has no gaps in its sub-masks, so LazyValueInfo's single
  // interval is already exact: nothing to refine.
  if (Mask->isMask())
    return std::nullopt;

  unsigned BitWidth = Mask->getBitWidth();
  unsigned Population = Mask->countPopulation();
  uint64_t Limit = uint64_t(1) << MaxBitmaskPopulationForEnumeration;
  bool CanEnumerateMask = BitWidth <= 64
                          and Population <= MaxBitmaskPopulationForEnumeration;
  if (Node.OracleRange.has_value()) {
    const ConstantRangeSet &Range = *Node.OracleRange;
    if (Range.size().ule(Limit)
        and (not CanEnumerateMask
             or Range.size().ult(uint64_t(1) << Population))) {
      // Use the existing input cost estimate, which also sees bounds through
      // intervening operations. For (X << 2) & -8 with X in [0, 8), evaluating
      // eight inputs is cheaper than scanning the result interval [0, 25).
      // Preserve that bounded source instead of starting at the masked value.
      if (Range.size().uge(Node.SizeLowerBound))
        return std::nullopt;

      // For example, (X & -4096) <= 20480 admits only six values, although
      // the mask itself has far too many sub-masks to enumerate.
      APIntVector Values;
      for (const APInt &Value : Range)
        if ((Value & ~*Mask).isZero())
          Values.push_back(Value);
      return ConstantRangeSet::fromValues(BitWidth, std::move(Values));
    }
  }

  if (not CanEnumerateMask)
    return std::nullopt;

  // Enumerate the sub-masks of Mask, from Mask itself down to zero, each as a
  // singleton set. The step `SubMask = (SubMask - 1) & MaskValue` walks to the
  // next-smaller sub-mask: the `- 1` borrows through the low zero bits, and the
  // `& MaskValue` drops the bits that are not part of Mask. For Mask == 0x1c
  // (0b11100) this visits, in order:
  //   0b11100 (28), 0b11000 (24), 0b10100 (20), 0b10000 (16),
  //   0b01100 (12), 0b01000  (8), 0b00100  (4), 0b00000  (0)
  // i.e. the 2^3 = 8 sub-masks {0, 4, 8, 12, 16, 20, 24, 28}.
  APIntVector Values;
  uint64_t MaskValue = Mask->getZExtValue();
  uint64_t SubMask = MaskValue;
  while (true) {
    Values.emplace_back(BitWidth, SubMask);

    if (SubMask == 0)
      break;

    SubMask = (SubMask - 1) & MaskValue;
  }

  return ConstantRangeSet::fromValues(BitWidth, std::move(Values));
}

void ValueMaterializer::applyOracleResultsToDataFlowGraph() {
  using namespace llvm;
  const DataLayout &DL = getModule(Context)->getDataLayout();

  for (DataFlowGraph::Node *Node : DataFlowGraph.nodes()) {
    auto *V = Node->Value;
    auto *CE = dyn_cast<ConstantExpr>(V);
    if (auto *C = dyn_cast<ConstantInt>(V)) {
      auto Lower = C->getValue();
      auto Upper = Lower + APInt(V->getType()->getIntegerBitWidth(), 1, false);
      Node->OracleRange = ConstantRange(Lower, Upper);
      revng_assert(Lower != Upper);
      revng_assert(Node->OracleRange->size() != 0);
    } else if (isa<ConstantPointerNull>(V) or isa<UndefValue>(V)) {
      // TODO: should we set a range of 0 for ConstantPointerNull
      unsigned BitWidth = 0;
      auto *ValueType = V->getType();
      if (isa<PointerType>(ValueType)) {
        BitWidth = DL.getPointerTypeSizeInBits(ValueType);
      } else if (isa<IntegerType>(ValueType)) {
        BitWidth = V->getType()->getIntegerBitWidth();
      } else {
        revng_abort();
      }
      Node->OracleRange = ConstantRange(BitWidth, false);
    } else if (isa<Instruction>(V) or isa<Argument>(V)) {
      // Query the oracle
      auto It = OracleConstraints.find(V);
      if (It != OracleConstraints.end())
        Node->OracleRange = It->second;
    } else if (CE != nullptr
               and (CE->getOpcode() == Instruction::IntToPtr
                    or CE->getOpcode() == Instruction::PtrToInt
                    or CE->getOpcode() == Instruction::Add)) {
      // Ignore
    } else if (isa<GlobalVariable>(V)) {
      // Ignore
    } else {
      V->dump();
      revng_abort("Unexpected value type");
    }
  }
}

void ValueMaterializer::computeSizeLowerBound() {
  using namespace llvm;

  // SizeLowerBound is the size of the range we expect *in absence of
  // collisions*. An example of collisions is when you have [0, 10) * 0. You'd
  // expect 10 elements, but you'll get only 1.

  for (DataFlowGraph::Node *Node : post_order(&DataFlowGraph)) {
    auto *V = Node->Value;

    unsigned Opcode = 0;
    if (auto *I = dyn_cast<Instruction>(V))
      Opcode = I->getOpcode();

    auto SuccessorsCount = Node->successorCount();

    Node->SizeLowerBound = DataFlowGraph::Node::MaxSizeLowerBound;

    if (SuccessorsCount) {
      // Is this an instruction whose SizeLowerBound should be the max of the
      // successors?
      // If not, we'll just set SizeLowerBound to 1.
      bool UseMaxOfSuccessors = (isPhiLike(V) or Opcode == Instruction::Add
                                 or Opcode == Instruction::Sub
                                 or Opcode == Instruction::Shl);
      if (UseMaxOfSuccessors) {
        // Use max of successors
        revng_assert(SuccessorsCount > 0);
        Node->SizeLowerBound = (*Node->successors().begin())->SizeLowerBound;
        for (auto *Successor : skip_front(Node->successors())) {
          if (Successor->SizeLowerBound > Node->SizeLowerBound)
            Node->SizeLowerBound = Successor->SizeLowerBound;
        }
      } else {
        // Compute the proudct of successors
        if (SuccessorsCount > 0) {
          OverflowSafeInt<uint64_t> Product = 1;
          for (auto *Successor : Node->successors())
            Product *= Successor->SizeLowerBound;

          if (Product)
            Node->SizeLowerBound = *Product;
        }
      }
    }

    // Refine the range of `and X, Mask` nodes with the exact set of values they
    // can produce (the sub-masks of Mask).
    if (auto MaskRange = subMaskRange(*Node)) {
      if (Node->OracleRange.has_value())
        Node->OracleRange = Node->OracleRange->intersectWith(*MaskRange);
      else
        Node->OracleRange = std::move(MaskRange);
    }

    // SizeLowerBound cannot exceed the size of the OracleRange
    if (Node->OracleRange.has_value()) {
      auto OracleRangeSize = Node->OracleRange->size();
      if (OracleRangeSize.ult(Node->SizeLowerBound))
        Node->SizeLowerBound = OracleRangeSize.getLimitedValue();
    }
  }
}

void ValueMaterializer::electMaterializationStartingPoints() {
  using namespace llvm;

  //
  // Choose initial materialization candidates
  //
  using Node = DataFlowGraph::Node;
  for (Node *N : DataFlowGraph.nodes()) {
    if (N->OracleRange.has_value()) {
      auto OracleRangeSize = N->OracleRange->size();

      revng_assert(OracleRangeSize.uge(N->SizeLowerBound));

      if (N->SizeLowerBound == OracleRangeSize) {
        revng_log(ValueMaterializerLogger,
                  "Setting UseOracle for "
                    << N->valueToString()
                    << " since SizeLowerBound == "
                       "OracleRangeSize ("
                    << N->SizeLowerBound << "). The range is "
                    << N->OracleRange.value_or(ConstantRangeSet()).toString());
        N->UseOracle = true;
      }
    }
  }

  //
  // Finalize materialization entry points
  //
  {
    //
    // Exclude candidates that do not dominate all the leaves they reach
    // and compute final set of candidates
    //

    // Prepare dominator tree
    DominatorTreeBase<Node, false> DFGDT;
    DFGDT.recalculate(DataFlowGraph);

    using NodeSet = SmallPtrSet<const Node *, 4>;
    struct NodeData {
      NodeSet ReachableLeaves;
      NodeSet ToMaterialize;
    };
    std::map<const Node *, NodeData> NodesData;

    // Initialize data structure for leaves
    for (Node *N : DataFlowGraph.nodes()) {
      if (not N->hasSuccessors()) {
        NodesData[N].ReachableLeaves = { N };
        NodesData[N].ToMaterialize = { N };
      }
    }

    auto MergeFromSuccessors = [&NodesData](const Node *N, auto &&Getter) {
      auto &CurrentNodeData = NodesData[N];
      for (const Node *Successor : N->successors()) {
        const auto &SuccessorNodeData = NodesData.at(Successor);
        Getter(CurrentNodeData)
          ->insert(Getter(SuccessorNodeData)->begin(),
                   Getter(SuccessorNodeData)->end());
      }
    };

    for (Node *N : post_order(&DataFlowGraph)) {
      auto &CurrentNodeData = NodesData[N];

      // Compute the set of reachable leaves by merging the set of leaves of
      // the successors
      MergeFromSuccessors(N, [](auto &Node) { return &Node.ReachableLeaves; });

      if (N->UseOracle) {
        // Check if it dominates all the reachable leaves, if not, do not use
        // the oracle
        for (const Node *ReachableLeaf : CurrentNodeData.ReachableLeaves) {
          if (not DFGDT.dominates(N, ReachableLeaf)) {
            N->UseOracle = false;
            break;
          }
        }
      }

      // Update the results: either replace results with self or merge results
      // from inputs
      if (N->UseOracle) {
        CurrentNodeData.ToMaterialize = { N };
      } else {
        // Merge results of successors
        MergeFromSuccessors(N, [](auto &Node) { return &Node.ToMaterialize; });
      }
    }

    // Update UseOracle using ToMaterialize of the analysis associated to the
    // root node
    const auto &RootData = NodesData.at(DataFlowGraph.getEntryNode());
    for (Node *N : DataFlowGraph.nodes())
      N->UseOracle = RootData.ToMaterialize.contains(N);
  }
}
