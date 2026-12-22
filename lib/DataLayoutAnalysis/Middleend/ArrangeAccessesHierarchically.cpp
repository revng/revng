//
// This file is distributed under the MIT License. See LICENSE.md for details.
//

#include <algorithm>
#include <deque>
#include <iterator>
#include <unordered_map>
#include <utility>

#include "llvm/ADT/DepthFirstIterator.h"
#include "llvm/ADT/GraphTraits.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/iterator_range.h"

#include "revng/ADT/GenericGraph.h"
#include "revng/DataLayoutAnalysis/DLATypeSystem.h"
#include "revng/Support/CommandLine.h"
#include "revng/Support/Debug.h"

#include "DLAStep.h"
#include "FieldSizeComputation.h"

static Logger Log{ "sort-accesses-hierarchically" };

namespace dla {

// Returns true if N has an incoming instance strided edge
static bool hasStridedParent(const LayoutTypeSystemNode *N) {
  using InstanceGraph = EdgeFilteredGraph<const dla::LayoutTypeSystemNode *,
                                          dla::isNotPointerEdge>;
  using InverseInstance = llvm::Inverse<InstanceGraph>;
  for (const auto &Edge : llvm::children_edges<InverseInstance>(N))
    if (isInstanceEdge(Edge)
        and not Edge.second->getOffsetExpr().Strides.empty())
      return true;
  return false;
}

// Returns true if N has an incoming instance edge from a node different from
// Parent
static bool hasAnotherParent(const LayoutTypeSystemNode *N,
                             const LayoutTypeSystemNode *Parent) {
  using InstanceGraph = EdgeFilteredGraph<const dla::LayoutTypeSystemNode *,
                                          dla::isNotPointerEdge>;
  using InverseInstance = llvm::Inverse<InstanceGraph>;
  for (const auto *P : llvm::children<InverseInstance>(N))
    if (P != Parent)
      return true;

  return false;
}

// Returns true if N has a pointer successor (predecessor if OnInverse is true)
template<bool OnInverse>
static bool hasPointerSuccessor(const LayoutTypeSystemNode *N) {
  using ConstPointerGraph = EdgeFilteredGraph<const dla::LayoutTypeSystemNode *,
                                              dla::isPointerEdge>;
  using Directed = std::conditional_t<OnInverse,
                                      llvm::Inverse<ConstPointerGraph>,
                                      ConstPointerGraph>;

  for ([[maybe_unused]] const auto *_ : llvm::children<Directed>(N))
    return true;

  return false;
}

// Returns true if N has an incoming pointer edge
static bool hasPointerParent(const LayoutTypeSystemNode *N) {
  return hasPointerSuccessor<true>(N);
}

// Returns true if N has an outgoing pointer edge
static bool hasPointerChild(const LayoutTypeSystemNode *N) {
  return hasPointerSuccessor<false>(N);
}

// Returns true if Child is an instance child of Parent that should not be
// destroyed by this dla::Step.
static bool isFixedChild(const LayoutTypeSystemNode *Parent,
                         const LayoutTypeSystemNode *Child) {

  // If is'a a leaf node it's fixed because it represents an access.
  // If Child has an outgoing or incoming pointer edge, then it's fixed.
  // If there's a strided edge going to Child, then Child is fixed.
  // If Child has another Parent that is different from Parent, then it's
  // fixed
  //
  // The conditions are checked from the cheapest.
  if (Child->NonScalar or isLeaf(Child) or hasAnotherParent(Child, Parent)
      or hasPointerParent(Child) or hasStridedParent(Child)
      or hasPointerChild(Child)) {
    return true;
  }

  // TODO: what if the Child has many incoming edges, and one comes
  // from Parent and the others all come from stuff that's between
  // Parent and Child? (e.g. P -> C1; P -> C2; C1 -> C2;) In the
  // current implementation C2 is considered fixed, because it has
  // another parent different from P.

  // TODO: what if the Child has both a in incoming strided edge and
  // a non-strided edge that come from Parent???
  //(e.g. P -offset-> C; P -strided-> C;)
  // In the current implementation C is considered fixed, because it
  // has an incoming strided edge.

  return false;
}

using NonPointerFilterT = EdgeFilteredGraph<dla::LayoutTypeSystemNode *,
                                            dla::isNotPointerEdge>;

static llvm::SetVector<LayoutTypeSystemNode *>
getVolatileChildren(LayoutTypeSystemNode *Parent) {
  llvm::SetVector<LayoutTypeSystemNode *> Result;
  for (auto *Child : llvm::children<NonPointerFilterT>(Parent))
    if (not isFixedChild(Parent, Child))
      Result.insert(Child);
  return Result;
}

using NeighborIterator = LayoutTypeSystem::NeighborIterator;

// This struct represents if an edge in LayoutTypeSystem can be pushed down
// another edge in LayoutTypeSystem
struct PushThroughComparisonResult {
  NeighborIterator ToPush;
  NeighborIterator Through;
};

static OffsetExpression
computeOffsetAfterPush(NeighborIterator ToBePushed,
                       NeighborIterator ToBePushedThrough) {
  OffsetExpression Final;

  revng_assert(isInstanceEdge(*ToBePushed));
  revng_assert(isInstanceEdge(*ToBePushedThrough));

  const auto &ToPushOE = ToBePushed->second->getOffsetExpr();
  const auto &ThroughOE = ToBePushedThrough->second->getOffsetExpr();

  revng_assert(ToPushOE.Strides.empty() or ToPushOE.Strides.size() == 1);
  revng_assert(ThroughOE.Strides.empty() or ThroughOE.Strides.size() == 1);

  // The edge to push through always has the larger offset. Just subtract the
  // offset of the other edge.
  revng_assert(ToPushOE.Offset >= ThroughOE.Offset);
  Final.Offset = ToPushOE.Offset - ThroughOE.Offset;

  // If a strided edge is being pushed down another edge it means that the
  // whole array represented by the edge to push is contained inside the
  // element represented by the edge we're pushing it through (or a single
  // element of the array represented by the edge we're pushing it through, if
  // the edge we're pushing through is strided).
  // If the edge being pushed down is not strided, strides and trip counts are
  // empty.
  // So in all cases we can preserve Strides and TripCounts.
  Final.Strides = ToPushOE.Strides;
  Final.TripCounts = ToPushOE.TripCounts;

  // Pushing through a strided edge, we need to compute the reminder of the
  // offset inside the element of the array represented by the edge we're
  // pushing through.
  if (not ThroughOE.Strides.empty()) {
    revng_assert(ThroughOE.Strides.size() == 1);
    Final.Offset %= ThroughOE.Strides.front();
  }

  uint64_t ThroughElemSize = ToBePushedThrough->first->Size;
  uint64_t PushedFieldSize = getFieldSize(ToBePushed->first,
                                          ToBePushed->second);
  revng_assert(ThroughElemSize >= PushedFieldSize + Final.Offset);

  return Final;
}

// Returns true if adding an instance edge from Source to Target would close an
// instance loop.
static bool wouldCloseInstanceLoop(const LayoutTypeSystemNode *Parent,
                                   const LayoutTypeSystemNode *Source,
                                   const LayoutTypeSystemNode *Target) {
  // Self loops are never added in the first place.
  if (Source == Target)
    return false;

  // This function is expected to be called only in situations where Parent is
  // has instance edges going to both Source and Target.
  // For this reason, we do the reachability test on the Inverse. In this way we
  // we can use the Parent as a guard to keep the search quick and short.
  using InstanceGraph = EdgeFilteredGraph<const dla::LayoutTypeSystemNode *,
                                          dla::isInstanceEdge>;
  using InverseInstance = llvm::Inverse<InstanceGraph>;
  using LTSN = LayoutTypeSystemNode;
  using DFVisitSet = llvm::df_iterator_default_set<const LTSN *, 8>;

  DFVisitSet Visited;
  Visited.insert(Parent);
  for (const auto *Node :
       llvm::depth_first_ext(InverseInstance(Source), Visited))
    if (Node == Target)
      return true;

  return false;
}

// Compare the edges *AIt and *BIt to check if any of them can be pushed through
// the other. If so return proper info.
static std::optional<PushThroughComparisonResult>
canPushThrough(const LayoutTypeSystemNode *Parent,
               const NeighborIterator &AIt,
               const NeighborIterator &BIt) {
  revng_log(Log, "canPushThrough");
  LoggerIndent Indent{ Log };

  // An edge can never be pushed through itself
  if (AIt == BIt) {
    revng_log(Log, "nullopt: same");
    return std::nullopt;
  }

  // If any edge is not an instance edge, the edges are not comparable.
  if (not isInstanceEdge(*AIt) or not isInstanceEdge(*BIt)) {
    revng_log(Log, "nullopt: not instance");
    return std::nullopt;
  }

  // Here both edges are instance edges.

  const auto &[AChild, ATag] = *AIt;
  const auto &[BChild, BTag] = *BIt;

  if (isLeaf(AChild) and isLeaf(BChild)) {
    revng_log(Log, "nullopt: child");
    return std::nullopt;
  }

  const auto &[AOffset, AStrides, ATripCounts] = ATag->getOffsetExpr();
  const auto &[BOffset, BStrides, BTripCounts] = BTag->getOffsetExpr();

  revng_assert(AStrides.size() == ATripCounts.size());
  revng_assert(BStrides.size() == BTripCounts.size());
  revng_assert(AStrides.empty() or AStrides.size() == 1);
  revng_assert(BStrides.empty() or BStrides.size() == 1);

  uint64_t AFieldSize = getFieldSize(AChild, ATag);
  uint64_t BFieldSize = getFieldSize(BChild, BTag);

  uint64_t AFieldEnd = AOffset + AFieldSize;
  uint64_t BFieldEnd = BOffset + BFieldSize;

  // If A and B occupy disjoint ranges of memory, none of them can be pushed
  // through the other, so they are not comparable.
  if (AFieldEnd <= BOffset) {
    revng_log(Log, "nullopt: A ends before B starts");
    return std::nullopt;
  }

  if (BFieldEnd <= AOffset) {
    revng_log(Log, "nullopt: B ends before A starts");
    return std::nullopt;
  }

  // Here we have the guarantee that A and B occupy partly overlapping ranges.
  // They are not necessarily comparable yet, because they could still be partly
  // overlapping and not included.
  // Detect the partly overlapping case and return unordered for them
  if (AOffset < BOffset and AFieldEnd < BFieldEnd) {
    revng_log(Log, "nullopt: partly overlapping, A starts first");
    return std::nullopt;
  }
  if (AOffset > BOffset and AFieldEnd > BFieldEnd) {
    revng_log(Log, "nullopt: partly overlapping, B starts first");
    return std::nullopt;
  }

  // The two fields start at the same point and have the same size. None of them
  // strictly includes the other, so they need to be structurally inspected to
  // be merged. There's a separate pass doing this later in DLA, so we're not
  // taking care of it now.
  if (AOffset == BOffset and AFieldEnd == BFieldEnd) {
    revng_log(Log, "nullopt: equal ranges, needs structural inspection");
    return std::nullopt;
  }

  // Here we have the guarantee that one of the following holds:
  // - A is included in or occupies the same range as B
  // - B is included in or occupies the same range as A
  // Detect what is the case.
  bool AIsOuter = AFieldSize > BFieldSize;

  auto OuterIt = AIsOuter ? AIt : BIt;
  const auto &[Outer, OuterTag] = *OuterIt;

  // If the larger node is a leaf we cannot push the other down, so we bail out.
  if (isLeaf(Outer)) {
    revng_log(Log, "nullopt: outer is a leaf");
    return std::nullopt;
  }

  auto InnerIt = AIsOuter ? BIt : AIt;
  const auto &[Inner, InnerTag] = *InnerIt;

  const auto &InnerOffset = InnerTag->getOffsetExpr().Offset;
  const auto &[OuterOffset, OuterStrides, _] = OuterTag->getOffsetExpr();

  auto InnerFieldSize = AIsOuter ? BFieldSize : AFieldSize;
  auto OuterElemSize = OuterStrides.empty() ? Outer->Size :
                                              OuterStrides.front();

  // The inner fields starts at an higher offset (or equal) than the outer
  revng_assert(InnerOffset >= OuterOffset);
  auto OffsetAfterPush = InnerOffset - OuterOffset;

  auto OffsetInElem = OffsetAfterPush % OuterElemSize;
  auto EndByteInElem = OffsetInElem + InnerFieldSize;

  // When the inner field starts at the beginning of the outer and it has the
  // same size, it means that it spans the same exact bytes.
  // In principle there is nothing wrong with pushing inner through outer, but
  // that could close a instance loop, like in the following example if inner is
  // A->B and outer is A->C:
  //   A --> B --> C
  //    `----------^
  // So we detect this case and bail out.
  if (OffsetInElem == 0 and InnerFieldSize == Outer->Size
      and wouldCloseInstanceLoop(Parent, Outer, Inner)) {
    revng_log(Log,
              "nullopt: inner field covers a whole element of the "
              "outer, and pushing through would close an "
              "instance loop");
    return std::nullopt;
  }

  if (EndByteInElem > Outer->Size) {
    revng_log(Log,
              "nullopt: EndByteInElem: " << EndByteInElem << " > "
                                         << " Outer->Size: " << Outer->Size);
    return std::nullopt;
  }

  return PushThroughComparisonResult{ .ToPush = InnerIt, .Through = OuterIt };
}

// Helper ordering for NeighborIterators. We need it here because we need to use
// such iterators and keys in associative containers.
// Notice that this might have undefined behaviour if dereferencing either LHS
// or RHS is undefined behaviour itself.
// The bottom line is that we should never insert invalid iterators into
// associative containers.
static std::weak_ordering operator<=>(const NeighborIterator &LHS,
                                      const NeighborIterator &RHS) {
  const auto &[LHSSucc, LHSTag] = *LHS;
  const auto &[RHSSucc, RHSTag] = *RHS;
  if (auto Cmp = LHSSucc->ID <=> RHSSucc->ID; Cmp != 0)
    return Cmp;

  if (nullptr == LHSTag or nullptr == RHSTag)
    return LHSTag <=> RHSTag;

  return *LHSTag <=> *RHSTag;
}

static llvm::SmallPtrSet<LayoutTypeSystemNode *, 8>
absorbVolatileChildren(LayoutTypeSystem &TS, LayoutTypeSystemNode *Parent) {
  revng_log(Log, "absorbVolatileChildren of: " << Parent->ID);
  LoggerIndent Indent{ Log };

  llvm::SmallPtrSet<LayoutTypeSystemNode *, 8> Absorbed;

  if (isLeaf(Parent))
    return Absorbed;

  revng_assert(not hasPointerChild(Parent));

  for (auto VolatileChildren = getVolatileChildren(Parent);
       not VolatileChildren.empty();
       VolatileChildren = getVolatileChildren(Parent)) {

    struct InstanceEdge {
      OffsetExpression OE;
      LayoutTypeSystemNode *Target = nullptr;

      // Ordering and comparison
      std::strong_ordering operator<=>(const InstanceEdge &) const = default;
      bool operator==(const InstanceEdge &) const = default;
    };

    llvm::SetVector<InstanceEdge,
                    llvm::SmallVector<InstanceEdge, 16>,
                    llvm::SmallSet<InstanceEdge, 16>>
      CompoundEdges;

    for (const auto &[Child, Tag] :
         llvm::children_edges<NonPointerFilterT>(Parent)) {
      // Don't mess up fixed children
      if (not VolatileChildren.contains(Child))
        continue;

      OffsetExpression OE = Tag->getOffsetExpr();

      // At this point we know that Child doesn't have incoming or
      // outgoing pointer edges. So all the edges involving Child are
      // instance edges.
      for (const auto &[GrandChild, ChildTag] :
           llvm::children_edges<NonPointerFilterT>(Child)) {
        revng_assert(not VolatileChildren.contains(GrandChild));
        auto New = InstanceEdge{
          OffsetExpression::append(OE, ChildTag->getOffsetExpr()), GrandChild
        };
        CompoundEdges.insert(New);
      }
    }

    // Remove all volatile nodes
    for (LayoutTypeSystemNode *Volatile : VolatileChildren) {
      Absorbed.insert(Volatile);
      TS.dropOutgoingEdges(Volatile);
      revng_log(Log, "Merge volatile child: " << Volatile->ID);
      TS.mergeNodes({ Parent, Volatile });
    }

    for (auto &[OffsetExpr, Target] : CompoundEdges.takeVector())
      TS.addInstanceLink(Parent, Target, std::move(OffsetExpr));
  }
  return Absorbed;
}

static void absorbVolatileChildren(LayoutTypeSystem &TS) {
  std::set<const dla::LayoutTypeSystemNode *> Visited;
  for (LayoutTypeSystemNode *Root : llvm::nodes(&TS)) {

    if (Visited.contains(Root))
      continue;

    if (not isRoot(Root))
      continue;

    for (LayoutTypeSystemNode *Node :
         llvm::post_order_ext(NonPointerFilterT(Root), Visited))
      absorbVolatileChildren(TS, Node);
  }
}

bool ArrangeAccessesHierarchically::runOnTypeSystem(LayoutTypeSystem &TS) {
  if (ExpensiveChecks)
    revng_assert(TS.verifyDAG());

  bool Changed = false;

  absorbVolatileChildren(TS);

  // This dla::Step will heavily mutate the graph while iterating on it.
  // Despite thinking hard about it, we couldn't come up with a sane visit order
  // that could be pre-computed and guaranteed to be stable during the mutation,
  // or could be updated cheaply.
  // So we precompute some kind of global topological ordering, and use it as a
  // hard-coded ordering for analysis throughout the dla::Step.
  // Then we go fixed-point until we don't have anything left to recompute, but
  // we always follow this order because it's still better than iterating
  // randomly, or with some other ordering that is not stable.

  // Add a fake root to be able to compute a RPOT from that. What's important
  // here is not that it's strictly a RPOT, but that it is a topological
  // traversal.
  auto *FakeRoot = TS.createArtificialLayoutType();
  for (LayoutTypeSystemNode *Root : llvm::nodes(&TS)) {
    revng_assert(Root != nullptr);
    if (not isRoot(Root))
      continue;

    TS.addInstanceLink(FakeRoot, Root, OffsetExpression{});
  }

  // Compute the RPOT
  auto Queue = llvm::ReversePostOrderTraversal(NonPointerFilterT(FakeRoot));

  // Compute the node to analyze.
  std::set<const LayoutTypeSystemNode *> ToAnalyze;
  for (const auto *Node : Queue)
    ToAnalyze.insert(Node);

  // The fake root is never to analyze and can already be removed.
  ToAnalyze.erase(FakeRoot);
  TS.removeNode(FakeRoot);

  while (not ToAnalyze.empty()) {

    for (LayoutTypeSystemNode *Parent : Queue) {

      // Erase Parent from ToAnalyze
      bool AlreadyAnalyzed = not ToAnalyze.erase(Parent);

      // If erasure failed, Parent wasn't in ToAnalyze, so it was already
      // analyzed in a previous iteration, and we can skip it.
      if (AlreadyAnalyzed)
        continue;

      revng_log(Log, "Analyzing parent: " << Parent->ID);
      revng_assert(Parent != FakeRoot);
      LoggerIndent Indent{ Log };

      // If we reach this point we have to analyze Parent, to see if some of its
      // Instance children can be pushed down some other of its Instance
      // children

      // We want to look at all instance children edges of Parent, and compute a
      // partial ordering between them, with the relationship "A should be
      // pushed down B".

      // Before doing this we want to absorb potential other nodes that became
      // volatile when pushing them down.
      // For instance if we had A->B, A->C, B->C, and C was pushed down B, then
      // C becomes volatile inside B.
      {
        auto Absorbed = absorbVolatileChildren(TS, Parent);
        for (auto *A : Absorbed)
          ToAnalyze.erase(A);
      }

      // The edges that can be pushed through an edge, in order. Each item is
      // either a single edge or, if Included is set, all the edges that can be
      // pushed through Edge (Included is its list), followed by Edge itself.
      //
      // When an edge A turns out to be contained in other edges, everything
      // pushed through A can be pushed through each of them. Copying A's list
      // into theirs, which may in turn be copied into others, would make the
      // lists grow with the number of paths of containment, exponentially with
      // the nesting depth. Instead, their lists refer to A's list: A is never a
      // root again after that, so its list doesn't change anymore.
      //
      // The edges of a list are then enumerated once per root (see
      // FlattenPushedEdges below), without duplicates, in order of first
      // occurrence. That's exactly the effective sequence of pushes that the
      // copies would give: the offset of an edge E pushed through Through is
      // always computeOffsetAfterPush(E, Through), so the copies of an edge in
      // a list would be identical, and repeating an identical push is a no-op.
      struct PushedEdges {
        struct Item {
          NeighborIterator Edge;
          const PushedEdges *Included = nullptr;
        };
        llvm::SmallVector<Item> Items;
      };

      // Owns the lists, which must outlive their entries in ChildrenHierarchy
      // since other lists refer to them. It's a deque because the lists are
      // referred to by address, from ChildrenHierarchy and from the items of
      // other lists, and those pointers are taken while more lists are being
      // added: unlike in a vector, adding elements at the end of a deque never
      // moves the existing ones.
      std::deque<PushedEdges> PushedEdgesStorage;

      revng_log(Log, "Initialize ChildrenHierarchy");
      // A map whose key is an edge iterator representing an instance edge, and
      // the mapped type is the list of other edges that can be pushed through
      // the key.
      // In particular, we only keep in this map the neighbor iterator that are
      // the roots of the hierarchy of instance edges, i.e. the instance edges
      // that cannot be pushed through any other edge.
      std::map<NeighborIterator, PushedEdges *> ChildrenHierarchy;

      using GT = llvm::GraphTraits<LayoutTypeSystemNode *>;

      // Initialize the ChildrenHierarchy.
      // At the beginning, all children edges are roots, and none of them has
      // other edges that can be pushed through them.
      for (auto AIt = GT::child_edge_begin(Parent),
                ChildEnd = GT::child_edge_end(Parent);
           AIt != ChildEnd;
           ++AIt) {
        if (isInstanceEdge(*AIt))
          ChildrenHierarchy[AIt] = &PushedEdgesStorage.emplace_back();
      }

      revng_log(Log, "Compare children edges");
      // Now compare each root only with other roots
      auto ARootIt = ChildrenHierarchy.begin();
      auto ARootNext = ARootIt;
      auto HierarchyEnd = ChildrenHierarchy.end();
      for (; ARootIt != HierarchyEnd; ARootIt = ARootNext) {
        LoggerIndent ChildIndent{ Log };

        NeighborIterator AEdgeIt = ARootIt->first;
        PushedEdges &PushedInsideA = *ARootIt->second;

        revng_log(Log,
                  "comparing AEdge: " << AEdgeIt->first->ID
                                      << " label: " << AEdgeIt->second);

        // A vector of instance edges that are contained in AEdgeIt and that
        // should be pushed through it
        llvm::SmallVector<NeighborIterator> ContainedInA;

        // A vector of instance edges that contain AEdgeIt. AEdgeIt will have to
        // be pushed through all of them.
        llvm::SmallVector<NeighborIterator> ContainsA;

        for (auto BRootIt = ARootNext; BRootIt != HierarchyEnd; ++BRootIt) {
          LoggerIndent OtherChildIndent{ Log };

          NeighborIterator BEdgeIt = BRootIt->first;
          revng_log(Log,
                    "with BEdge: " << BEdgeIt->first->ID
                                   << " label: " << BEdgeIt->second);

          auto MaybePushThrough = canPushThrough(Parent, AEdgeIt, BEdgeIt);
          if (not MaybePushThrough.has_value())
            continue;

          const auto &[ToPush, Through] = MaybePushThrough.value();
          revng_assert(ToPush == AEdgeIt or ToPush == BEdgeIt);
          revng_assert(Through == AEdgeIt or Through == BEdgeIt);
          revng_assert(Through != ToPush);
          if (ToPush == AEdgeIt) {
            revng_assert(Through == BEdgeIt);
            // AEdgeIt can be pushed inside BEdgeIt
            ContainsA.push_back(BEdgeIt);
          } else {
            revng_assert(ToPush == BEdgeIt and Through == AEdgeIt);
            // BEdgeIt can be pushed inside AEdgeIt
            ContainedInA.push_back(BEdgeIt);
          }
        }

        // Now, push all the roots contained in A into A, and remove them from
        // ChildrenHierarchy, since they're not roots anymore.
        for (NeighborIterator PushedInA : ContainedInA) {
          PushedInsideA.Items.push_back({ PushedInA });
          ChildrenHierarchy.erase(PushedInA);
        }

        // Then, for all the other edges that contain A, A can be pushed through
        // them, along with all the nodes that have already been pushed through
        // A itself (that transitively can be pushed through the others too).
        // After we've pushed A through all edges in ContainsA, we can remove A
        // itself from ChildrenHierarchy, since it's not a root anymore.
        ARootNext = std::next(ARootIt);
        if (not ContainsA.empty()) {
          for (NeighborIterator LargerThanA : ContainsA) {

            // If A needs to be pushed through LargerThanA, and all things that
            // were previously pushed through A can now be pushed through
            // LargerThanA. Their offsets after being pushed through LargerThanA
            // are computed when they are pushed.
            PushedEdges &PushedThroughLargerThanA = *ChildrenHierarchy
                                                       .at(LargerThanA);
            PushedThroughLargerThanA.Items.push_back({ AEdgeIt,
                                                       &PushedInsideA });
          }
          // Now AEdgeIt is not a root anymore, so we have to erase it and
          // update ARootNext.
          ARootNext = ChildrenHierarchy.erase(ARootIt);
        }
      }

      // The edges of a list of pushed edges, recursively including the lists
      // it refers to, without duplicates, in order of first occurrence
      auto FlattenPushedEdges = [](const PushedEdges &List) {
        llvm::SmallVector<NeighborIterator> Result;

        // An edge can be reached through several lists: emit it only the first
        // time, so that Result has no duplicates
        llvm::SmallPtrSet<const LayoutTypeSystemNode::Link *, 8> SeenEdges;
        auto Emit = [&SeenEdges, &Result](NeighborIterator Edge) {
          if (SeenEdges.insert(&*Edge).second)
            Result.push_back(Edge);
        };

        // A list can be referred to by several lists too: expand it only the
        // first time. Lists only refer to lists of edges processed earlier, so
        // there are no cycles, and a list met again has already been expanded
        // completely: all its edges have been emitted, and skipping it doesn't
        // change the order of first occurrence.
        llvm::SmallPtrSet<const PushedEdges *, 8> SeenLists;

        // Visit the lists depth-first, with an explicit stack since nesting can
        // be deep. Each frame is a list being expanded, with the index of the
        // next item to expand in it.
        struct Frame {
          const PushedEdges *List = nullptr;
          size_t Next = 0;
        };
        llvm::SmallVector<Frame> Stack{ { &List, 0 } };
        SeenLists.insert(&List);
        while (not Stack.empty()) {
          Frame &Top = Stack.back();
          if (Top.Next == Top.List->Items.size()) {
            // The list on top is over. Unless it's List itself, it's the list
            // of the item just before Next in the frame below, whose edge
            // follows the edges of its list: emit it now.
            Stack.pop_back();
            if (not Stack.empty())
              Emit(Stack.back().List->Items[Stack.back().Next - 1].Edge);
            continue;
          }

          const PushedEdges::Item &Item = Top.List->Items[Top.Next++];
          if (Item.Included == nullptr) {
            // A single edge
            Emit(Item.Edge);
          } else if (SeenLists.insert(Item.Included).second) {
            // An edge with a list that has never been expanded: expand the list
            // first, the edge is emitted when the list is over
            Stack.push_back({ Item.Included, 0 });
          } else {
            // An edge with a list that has been expanded already, so all its
            // edges have been emitted: only the edge itself is left
            Emit(Item.Edge);
          }
        }

        return Result;
      };

      llvm::SmallSet<NeighborIterator, 4> EdgesToErase;
      {
        revng_log(Log, "Collect EdgesToErase");
        LoggerIndent IndentCollect{ Log };
        for (auto &[EdgeToPushThrough, Pushed] : ChildrenHierarchy) {

          if (Pushed->Items.empty())
            continue;

          auto *ToPushThrough = EdgeToPushThrough->first;
          ToAnalyze.insert(ToPushThrough);

          for (NeighborIterator PushedEdgeIt : FlattenPushedEdges(*Pushed)) {
            auto *ToPushDown = PushedEdgeIt->first;
            OffsetExpression
              FinalOE = computeOffsetAfterPush(PushedEdgeIt, EdgeToPushThrough);

            // We already checked that we don't close an instance loop, but we
            // did it on the graph before any push happened, and edges were only
            // compared pairwise.
            // Two individual pushes, each individually harmless, can still
            // close a loop when they are both applied.
            // This check is meant to detect this case.
            //
            // A loop is only closed if ToPushDown already reaches
            // ToPushThrough via instance edges, which means ToPushThrough is
            // not larger than ToPushDown itself. But at the same time, the fact
            // that ToPushDown is being pushed down ToPushThrough means that the
            // size of the pushed field will not be larger than ToPushThrough.
            // This can only happen when the field that is being pushed down
            // will end up covering the whole ToPushThrough.
            // This is cheap to check and more rarely requires a visit.
            uint64_t PushedFieldSize = getFieldSize(ToPushDown,
                                                    PushedEdgeIt->second);
            if (FinalOE.Offset == 0 and PushedFieldSize == ToPushThrough->Size
                and wouldCloseInstanceLoop(Parent, ToPushThrough, ToPushDown)) {
              revng_log(Log,
                        "skip: " << ToPushThrough->ID << " -> "
                                 << ToPushDown->ID
                                 << " would close an instance loop");
              continue;
            }

            // An edge can be pused through many edges. It is enough that we
            // manage to push it through one to decide that we want to get rid
            // of the original edge, because in the very moment we push it
            // through at least one other edge we are preserving the information
            // it represents, just reshaping it into another form.
            EdgesToErase.insert(PushedEdgeIt);

            revng_assert(not isLeaf(ToPushThrough));
            TS.addInstanceLink(ToPushThrough, ToPushDown, std::move(FinalOE));
          }
        }
      }

      // Now finally clean up the edges that were pushed down.
      {
        revng_log(Log, "Erase edges");
        LoggerIndent IndentErase{ Log };
        for (const auto &ToErase : EdgesToErase) {
          revng_log(Log,
                    "erase: " << Parent->ID << " -> " << ToErase->first->ID
                              << " label: " << ToErase->second);
          TS.eraseEdge(Parent, ToErase);
        }
      }

      Changed |= not EdgesToErase.empty();
    }
  }

  if (ExpensiveChecks)
    revng_assert(TS.verifyDAG());

  return Changed;
}

} // end namespace dla
