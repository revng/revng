//
// This file is distributed under the MIT License. See LICENSE.md for details.
//

#define BOOST_TEST_MODULE DLASteps
bool init_unit_test();

#include "boost/test/unit_test.hpp"

#include "revng/DataLayoutAnalysis/DLATypeSystem.h"
#include "revng/Support/CommandLine.h"

#include "lib/DataLayoutAnalysis/Middleend/DLAStep.h"

using LTSN = dla::LayoutTypeSystemNode;

using namespace llvm;
using namespace dla;

template<typename StepT>
static void runStep(LayoutTypeSystem &TS) {
  // Enable expensive checks
  ExpensiveChecks = true;

  // Run Step
  dla::StepManager SM;
  revng_check(SM.addStep<StepT>());
  SM.run(TS);

  // Compress the equivalence classes
  dla::VectEqClasses &Eq = TS.getEqClasses();
  Eq.compress();
}

static LTSN *createRoot(LayoutTypeSystem &TS, unsigned Size = 0U) {
  LTSN *Root = TS.createArtificialLayoutType();
  Root->Size = Size;

  return Root;
}

static LTSN *addInstanceAtOffset(LayoutTypeSystem &TS,
                                 LTSN *Parent,
                                 unsigned ChildOffset,
                                 unsigned ChildSize) {
  LTSN *Child = TS.createArtificialLayoutType();
  Child->Size = ChildSize;
  OffsetExpression OE{};
  OE.Offset = ChildOffset;
  TS.addInstanceLink(Parent, Child, std::move(OE));

  return Child;
}

// Adds a strided instance edge from Parent to Child, i.e. an array of TripCount
// elements spaced Stride bytes apart, starting at ChildOffset inside Parent.
static void addStridedInstance(LayoutTypeSystem &TS,
                               LTSN *Parent,
                               LTSN *Child,
                               unsigned ChildOffset,
                               unsigned Stride,
                               unsigned TripCount) {
  OffsetExpression OE{};
  OE.Offset = ChildOffset;
  OE.Strides.push_back(Stride);
  OE.TripCounts.push_back(TripCount);
  TS.addInstanceLink(Parent, Child, std::move(OE));
}

// Counts the instance edges going from Src to Tgt.
static unsigned countInstanceEdges(const LTSN *Src, const LTSN *Tgt) {
  unsigned Result = 0;
  for (const auto &Edge : Src->Successors)
    if (Edge.first == Tgt and isInstanceEdge(Edge))
      ++Result;
  return Result;
}

static LTSN *
addEquality(LayoutTypeSystem &TS, LTSN *Parent, unsigned ChildSize = 0U) {
  LTSN *Child = TS.createArtificialLayoutType();
  Child->Size = ChildSize;
  TS.addEqualityLink(Parent, Child);

  return Child;
}

static void checkNode(const LayoutTypeSystem &TS,
                      const LayoutTypeSystemNode *N,
                      const unsigned ExpectedSize,
                      const InterferingChildrenInfo ExpectedInfo,
                      const std::set<unsigned> &ExpectedEqClass) {
  const dla::VectEqClasses &Eq = TS.getEqClasses();
  revng_check(N);
  revng_check(not Eq.isRemoved(N->ID));
  revng_check(ExpectedSize == N->Size);
  revng_check(ExpectedInfo == N->InterferingInfo);

  const auto &EqClass = Eq.computeEqClass(N->ID);
  revng_check(EqClass.size() == ExpectedEqClass.size());
  for (auto &Collapsed : EqClass)
    revng_check(ExpectedEqClass.contains(Collapsed));
}

// Test cases

/// Test an equality CC with a pointer edge
BOOST_AUTO_TEST_CASE(CollapseEquality) {
  dla::LayoutTypeSystem TS;

  // Build TS
  LTSN *Root = createRoot(TS);
  LTSN *Node1 = addEquality(TS, Root);
  LTSN *Node2 = addEquality(TS, Root);
  LTSN *Node3 = addEquality(TS, Node2);
  TS.addEqualityLink(Node1, Node3);
  LTSN *PtrNode = createRoot(TS);
  TS.addPointerLink(Node3, PtrNode);

  runStep<dla::CollapseEqualitySCC>(TS);

  // Check that equality nodes have been collapsed
  revng_check(TS.getNumLayouts() == 2);
  revng_check(llvm::is_contained(TS.getLayoutsRange(), Node2));
  revng_check(llvm::is_contained(TS.getLayoutsRange(), PtrNode));
  revng_check(Node2->Successors.size() == 1);
  // Check that the pointer edge is still alive
  const auto &[Child, Tag] = *(llvm::children_edges<LTSN *>(Node2).begin());
  revng_check(Child == PtrNode);
  revng_check(Tag->getKind() == dla::TypeLinkTag::LK_Pointer);

  // Check Eq Classes
  dla::VectEqClasses &Eq = TS.getEqClasses();
  revng_check(Eq.getNumElements() == 5);
  revng_check(Eq.getNumClasses() == 2);
  checkNode(TS, Node2, 0, InterferingChildrenInfo::Unknown, { 0, 1, 2, 3 });
  checkNode(TS, PtrNode, 0, InterferingChildrenInfo::Unknown, { 4 });
}

/// Test an instance-at-offset-0 loop with a pointer edge
BOOST_AUTO_TEST_CASE(CollapseInstanceAtOffset0SCC_instance0) {
  dla::LayoutTypeSystem TS;

  // Build TS
  LTSN *Root = createRoot(TS);
  LTSN *Node1 = addInstanceAtOffset(TS, Root, 0, 0);
  LTSN *Node2 = addInstanceAtOffset(TS, Root, 0, 0);
  LTSN *Node3 = addInstanceAtOffset(TS, Node2, 0, 0);
  TS.addInstanceLink(Node3, Root, OffsetExpression{});
  LTSN *Node4 = addInstanceAtOffset(TS, Node1, 0, 0);

  LTSN *PtrNode = createRoot(TS);
  TS.addPointerLink(Node4, PtrNode);

  runStep<dla::CollapseInstanceAtOffset0SCC>(TS);
  // Check that instance-at-offset-0 loops have been collapsed
  revng_check(TS.getNumLayouts() == 4);
  revng_check(llvm::is_contained(TS.getLayoutsRange(), Node3));
  revng_check(llvm::is_contained(TS.getLayoutsRange(), Node1));
  revng_check(llvm::is_contained(TS.getLayoutsRange(), Node4));
  revng_check(llvm::is_contained(TS.getLayoutsRange(), PtrNode));
  revng_check(Node3->Successors.size() == 1);
  // Check that the pointer edge is still alive
  const auto &[Child, Tag] = *(llvm::children_edges<LTSN *>(Node4).begin());
  revng_check(Child == PtrNode);
  revng_check(Tag->getKind() == dla::TypeLinkTag::LK_Pointer);

  // Check Eq Classes
  dla::VectEqClasses &Eq = TS.getEqClasses();
  revng_check(Eq.getNumElements() == 6);
  revng_check(Eq.getNumClasses() == 4);
  checkNode(TS, Node3, 0, InterferingChildrenInfo::Unknown, { 0, 2, 3 });
  checkNode(TS, Node1, 0, InterferingChildrenInfo::Unknown, { 1 });
  checkNode(TS, Node4, 0, InterferingChildrenInfo::Unknown, { 4 });
  checkNode(TS, PtrNode, 0, InterferingChildrenInfo::Unknown, { 5 });
}

/// Test an instance-at-offset-0 CC with a backward
/// instance-at-offset-nonzero
BOOST_AUTO_TEST_CASE(CollapseInstanceSCC_instancenon0) {
  dla::LayoutTypeSystem TS;

  // Build TS
  LTSN *Root = createRoot(TS);
  LTSN *Node1 = addInstanceAtOffset(TS, Root, 0, 0);
  LTSN *Node2 = addInstanceAtOffset(TS, Root, 0, 0);
  LTSN *Node3 = addInstanceAtOffset(TS, Node2, 0, 0);
  TS.addInstanceLink(Node3, Root, OffsetExpression{ 8 });
  LTSN *Node4 = addInstanceAtOffset(TS, Node1, 0, 16);

  LTSN *PtrNode = createRoot(TS);
  TS.addPointerLink(Node4, PtrNode);

  // Run step
  runStep<dla::CollapseInstanceAtOffset0SCC>(TS);

  // Check that no node has been collapsed
  revng_check(TS.getNumLayouts() == 6);

  // Check that the pointer edge is still alive
  const auto &[Child, Tag] = *(llvm::children_edges<LTSN *>(Node4).begin());
  revng_check(Child == PtrNode);
  revng_check(Tag->getKind() == dla::TypeLinkTag::LK_Pointer);

  // Check that the instance back-edge has been removed
  revng_check(Node3->Successors.size() == 0);

  // Check Eq Classes
  dla::VectEqClasses &Eq = TS.getEqClasses();
  revng_check(Eq.getNumElements() == 6);
  revng_check(Eq.getNumClasses() == 6);
}

// ----------------- PruneLayoutNodesWithoutLayout ------

/// Test that branches without sized leaves are pruned
BOOST_AUTO_TEST_CASE(PruneLayoutNodesWithoutLayout_basic) {
  dla::LayoutTypeSystem TS;

  // Build TS
  LTSN *Root = createRoot(TS);
  std::vector<LTSN *> Level0 = {
    addInstanceAtOffset(TS, Root, /*offset=*/0, /*size=*/0),
    addInstanceAtOffset(TS, Root, /*offset=*/0, /*size=*/0)
  };
  std::vector<LTSN *> Level1 = {
    addInstanceAtOffset(TS, Level0[0], /*offset=*/0, /*size=*/0),
    addInstanceAtOffset(TS, Level0[0], /*offset=*/0, /*size=*/0),
    addInstanceAtOffset(TS, Level0[1], /*offset=*/0, /*size=*/0),
    addInstanceAtOffset(TS, Level0[1], /*offset=*/0, /*size=*/0)
  };
  std::vector<LTSN *> Leaves = {
    addInstanceAtOffset(TS, Level1[0], /*offset=*/0, /*size=*/8),
    addInstanceAtOffset(TS, Level1[1], /*offset=*/0, /*size=*/8),
    addInstanceAtOffset(TS, Level1[2], /*offset=*/0, /*size=*/0),
    addInstanceAtOffset(TS, Level1[3], /*offset=*/0, /*size=*/0)
  };
  // Add pointers
  std::vector<LTSN *> PtrNodes;
  for (LTSN *Leaf : Leaves) {
    LTSN *PtrNode = createRoot(TS);
    // PtrNode->Size = 8U;
    TS.addPointerLink(Leaf, PtrNode);
    PtrNodes.push_back(PtrNode);
  }

  // Run step
  runStep<dla::PruneLayoutNodesWithoutLayout>(TS);

  // Check final tree
  revng_check(TS.getNumLayouts() == 6);
  revng_check(Root->Successors.size() == 1);
  revng_check(llvm::is_contained(llvm::children<LTSN *>(Root), Level0[0]));
  revng_check(not llvm::is_contained(llvm::children<LTSN *>(Root), Level0[1]));

  revng_check(Level0[0]->Successors.size() == 2);
  revng_check(llvm::is_contained(llvm::children<LTSN *>(Level0[0]), Level1[0]));
  revng_check(llvm::is_contained(llvm::children<LTSN *>(Level0[0]), Level1[1]));

  revng_check(Level1[0]->Successors.size() == 1);
  revng_check(llvm::is_contained(llvm::children<LTSN *>(Level1[0]), Leaves[0]));
  revng_check(Level1[1]->Successors.size() == 1);
  revng_check(llvm::is_contained(llvm::children<LTSN *>(Level1[1]), Leaves[1]));

  revng_check(isLeaf(Leaves[0]) and isLeaf(Leaves[1]));

  // Check Eq Classes
  dla::VectEqClasses &Eq = TS.getEqClasses();
  revng_check(Eq.getNumElements() == 15);
  revng_check(Eq.getNumClasses() == 7);

  // All leaves should have been removed
  std::vector<unsigned> RemovedIDs = { 2, 5, 6, 9, 10, 11, 12, 13, 14 };
  for (auto ID : RemovedIDs)
    revng_check(Eq.isRemoved(ID));
}

// ----------------- CollapseSingleChild ----------------

/// Test nominal case with one parent and one instance child at offset 0
BOOST_AUTO_TEST_CASE(CollapseSingleChild_offsetZero) {
  dla::LayoutTypeSystem TS;

  // Build TS
  LTSN *Parent = createRoot(TS, 8U);
  /*LTSN *Child =*/addInstanceAtOffset(TS,
                                       Parent,
                                       /*offset=*/0U,
                                       /*size=*/8U);

  // Run step
  dla::StepManager SM;
  revng_check(SM.addStep<CollapseEqualitySCC>());
  revng_check(SM.addStep<CollapseInstanceAtOffset0SCC>());
  revng_check(SM.addStep<PruneLayoutNodesWithoutLayout>());
  revng_check(SM.addStep<ComputeUpperMemberAccesses>());
  revng_check(SM.addStep<CollapseSingleChild>());
  SM.run(TS);

  // Compress the equivalence classes
  dla::VectEqClasses &Eq = TS.getEqClasses();
  Eq.compress();

  // Check graph
  revng_check(TS.getNumLayouts() == 1);
  checkNode(TS, Parent, 8, InterferingChildrenInfo::Unknown, { 0, 1 });
}

/// Test we don't collapse if the size of the parent is different from the
/// child.
BOOST_AUTO_TEST_CASE(CollapseSingleChild_offsetZero_expected_dontcollapse) {
  dla::LayoutTypeSystem TS;

  // Build TS
  LTSN *Parent = createRoot(TS, 10U);
  LTSN *Child = addInstanceAtOffset(TS,
                                    Parent,
                                    /*offset=*/0U,
                                    /*size=*/8U);

  // Run step
  dla::StepManager SM;
  revng_check(SM.addStep<CollapseEqualitySCC>());
  revng_check(SM.addStep<CollapseInstanceAtOffset0SCC>());
  revng_check(SM.addStep<PruneLayoutNodesWithoutLayout>());
  revng_check(SM.addStep<ComputeUpperMemberAccesses>());
  revng_check(SM.addStep<CollapseSingleChild>());
  SM.run(TS);

  // Compress the equivalence classes
  dla::VectEqClasses &Eq = TS.getEqClasses();
  Eq.compress();

  // Check graph
  revng_check(TS.getNumLayouts() == 2);
  checkNode(TS, Parent, 10, InterferingChildrenInfo::Unknown, { 0 });
  checkNode(TS, Child, 8, InterferingChildrenInfo::Unknown, { 1 });
}

/// Test the case where there is only one child but with offset > 0
BOOST_AUTO_TEST_CASE(CollapseSingleChild_offsetNonZero) {
  dla::LayoutTypeSystem TS;

  // Build TS
  LTSN *Parent = createRoot(TS, 16U);
  LTSN *Child = addInstanceAtOffset(TS,
                                    Parent,
                                    /*offset=*/8U,
                                    /*size=*/8U);

  // Run step
  dla::StepManager SM;
  revng_check(SM.addStep<CollapseEqualitySCC>());
  revng_check(SM.addStep<CollapseInstanceAtOffset0SCC>());
  revng_check(SM.addStep<PruneLayoutNodesWithoutLayout>());
  revng_check(SM.addStep<ComputeUpperMemberAccesses>());
  revng_check(SM.addStep<CollapseSingleChild>());
  SM.run(TS);

  // Compress the equivalence classes
  dla::VectEqClasses &Eq = TS.getEqClasses();
  Eq.compress();

  // Check graph
  revng_check(TS.getNumLayouts() == 2);
  checkNode(TS, Parent, 16, InterferingChildrenInfo::Unknown, { 0 });
  checkNode(TS, Child, 8, InterferingChildrenInfo::Unknown, { 1 });
}

/// Test the case in which a node has many children (should not collapse)
BOOST_AUTO_TEST_CASE(CollapseSingleChild_multiChild) {
  dla::LayoutTypeSystem TS;

  // Build TS
  LTSN *Parent = createRoot(TS, 16U);
  LTSN *Child1 = addInstanceAtOffset(TS,
                                     Parent,
                                     /*offset=*/0U,
                                     /*size=*/8U);
  addInstanceAtOffset(TS,
                      Child1,
                      /*offset=*/0U,
                      /*size=*/8U);
  LTSN *Child2 = addInstanceAtOffset(TS,
                                     Parent,
                                     /*offset=*/8U,
                                     /*size=*/8U);
  addInstanceAtOffset(TS,
                      Child2,
                      /*offset=*/0U,
                      /*size=*/8U);

  // Run step
  dla::StepManager SM;
  revng_check(SM.addStep<CollapseEqualitySCC>());
  revng_check(SM.addStep<CollapseInstanceAtOffset0SCC>());
  revng_check(SM.addStep<PruneLayoutNodesWithoutLayout>());
  revng_check(SM.addStep<ComputeUpperMemberAccesses>());
  revng_check(SM.addStep<CollapseSingleChild>());
  SM.run(TS);

  // Compress the equivalence classes
  dla::VectEqClasses &Eq = TS.getEqClasses();
  Eq.compress();

  // Check graph
  revng_check(TS.getNumLayouts() == 3);
  checkNode(TS, Parent, 16, InterferingChildrenInfo::Unknown, { 0 });
  checkNode(TS, Child1, 8, InterferingChildrenInfo::Unknown, { 1, 2 });
  checkNode(TS, Child2, 8, InterferingChildrenInfo::Unknown, { 3, 4 });
}

/// Test the case in which there are multiple levels of single-childs to
/// be collapsed
BOOST_AUTO_TEST_CASE(CollapseSingleChild_multiLevel) {
  dla::LayoutTypeSystem TS;

  // Build TS
  LTSN *Level0 = createRoot(TS, 8U);
  LTSN *Level1 = addInstanceAtOffset(TS,
                                     Level0,
                                     /*offset=*/0U,
                                     /*size=*/8U);
  LTSN *Level2 = addInstanceAtOffset(TS,
                                     Level1,
                                     /*offset=*/0U,
                                     /*size=*/8U);
  LTSN *Level3 = addInstanceAtOffset(TS,
                                     Level2,
                                     /*offset=*/0U,
                                     /*size=*/8U);
  /*LTSN *Level4 = */ addInstanceAtOffset(TS,
                                          Level3,
                                          /*offset=*/0U,
                                          /*size=*/8U);

  // Run step
  dla::StepManager SM;
  revng_check(SM.addStep<CollapseEqualitySCC>());
  revng_check(SM.addStep<CollapseInstanceAtOffset0SCC>());
  revng_check(SM.addStep<PruneLayoutNodesWithoutLayout>());
  revng_check(SM.addStep<ComputeUpperMemberAccesses>());
  revng_check(SM.addStep<CollapseSingleChild>());
  SM.run(TS);

  // Compress the equivalence classes
  dla::VectEqClasses &Eq = TS.getEqClasses();
  Eq.compress();

  // Check graph
  revng_check(TS.getNumLayouts() == 1);
  checkNode(TS, Level0, 8, InterferingChildrenInfo::Unknown, { 0, 1, 2, 3, 4 });
}

// ----------------- ComputeUpperMemberAccesses ---------

/// Test member access computation
BOOST_AUTO_TEST_CASE(ComputeUpperMemberAccesses_basic) {
  dla::LayoutTypeSystem TS;

  // Build TS
  LTSN *Root = createRoot(TS);
  Root->Size = 0U;

  LTSN *Child1 = createRoot(TS);
  Child1->Size = 8U;
  TS.addInstanceLink(Root, Child1, OffsetExpression{});

  LTSN *Child2 = createRoot(TS);
  Child2->Size = 8U;
  OffsetExpression MultiOE;
  MultiOE.Offset = 10U;
  MultiOE.Strides = { 10U };
  MultiOE.TripCounts = { 3U };
  TS.addInstanceLink(Root, Child2, std::move(MultiOE));

  LTSN *Child3 = createRoot(TS);
  Child3->Size = 16U;
  OffsetExpression SingleOE;
  SingleOE.Offset = 30U;
  TS.addInstanceLink(Root, Child3, std::move(SingleOE));

  LTSN *Root2 = createRoot(TS);
  LTSN *PtrNode = createRoot(TS);
  PtrNode->Size = 8U;
  TS.addInstanceLink(Root2, PtrNode, OffsetExpression{});

  // Add pointer edge
  TS.addPointerLink(PtrNode, Root);

  // Run step
  dla::StepManager SM;
  revng_check(SM.addStep<CollapseEqualitySCC>());
  revng_check(SM.addStep<CollapseInstanceAtOffset0SCC>());
  revng_check(SM.addStep<PruneLayoutNodesWithoutLayout>());
  revng_check(SM.addStep<ComputeUpperMemberAccesses>());
  SM.run(TS);
  // Compress the equivalence classes
  dla::VectEqClasses &Eq = TS.getEqClasses();
  Eq.compress();

  // Check remaining nodes
  revng_check(TS.getNumLayouts() == 6);
  // Check edges
  unsigned NInstance = 0U;
  for (auto &[Child, Tag] : llvm::children_edges<LTSN *>(Root)) {
    switch (Tag->getKind()) {
    case TypeLinkTag::LK_Instance:
      NInstance++;
      break;
    default:
      revng_check(false);
    }
  }
  revng_check(NInstance == 3);
  // Check size
  revng_check(Root->Size == 46);
  revng_check(Root2->Size == 8);

  // Check Eq Classes
  revng_check(Eq.getNumElements() == 6);
  revng_check(Eq.getNumClasses() == 6);
  revng_check(not Eq.isRemoved(PtrNode->ID));
}

// ----------------- ComputeNonInterferingComponents ----

/// Test union nested inside a struct
BOOST_AUTO_TEST_CASE(ComputeNonInterferingComponents_basic) {
  dla::LayoutTypeSystem TS;

  // Build TS
  LTSN *Root = createRoot(TS);
  Root->Size = 0U;

  LTSN *Child1 = createRoot(TS);
  Child1->Size = 8U;
  TS.addInstanceLink(Root, Child1, OffsetExpression{});

  LTSN *Child2 = createRoot(TS);
  Child2->Size = 8U;
  OffsetExpression MultiOE;
  MultiOE.Offset = 10U;
  MultiOE.Strides = { 10U };
  MultiOE.TripCounts = { 3U };
  TS.addInstanceLink(Root, Child2, std::move(MultiOE));

  LTSN *Child3 = createRoot(TS);
  Child3->Size = 16U;
  OffsetExpression SingleOE;
  SingleOE.Offset = 30U;
  TS.addInstanceLink(Root, Child3, std::move(SingleOE));

  LTSN *Root2 = createRoot(TS);
  LTSN *PtrNode = createRoot(TS);
  PtrNode->Size = 8U;
  TS.addInstanceLink(Root2, PtrNode, OffsetExpression{});
  TS.addPointerLink(PtrNode, Root);
  LTSN *UnionNode = addInstanceAtOffset(TS, Root2, 0U, 8U);

  // Run step
  ExpensiveChecks = true;
  dla::StepManager SM;
  revng_check(SM.addStep<CollapseEqualitySCC>());
  revng_check(SM.addStep<CollapseInstanceAtOffset0SCC>());
  revng_check(SM.addStep<PruneLayoutNodesWithoutLayout>());
  revng_check(SM.addStep<ComputeUpperMemberAccesses>());
  revng_check(SM.addStep<CollapseSingleChild>());
  revng_check(SM.addStep<ComputeNonInterferingComponents>());
  SM.run(TS);
  // Compress the equivalence classes
  dla::VectEqClasses &Eq = TS.getEqClasses();
  Eq.compress();

  // Check remaining nodes
  revng_check(TS.getNumLayouts() == 8);
  // Check edges
  unsigned NInstance = 0U;
  for (auto &[Child, Tag] : llvm::children_edges<LTSN *>(Root)) {
    switch (Tag->getKind()) {
    case TypeLinkTag::LK_Instance:
      NInstance++;
      break;
    default:
      revng_check(false);
    }
  }
  revng_check(NInstance == 2);
  // Check size
  revng_check(Root->Size == 46);
  revng_check(Root2->Size == 8);
  revng_check(Root->InterferingInfo = AllChildrenAreNonInterfering);
  revng_check(Child1->InterferingInfo = AllChildrenAreNonInterfering);
  revng_check(Child2->InterferingInfo = AllChildrenAreNonInterfering);
  revng_check(Root2->InterferingInfo = AllChildrenAreInterfering);
  revng_check(PtrNode->InterferingInfo = AllChildrenAreNonInterfering);
  revng_check(UnionNode->InterferingInfo = AllChildrenAreNonInterfering);
  // Check new node
  const auto &[FinalChild1, Tag1] = *(Child2->Predecessors.begin());
  const auto &[FinalChild2, Tag2] = *(Child3->Predecessors.begin());
  revng_check(Tag1->getOffsetExpr().Offset == 0U);
  revng_check(Tag2->getOffsetExpr().Offset == 20U);

  revng_check(FinalChild1 == FinalChild2);

  // Check Eq Classes
  revng_check(Eq.getNumElements() == 8);
  revng_check(Eq.getNumClasses() == 8);
  revng_check(not Eq.isRemoved(PtrNode->ID));
}

// ----------------- Deduplicate Union Fields --------------

BOOST_AUTO_TEST_CASE(DeduplicateFields_basic) {
  dla::LayoutTypeSystem TS;

  // Build TS
  LTSN *NodeA = createRoot(TS);
  LTSN *NodeB = addInstanceAtOffset(TS, NodeA, /*offset=*/0, /*size=*/0);
  /*LTSN *NodeD =*/addInstanceAtOffset(TS, NodeB, /*offset=*/0, /*size=*/8);
  /*LTSN *NodeE =*/addInstanceAtOffset(TS, NodeB, /*offset=*/8, /*size=*/8);

  LTSN *NodeC = addInstanceAtOffset(TS, NodeA, /*offset=*/0, /*size=*/16);
  LTSN *NodeF = addInstanceAtOffset(TS, NodeC, /*offset=*/0, /*size=*/8);
  LTSN *NodeG = addInstanceAtOffset(TS, NodeC, /*offset=*/8, /*size=*/8);

  LTSN *Node1 = addInstanceAtOffset(TS, NodeA, /*offset=*/0, /*size=*/12);
  LTSN *Node2 = addInstanceAtOffset(TS, Node1, /*offset=*/4, /*size=*/8);
  LTSN *Node3 = addInstanceAtOffset(TS, Node2, /*offset=*/0, /*size=*/4);
  LTSN *Node4 = addInstanceAtOffset(TS, Node2, /*offset=*/4, /*size=*/4);

  // Run steps
  ExpensiveChecks = true;
  dla::StepManager SM;
  revng_check(SM.addStep<CollapseEqualitySCC>());
  revng_check(SM.addStep<CollapseInstanceAtOffset0SCC>());
  revng_check(SM.addStep<PruneLayoutNodesWithoutLayout>());
  revng_check(SM.addStep<ComputeUpperMemberAccesses>());
  revng_check(SM.addStep<CollapseSingleChild>());
  revng_check(SM.addStep<DeduplicateFields>());
  revng_check(SM.addStep<ComputeNonInterferingComponents>());

  SM.run(TS);

  // Compress the equivalence classes
  dla::VectEqClasses &Eq = TS.getEqClasses();
  Eq.compress();

  // Check TS
  revng_check(TS.getNumLayouts() == 7);
  checkNode(TS, NodeA, 16, AllChildrenAreInterfering, { 0 });
  checkNode(TS, NodeC, 16, AllChildrenAreNonInterfering, { 1, 4 });
  checkNode(TS, NodeF, 8, AllChildrenAreNonInterfering, { 2, 5 });
  checkNode(TS, NodeG, 8, AllChildrenAreNonInterfering, { 3, 6 });
  checkNode(TS, Node1, 8, AllChildrenAreNonInterfering, { 7, 8 });
  checkNode(TS, Node3, 4, AllChildrenAreNonInterfering, { 9 });
  checkNode(TS, Node4, 4, AllChildrenAreNonInterfering, { 10 });
}

BOOST_AUTO_TEST_CASE(DeduplicateFields_diamond) {
  dla::LayoutTypeSystem TS;

  // Build TS
  LTSN *NodeA = createRoot(TS);
  LTSN *NodeB = addInstanceAtOffset(TS, NodeA, /*offset=*/0, /*size=*/0);
  NodeB->Size = 8;
  /*LTSN *NodeC =*/addInstanceAtOffset(TS, NodeA, /*offset=*/0, /*size=*/8);
  LTSN *NodeD = addInstanceAtOffset(TS, NodeA, /*offset=*/0, /*size=*/0);
  LTSN *NodeE = addInstanceAtOffset(TS, NodeA, /*offset=*/0, /*size=*/0);
  LTSN *NodeF = addInstanceAtOffset(TS, NodeA, /*offset=*/0, /*size=*/0);
  LTSN *NodeG = addInstanceAtOffset(TS, NodeA, /*offset=*/0, /*size=*/0);

  LTSN *NodeH = addInstanceAtOffset(TS, NodeD, /*offset=*/0, /*size=*/8);
  OffsetExpression OE{};
  OE.Offset = 0;
  TS.addInstanceLink(NodeE, NodeH, std::move(OE));

  LTSN *NodeI = addInstanceAtOffset(TS, NodeF, /*offset=*/0, /*size=*/8);
  OffsetExpression OE2{};
  OE2.Offset = 0;
  TS.addInstanceLink(NodeG, NodeI, std::move(OE2));

  // Run steps
  ExpensiveChecks = true;
  dla::StepManager SM;
  revng_check(SM.addStep<CollapseEqualitySCC>());
  revng_check(SM.addStep<CollapseInstanceAtOffset0SCC>());
  revng_check(SM.addStep<PruneLayoutNodesWithoutLayout>());
  revng_check(SM.addStep<ComputeUpperMemberAccesses>());
  revng_check(SM.addStep<CollapseSingleChild>());
  revng_check(SM.addStep<DeduplicateFields>());
  revng_check(SM.addStep<ComputeNonInterferingComponents>());

  SM.run(TS);

  // Compress the equivalence classes
  dla::VectEqClasses &Eq = TS.getEqClasses();
  Eq.compress();

  // Check TS
  revng_check(TS.getNumLayouts() == 1);
  checkNode(TS,
            NodeA,
            8,
            AllChildrenAreNonInterfering,
            { 0, 1, 2, 3, 4, 5, 6, 7, 8 });
}

BOOST_AUTO_TEST_CASE(DeduplicateFields_commonNodeSymmetric) {
  dla::LayoutTypeSystem TS;

  // Build TS
  LTSN *NodeUnion = createRoot(TS);
  LTSN *NodeA = addInstanceAtOffset(TS, NodeUnion, /*offset=*/0, /*size=*/0);
  LTSN *NodeB = addInstanceAtOffset(TS, NodeA, /*offset=*/0, /*size=*/8);
  LTSN *NodeC = addInstanceAtOffset(TS, NodeA, /*offset=*/0, /*size=*/0);
  /*LTSN *NodeD =*/addInstanceAtOffset(TS, NodeC, /*offset=*/8, /*size=*/8);

  LTSN *NodeA1 = addInstanceAtOffset(TS, NodeUnion, /*offset=*/0, /*size=*/0);
  LTSN *NodeC1 = addInstanceAtOffset(TS, NodeA1, /*offset=*/0, /*size=*/0);
  /*LTSN *NodeD1 =*/addInstanceAtOffset(TS, NodeC1, /*offset=*/8, /*size=*/8);
  OffsetExpression OE{};
  OE.Offset = 0;
  TS.addInstanceLink(NodeA1, NodeB, std::move(OE));

  // Run steps
  ExpensiveChecks = true;
  dla::StepManager SM;
  revng_check(SM.addStep<CollapseEqualitySCC>());
  revng_check(SM.addStep<CollapseInstanceAtOffset0SCC>());
  revng_check(SM.addStep<PruneLayoutNodesWithoutLayout>());
  revng_check(SM.addStep<ComputeUpperMemberAccesses>());
  revng_check(SM.addStep<CollapseSingleChild>());
  revng_check(SM.addStep<DeduplicateFields>());
  revng_check(SM.addStep<ComputeNonInterferingComponents>());

  SM.run(TS);

  // Compress the equivalence classes
  dla::VectEqClasses &Eq = TS.getEqClasses();
  Eq.compress();

  // Check TS
  revng_check(TS.getNumLayouts() == 3);
  checkNode(TS, NodeUnion, 16, AllChildrenAreNonInterfering, { 0, 1, 5 });
  checkNode(TS, NodeB, 8, AllChildrenAreNonInterfering, { 2 });
  checkNode(TS, NodeC1, 8, AllChildrenAreNonInterfering, { 3, 4, 6, 7 });
}

BOOST_AUTO_TEST_CASE(DeduplicateFields_commonNodeAsymmetric) {
  dla::LayoutTypeSystem TS;

  // Build TS
  LTSN *NodeUnion = createRoot(TS);
  LTSN *NodeA = addInstanceAtOffset(TS, NodeUnion, /*offset=*/0, /*size=*/0);
  /*LTSN *NodeB =*/addInstanceAtOffset(TS, NodeA, /*offset=*/0, /*size=*/8);
  LTSN *NodeC = addInstanceAtOffset(TS, NodeA, /*offset=*/0, /*size=*/0);
  LTSN *NodeD = addInstanceAtOffset(TS, NodeC, /*offset=*/4, /*size=*/8);

  LTSN *NodeA1 = addInstanceAtOffset(TS, NodeUnion, /*offset=*/0, /*size=*/0);
  LTSN *NodeC1 = addInstanceAtOffset(TS, NodeA1, /*offset=*/0, /*size=*/0);
  /*LTSN *NodeD1 =*/addInstanceAtOffset(TS, NodeC1, /*offset=*/4, /*size=*/8);
  OffsetExpression OE{};
  OE.Offset = 0;
  TS.addInstanceLink(NodeA1, NodeD, std::move(OE));

  // Run steps
  ExpensiveChecks = true;
  dla::StepManager SM;
  revng_check(SM.addStep<CollapseEqualitySCC>());
  revng_check(SM.addStep<CollapseInstanceAtOffset0SCC>());
  revng_check(SM.addStep<PruneLayoutNodesWithoutLayout>());
  revng_check(SM.addStep<ComputeUpperMemberAccesses>());
  revng_check(SM.addStep<CollapseSingleChild>());
  revng_check(SM.addStep<DeduplicateFields>());
  revng_check(SM.addStep<ComputeNonInterferingComponents>());

  SM.run(TS);

  // Compress the equivalence classes
  dla::VectEqClasses &Eq = TS.getEqClasses();
  Eq.compress();

  // Check TS
  revng_check(TS.getNumLayouts() == 2);
  checkNode(TS, NodeUnion, 12, AllChildrenAreInterfering, { 0, 1, 5 });
  checkNode(TS, NodeC1, 8, AllChildrenAreNonInterfering, { 2, 3, 4, 6, 7 });
}

BOOST_AUTO_TEST_CASE(DeduplicateFields_commonNodeAsymmetricCollapse) {
  dla::LayoutTypeSystem TS;

  // Build TS
  LTSN *NodeUnion = createRoot(TS);
  LTSN *NodeA = addInstanceAtOffset(TS, NodeUnion, /*offset=*/0, /*size=*/0);
  LTSN *NodeB = addInstanceAtOffset(TS, NodeA, /*offset=*/0, /*size=*/8);
  LTSN *NodeC = addInstanceAtOffset(TS, NodeA, /*offset=*/0, /*size=*/10);
  LTSN *NodeD = addInstanceAtOffset(TS, NodeC, /*offset=*/0, /*size=*/8);

  LTSN *NodeA1 = addInstanceAtOffset(TS, NodeUnion, /*offset=*/0, /*size=*/0);
  LTSN *NodeC1 = addInstanceAtOffset(TS, NodeA1, /*offset=*/0, /*size=*/0);
  /* LTSN *NodeD1 = */ addInstanceAtOffset(TS,
                                           NodeC1,
                                           /*offset=*/0,
                                           /*size=*/8);
  OffsetExpression OE{};
  OE.Offset = 0;
  TS.addInstanceLink(NodeA1, NodeD, std::move(OE));

  // Run steps
  ExpensiveChecks = true;
  dla::StepManager SM;
  revng_check(SM.addStep<CollapseEqualitySCC>());
  revng_check(SM.addStep<CollapseInstanceAtOffset0SCC>());
  revng_check(SM.addStep<PruneLayoutNodesWithoutLayout>());
  revng_check(SM.addStep<ComputeUpperMemberAccesses>());
  revng_check(SM.addStep<CollapseSingleChild>());
  revng_check(SM.addStep<DeduplicateFields>());
  revng_check(SM.addStep<ComputeNonInterferingComponents>());

  SM.run(TS);

  // Compress the equivalence classes
  dla::VectEqClasses &Eq = TS.getEqClasses();
  Eq.compress();

  // Check TS
  revng_check(TS.getNumLayouts() == 5);
  checkNode(TS, NodeUnion, 10, AllChildrenAreInterfering, { 0 });
  checkNode(TS, NodeA, 10, AllChildrenAreInterfering, { 1 });
  checkNode(TS, NodeB, 8, AllChildrenAreNonInterfering, { 2 });
  checkNode(TS, NodeC, 10, AllChildrenAreNonInterfering, { 3 });
  checkNode(TS, NodeA1, 8, AllChildrenAreNonInterfering, { 4, 5, 6, 7 });
}

// ----------------- ArrangeAccessesHierarchically ----------------

// Runs the steps ArrangeAccessesHierarchically depends on, then the step
// itself. ExpensiveChecks is enabled, so the verifyDAG() assertions guarding
// the beginning and the end of the step are active.
static void runArrangeAccessesHierarchically(LayoutTypeSystem &TS) {
  ExpensiveChecks = true;

  dla::StepManager SM;
  revng_check(SM.addStep<CollapseEqualitySCC>());
  revng_check(SM.addStep<CollapseInstanceAtOffset0SCC>());
  revng_check(SM.addStep<PruneLayoutNodesWithoutLayout>());
  revng_check(SM.addStep<ComputeUpperMemberAccesses>());
  revng_check(SM.addStep<DecomposeStridedEdges>());
  revng_check(SM.addStep<ArrangeAccessesHierarchically>());
  SM.run(TS);

  dla::VectEqClasses &Eq = TS.getEqClasses();
  Eq.compress();
}

/// Two edges describing the same bytes but ending on different nodes.
///
/// Parent reaches ChildA through a plain edge and ChildB through a strided one,
/// both at offset 0. getFieldSize spans the whole array for the strided edge
/// (3 * 16 + 8 = 56 bytes) rather than the 8-byte node, so the plain edge looks
/// contained in the strided one. Projected into one element of the strided edge
/// though, both are (offset 0, size 8), and ChildB is itself 8 bytes: the two
/// edges describe the same bytes, so neither is nested in the other.
///
/// Pushing one through the other regardless makes ChildB a parent of ChildA.
/// ChildA already reaches ChildB, so that closes a loop, and a loop here is
/// what later makes the model type construction recurse forever.
BOOST_AUTO_TEST_CASE(ArrangeAccessesHierarchically_sameBytesDifferentNodes) {
  dla::LayoutTypeSystem TS;

  // Build TS
  LTSN *Parent = createRoot(TS, 56U);
  LTSN *ChildA = addInstanceAtOffset(TS, Parent, /*offset=*/0U, /*size=*/8U);
  LTSN *ChildB = createRoot(TS, 8U);
  addStridedInstance(TS,
                     Parent,
                     ChildB,
                     /*offset=*/0U,
                     /*stride=*/16U,
                     /*tripCount=*/4U);

  // ChildA already reaches ChildB, so making ChildB a parent of ChildA would
  // close a loop.
  TS.addInstanceLink(ChildA, ChildB, OffsetExpression{});

  // A child reached only by Parent through a single plain edge is volatile, and
  // would be merged into Parent before any of this is looked at. A second
  // parent pins ChildA in place. ChildB is already pinned by its strided edge.
  LTSN *OtherParent = createRoot(TS, 8U);
  TS.addInstanceLink(OtherParent, ChildA, OffsetExpression{});

  // Neither child may be a leaf, otherwise the two edges are not comparable.
  addInstanceAtOffset(TS, ChildA, /*offset=*/0U, /*size=*/8U);
  addInstanceAtOffset(TS, ChildB, /*offset=*/0U, /*size=*/8U);

  runArrangeAccessesHierarchically(TS);

  // Both edges are still hanging off Parent, and ChildB has not become a
  // parent of ChildA.
  revng_check(countInstanceEdges(Parent, ChildA) == 1);
  revng_check(countInstanceEdges(Parent, ChildB) == 1);
  revng_check(countInstanceEdges(ChildB, ChildA) == 0);
  revng_check(countInstanceEdges(ChildA, ChildB) == 1);
}

/// The same shape, but both edges end on the same node.
///
/// Here the plain edge really is redundant with the first element of the
/// strided one, so the step drops it. This is intentionally left alone by the
/// check that handles the case above, and adding a link would be a no-op
/// anyway, since a node cannot be linked to itself.
BOOST_AUTO_TEST_CASE(ArrangeAccessesHierarchically_sameBytesSameNode) {
  dla::LayoutTypeSystem TS;

  // Build TS
  LTSN *Parent = createRoot(TS, 56U);
  LTSN *Child = addInstanceAtOffset(TS, Parent, /*offset=*/0U, /*size=*/8U);
  addStridedInstance(TS,
                     Parent,
                     Child,
                     /*offset=*/0U,
                     /*stride=*/16U,
                     /*tripCount=*/4U);

  // Child must not be a leaf, otherwise the two edges are not comparable.
  LTSN *Leaf = addInstanceAtOffset(TS, Child, /*offset=*/0U, /*size=*/8U);

  runArrangeAccessesHierarchically(TS);

  // The plain edge has been dropped and the strided one survives.
  revng_check(countInstanceEdges(Parent, Child) == 1);
  for (const auto &[Successor, Tag] : Parent->Successors)
    if (Successor == Child)
      revng_check(Tag->getOffsetExpr().Strides.size() == 1);

  // Child has not been made a child of itself.
  revng_check(countInstanceEdges(Child, Child) == 0);

  revng_check(Leaf != nullptr);
}

/// Two edges describing the same bytes, ending on different nodes, but with no
/// path from the inner one to the outer one.
///
/// This is the same shape as
/// ArrangeAccessesHierarchically_sameBytesDifferentNodes, except that ChildA
/// does not reach ChildB. Pushing the plain edge through the strided one makes
/// ChildB a parent of ChildA, which here closes nothing, so the push is
/// expected to go through. Declining it whenever two edges describe the same
/// bytes would needlessly give up a valid rearrangement.
BOOST_AUTO_TEST_CASE(ArrangeAccessesHierarchically_sameBytesNoLoop) {
  dla::LayoutTypeSystem TS;

  // Build TS
  LTSN *Parent = createRoot(TS, 56U);
  LTSN *ChildA = addInstanceAtOffset(TS, Parent, /*offset=*/0U, /*size=*/8U);
  LTSN *ChildB = createRoot(TS, 8U);
  addStridedInstance(TS,
                     Parent,
                     ChildB,
                     /*offset=*/0U,
                     /*stride=*/16U,
                     /*tripCount=*/4U);

  // Deliberately no edge from ChildA to ChildB here.

  // A child reached only by Parent through a single plain edge is volatile, and
  // would be merged into Parent before any of this is looked at. A second
  // parent pins ChildA in place. ChildB is already pinned by its strided edge.
  LTSN *OtherParent = createRoot(TS, 8U);
  TS.addInstanceLink(OtherParent, ChildA, OffsetExpression{});

  // Neither child may be a leaf, otherwise the two edges are not comparable.
  addInstanceAtOffset(TS, ChildA, /*offset=*/0U, /*size=*/8U);
  addInstanceAtOffset(TS, ChildB, /*offset=*/0U, /*size=*/8U);

  runArrangeAccessesHierarchically(TS);

  // The push went through: ChildA now hangs off ChildB instead of Parent.
  revng_check(countInstanceEdges(ChildB, ChildA) == 1);
  revng_check(countInstanceEdges(Parent, ChildA) == 0);
  revng_check(countInstanceEdges(Parent, ChildB) == 1);
}

/// Two pushes in the same batch, each of which is fine on its own, but which
/// together close a loop.
///
/// Parent reaches both ChildA and ChildB through a plain and a strided edge at
/// the same offset. That makes two pushes comparable:
///
///   the plain edge to ChildA fits in the strided edge to ChildB -> adds B -> A
///   the plain edge to ChildB fits in the strided edge to ChildA -> adds A -> B
///
/// Neither edge exists while the pushes are being decided, so a loop check
/// performed at that point sees nothing to complain about for either of them.
/// The edges are only applied afterwards, and together they close A <-> B.
BOOST_AUTO_TEST_CASE(ArrangeAccessesHierarchically_twoPushesCloseALoop) {
  dla::LayoutTypeSystem TS;

  // Build TS
  LTSN *Parent = createRoot(TS, 56U);

  LTSN *ChildA = addInstanceAtOffset(TS, Parent, /*offset=*/0U, /*size=*/8U);
  addStridedInstance(TS,
                     Parent,
                     ChildA,
                     /*offset=*/0U,
                     /*stride=*/16U,
                     /*tripCount=*/4U);

  LTSN *ChildB = addInstanceAtOffset(TS, Parent, /*offset=*/0U, /*size=*/8U);
  addStridedInstance(TS,
                     Parent,
                     ChildB,
                     /*offset=*/0U,
                     /*stride=*/16U,
                     /*tripCount=*/4U);

  // Neither child may be a leaf, otherwise the edges are not comparable.
  addInstanceAtOffset(TS, ChildA, /*offset=*/0U, /*size=*/8U);
  addInstanceAtOffset(TS, ChildB, /*offset=*/0U, /*size=*/8U);

  runArrangeAccessesHierarchically(TS);

  // Whichever way the two edges are arranged, they must not point at each
  // other.
  bool AReachesB = countInstanceEdges(ChildA, ChildB) != 0;
  bool BReachesA = countInstanceEdges(ChildB, ChildA) != 0;
  revng_check(not(AReachesB and BReachesA));

  // A push that is skipped to avoid the loop must not drop the edge: whatever
  // wasn't pushed anywhere has to stay where it was.
  revng_check(countInstanceEdges(Parent, ChildA) != 0 or BReachesA);
  revng_check(countInstanceEdges(Parent, ChildB) != 0 or AReachesB);
}

/// The same shape as twoPushesCloseALoop, with three children instead of two.
///
/// With three of them a loop can have more than two edges in it: once B -> A
/// and C -> B have been added, adding A -> C closes A -> C -> B -> A. Detecting
/// that requires walking back more than a single hop from the node the edge is
/// being added to.
BOOST_AUTO_TEST_CASE(ArrangeAccessesHierarchically_threePushesCloseALoop) {
  dla::LayoutTypeSystem TS;

  // Build TS
  LTSN *Parent = createRoot(TS, 56U);

  LTSN *Children[3];
  for (LTSN *&Child : Children) {
    Child = addInstanceAtOffset(TS, Parent, /*offset=*/0U, /*size=*/8U);
    addStridedInstance(TS,
                       Parent,
                       Child,
                       /*offset=*/0U,
                       /*stride=*/16U,
                       /*tripCount=*/4U);

    // No child may be a leaf, otherwise the edges are not comparable.
    addInstanceAtOffset(TS, Child, /*offset=*/0U, /*size=*/8U);
  }

  // The instance graph being acyclic is checked by the step itself, since
  // runArrangeAccessesHierarchically enables ExpensiveChecks. What's left to
  // check here is that skipping the pushes that would have closed a loop didn't
  // drop anything on the floor.
  runArrangeAccessesHierarchically(TS);

  for (const LTSN *Child : Children) {
    bool StillReachable = countInstanceEdges(Parent, Child) != 0;
    for (const LTSN *Other : Children)
      if (Other != Child)
        StillReachable |= countInstanceEdges(Other, Child) != 0;
    revng_check(StillReachable);
  }
}

/// An edge that spans the same bytes as two other edges, only one of which it
/// would close a loop with.
///
/// The edge to ChildA covers a whole element of the strided edge to ChildB and
/// of the strided edge to ChildC alike, so both are candidates to push it
/// through. ChildA already reaches ChildB, so that one has to be refused, while
/// the one through ChildC has to go ahead: refusing a push is per comparison,
/// not per edge.
BOOST_AUTO_TEST_CASE(ArrangeAccessesHierarchically_onlyLoopingPushIsRefused) {
  dla::LayoutTypeSystem TS;

  // Build TS
  LTSN *Parent = createRoot(TS, 56U);

  LTSN *ChildA = addInstanceAtOffset(TS, Parent, /*offset=*/0U, /*size=*/8U);

  LTSN *ChildB = createRoot(TS, 8U);
  addStridedInstance(TS,
                     Parent,
                     ChildB,
                     /*offset=*/0U,
                     /*stride=*/16U,
                     /*tripCount=*/4U);

  LTSN *ChildC = createRoot(TS, 8U);
  addStridedInstance(TS,
                     Parent,
                     ChildC,
                     /*offset=*/0U,
                     /*stride=*/16U,
                     /*tripCount=*/4U);

  // This is what makes pushing the edge to ChildA through ChildB a loop.
  TS.addInstanceLink(ChildA, ChildB, OffsetExpression{});

  // A child reached only by Parent through a single plain edge is volatile, and
  // would be merged into Parent before any of this is looked at. A second
  // parent pins ChildA in place. ChildB and ChildC are already pinned by their
  // strided edges.
  LTSN *OtherParent = createRoot(TS, 8U);
  TS.addInstanceLink(OtherParent, ChildA, OffsetExpression{});

  // ChildC may not be a leaf, otherwise the two edges are not comparable.
  addInstanceAtOffset(TS, ChildC, /*offset=*/0U, /*size=*/8U);

  runArrangeAccessesHierarchically(TS);

  // The push that would have closed the loop was refused, and left the edge
  // that was already there alone.
  revng_check(countInstanceEdges(ChildB, ChildA) == 0);
  revng_check(countInstanceEdges(ChildA, ChildB) == 1);

  // The other one went through.
  revng_check(countInstanceEdges(ChildC, ChildA) == 1);
  revng_check(countInstanceEdges(Parent, ChildA) == 0);
}

// Runs MergePointeesOfPointerUnion, preceded by the step it depends on.
static void runMergePointeesOfPointerUnion(LayoutTypeSystem &TS,
                                           size_t PointerSize) {
  // Enable expensive checks
  ExpensiveChecks = true;

  dla::StepManager SM;
  // The steps ComputeUpperMemberAccesses depends on, in turn depended upon by
  // MergePointeesOfPointerUnion.
  revng_check(SM.addStep<dla::CollapseEqualitySCC>());
  revng_check(SM.addStep<dla::CollapseInstanceAtOffset0SCC>());
  revng_check(SM.addStep<dla::PruneLayoutNodesWithoutLayout>());
  revng_check(SM.addStep<dla::ComputeUpperMemberAccesses>());
  revng_check(SM.addStep<dla::MergePointeesOfPointerUnion>(PointerSize));
  SM.run(TS);

  dla::VectEqClasses &Eq = TS.getEqClasses();
  Eq.compress();
}

// Returns the target of the only pointer edge going out of N, and checks that
// there is exactly one.
static const LTSN *getOnlyPointee(const LTSN *N) {
  const LTSN *Result = nullptr;
  for (const auto &Edge : N->Successors) {
    if (not isPointerEdge(Edge))
      continue;
    revng_check(Result == nullptr);
    Result = Edge.first;
  }
  revng_check(Result != nullptr);
  return Result;
}

// Collects the targets of the instance edges going from N to offset 0.
static std::vector<const LTSN *> getInstancesAtOffset0(const LTSN *N) {
  std::vector<const LTSN *> Result;
  for (const auto &Edge : N->Successors)
    if (isInstanceOff0(Edge))
      Result.push_back(Edge.first);
  return Result;
}

/// A pointer merged with a scalar larger than itself
///
/// The two pointees of a union of pointers are merged together. One of them is
/// a pointer, the other is a plain scalar twice as large. What survives a merge
/// is the largest of the nodes, so the plain scalar does, and it takes up the
/// pointer edge of the other. A node carrying a pointer edge is a pointer
/// though, so it has to be pointer sized, and this one is not. The pointer edge
/// has to end up on a pointer sized node of its own, reachable from the merged
/// scalar at offset 0.
BOOST_AUTO_TEST_CASE(MergePointeesOfPointerUnion_pointerIntoLargerScalar) {
  dla::LayoutTypeSystem TS;
  constexpr size_t PointerSize = 4;

  // Two pointers hanging off the same node at the same offset, which is what
  // makes them a union of pointers.
  LTSN *Root = createRoot(TS);
  LTSN *PointerToScalar = addInstanceAtOffset(TS, Root, 0, PointerSize);
  LTSN *PointerToPointer = addInstanceAtOffset(TS, Root, 0, PointerSize);

  // The first one points to a plain scalar, twice as large as a pointer.
  LTSN *LargeScalar = TS.createArtificialLayoutType();
  LargeScalar->Size = 2 * PointerSize;
  TS.addPointerLink(PointerToScalar, LargeScalar);

  // The second one points to a pointer, which points to a scalar of its own.
  LTSN *Pointer = TS.createArtificialLayoutType();
  Pointer->Size = PointerSize;
  TS.addPointerLink(PointerToPointer, Pointer);
  LTSN *FinalPointee = TS.createArtificialLayoutType();
  FinalPointee->Size = PointerSize;
  TS.addPointerLink(Pointer, FinalPointee);

  runMergePointeesOfPointerUnion(TS, PointerSize);

  // The large scalar survived the merge, with its size.
  revng_check(not TS.getEqClasses().isRemoved(LargeScalar->ID));
  revng_check(LargeScalar->Size == 2 * PointerSize);

  // It does not carry the pointer edge itself, since it is not pointer sized.
  revng_check(not isPointerNode(LargeScalar));

  // The pointer edge sits on a pointer sized node at offset 0 inside it, and
  // still reaches what it reached before.
  std::vector<const LTSN *> Instances = getInstancesAtOffset0(LargeScalar);
  revng_check(Instances.size() == 1);
  const LTSN *RehomedPointer = Instances.front();
  revng_check(RehomedPointer->Size == PointerSize);
  revng_check(getOnlyPointee(RehomedPointer) == FinalPointee);
}

/// Two pointers of the same size merged together
///
/// Both pointees of the union are pointers, so the merged node is pointer
/// sized, but it ends up with two pointer edges, and a pointer only has one.
/// Each of them has to end up on a pointer sized node of its own, reachable
/// from the merged scalar at offset 0.
BOOST_AUTO_TEST_CASE(MergePointeesOfPointerUnion_twoPointers) {
  dla::LayoutTypeSystem TS;
  constexpr size_t PointerSize = 4;

  LTSN *Root = createRoot(TS);
  LTSN *FirstPointer = addInstanceAtOffset(TS, Root, 0, PointerSize);
  LTSN *SecondPointer = addInstanceAtOffset(TS, Root, 0, PointerSize);

  // Both point to a pointer, and each of those points to a scalar of its own.
  LTSN *FirstPointee = TS.createArtificialLayoutType();
  FirstPointee->Size = PointerSize;
  TS.addPointerLink(FirstPointer, FirstPointee);
  LTSN *FirstFinal = TS.createArtificialLayoutType();
  FirstFinal->Size = PointerSize;
  TS.addPointerLink(FirstPointee, FirstFinal);

  LTSN *SecondPointee = TS.createArtificialLayoutType();
  SecondPointee->Size = PointerSize;
  TS.addPointerLink(SecondPointer, SecondPointee);
  LTSN *SecondFinal = TS.createArtificialLayoutType();
  SecondFinal->Size = PointerSize;
  TS.addPointerLink(SecondPointee, SecondFinal);

  // The merge deallocates the nodes it does not keep, so take note of the IDs
  // while they are all still around.
  const unsigned FirstFinalID = FirstFinal->ID;
  const unsigned SecondFinalID = SecondFinal->ID;

  runMergePointeesOfPointerUnion(TS, PointerSize);

  // One of the two pointees survived the merge, and it is the one with the
  // lowest ID, since they have the same size.
  const LTSN *Merged = FirstPointee;
  revng_check(not TS.getEqClasses().isRemoved(Merged->ID));
  revng_check(Merged->Size == PointerSize);

  // It does not carry either pointer edge itself, since a pointer has one.
  revng_check(not isPointerNode(Merged));

  // Both of them sit on a pointer sized node at offset 0 inside it.
  std::vector<const LTSN *> Instances = getInstancesAtOffset0(Merged);
  revng_check(Instances.size() == 2);

  // Those two nodes are a union of pointers in their own right, so the step
  // goes around again and merges what they point to as well. Both of them end
  // up reaching the same node, the one with the lowest ID of the two.
  std::set<const LTSN *> Reached;
  for (const LTSN *Instance : Instances) {
    revng_check(Instance->Size == PointerSize);
    Reached.insert(getOnlyPointee(Instance));
  }
  revng_check(Reached.size() == 1);

  // What they reach is the merge of the two nodes they used to reach.
  const auto &EqClass = TS.getEqClasses()
                          .computeEqClass((*Reached.begin())->ID);
  revng_check(EqClass.size() == 2);
  for (const unsigned Collapsed : EqClass)
    revng_check(Collapsed == FirstFinalID or Collapsed == SecondFinalID);
}

/// A pointee coming from the model, smaller than the aggregate it is merged
/// with
///
/// A pointee whose type comes from the model is kept apart from the others,
/// and it is not merged with them. When it is smaller than the aggregate the
/// other pointees were merged into, the pointer reaching it is moved onto that
/// aggregate, and it becomes a field of it at offset 0.
BOOST_AUTO_TEST_CASE(MergePointeesOfPointerUnion_smallerFromModel) {
  dla::LayoutTypeSystem TS;
  constexpr size_t PointerSize = 4;

  LTSN *Root = createRoot(TS);
  LTSN *PointerToAggregate = addInstanceAtOffset(TS, Root, 0, PointerSize);
  LTSN *PointerToModelType = addInstanceAtOffset(TS, Root, 0, PointerSize);

  // The first one points to an aggregate, which is one because it has a field
  // of its own. The field sits at a non zero offset, so that it is told apart
  // from the one the step is expected to add at offset 0.
  LTSN *Aggregate = TS.createArtificialLayoutType();
  Aggregate->Size = 2 * PointerSize;
  TS.addPointerLink(PointerToAggregate, Aggregate);
  addInstanceAtOffset(TS, Aggregate, PointerSize, PointerSize);

  // The second one points to a type coming from the model, smaller than the
  // aggregate.
  LTSN *ModelType = TS.createArtificialLayoutType();
  ModelType->Size = PointerSize;
  ModelType->NonScalar = true;
  TS.addPointerLink(PointerToModelType, ModelType);

  runMergePointeesOfPointerUnion(TS, PointerSize);

  // Both nodes are still around: a type from the model is never merged away.
  revng_check(Aggregate->Size == 2 * PointerSize);
  revng_check(ModelType->Size == PointerSize);
  revng_check(ModelType->NonScalar);

  // The pointer that used to reach the type from the model now reaches the
  // aggregate.
  revng_check(getOnlyPointee(PointerToModelType) == Aggregate);

  // And the type from the model became a field of the aggregate at offset 0.
  std::vector<const LTSN *> Instances = getInstancesAtOffset0(Aggregate);
  revng_check(Instances.size() == 1);
  revng_check(Instances.front() == ModelType);
}

/// Test that a pointer union whose pointees are not pointers has them merged.
BOOST_AUTO_TEST_CASE(MergePointeesOfPointerUnion_scalarPointees) {
  dla::LayoutTypeSystem TS;
  constexpr size_t PointerSize = 4;

  // Two pointers hanging off the same node at the same offset, each pointing
  // to a scalar that is not a pointer, so both chains have length 0.
  LTSN *Root = createRoot(TS);
  LTSN *PointerA = addInstanceAtOffset(TS, Root, 0, PointerSize);
  LTSN *PointerB = addInstanceAtOffset(TS, Root, 0, PointerSize);
  LTSN *PointeeA = TS.createArtificialLayoutType();
  PointeeA->Size = PointerSize;
  LTSN *PointeeB = TS.createArtificialLayoutType();
  PointeeB->Size = PointerSize;
  TS.addPointerLink(PointerA, PointeeA);
  TS.addPointerLink(PointerB, PointeeB);

  runMergePointeesOfPointerUnion(TS, PointerSize);

  revng_check(TS.verifyPointerDAG());

  // The pointees have been merged, so both pointers reach the same node.
  revng_check(getOnlyPointee(PointerA) == getOnlyPointee(PointerB));
}

/// Test that the pointees are left alone when the deeper of the two reaches
/// the other one through pointer edges. Merging them would make the merged
/// node reachable from itself, and the backend follows pointer edges
/// recursively while building model types.
BOOST_AUTO_TEST_CASE(MergePointeesOfPointerUnion_deeperClassReachesPointee) {
  dla::LayoutTypeSystem TS;
  constexpr size_t PointerSize = 4;

  // PointerToChain reaches Scalar through Middle, and PointerToScalar points
  // at Scalar directly.
  LTSN *Root = createRoot(TS);
  LTSN *PointerToChain = addInstanceAtOffset(TS, Root, 0, PointerSize);
  LTSN *PointerToScalar = addInstanceAtOffset(TS, Root, 0, PointerSize);

  LTSN *Scalar = TS.createArtificialLayoutType();
  Scalar->Size = PointerSize;
  LTSN *Middle = TS.createArtificialLayoutType();
  Middle->Size = PointerSize;
  LTSN *ChainHead = TS.createArtificialLayoutType();
  ChainHead->Size = PointerSize;

  TS.addPointerLink(PointerToChain, ChainHead);
  TS.addPointerLink(ChainHead, Middle);
  TS.addPointerLink(Middle, Scalar);
  TS.addPointerLink(PointerToScalar, Scalar);

  runMergePointeesOfPointerUnion(TS, PointerSize);

  revng_check(TS.verifyPointerDAG());

  // Nothing has been merged, so the two pointers still reach different nodes.
  const LTSN *ChainPointee = getOnlyPointee(PointerToChain);
  revng_check(ChainPointee != getOnlyPointee(PointerToScalar));
}

/// Test that a pointee that is not a pointer is merged into the shallowest
/// class that does not reach it, skipping the ones that do.
BOOST_AUTO_TEST_CASE(MergePointeesOfPointerUnion_skipsReachingClass) {
  dla::LayoutTypeSystem TS;
  constexpr size_t PointerSize = 4;

  // Three pointers at the same offset. The first points to a scalar, so its
  // chain has length 0. The second reaches that scalar, so its class cannot
  // take it. The third is deeper but reaches nothing in common, so it can.
  LTSN *Root = createRoot(TS);
  LTSN *PointerToScalar = addInstanceAtOffset(TS, Root, 0, PointerSize);
  LTSN *PointerToReaching = addInstanceAtOffset(TS, Root, 0, PointerSize);
  LTSN *PointerToDeeper = addInstanceAtOffset(TS, Root, 0, PointerSize);

  LTSN *Scalar = TS.createArtificialLayoutType();
  Scalar->Size = PointerSize;
  TS.addPointerLink(PointerToScalar, Scalar);

  // Chain of length 1 whose pointee reaches Scalar.
  LTSN *Reaching = TS.createArtificialLayoutType();
  Reaching->Size = PointerSize;
  TS.addPointerLink(PointerToReaching, Reaching);
  TS.addPointerLink(Reaching, Scalar);

  // Chain of length 2 that stays clear of Scalar.
  LTSN *DeeperHead = TS.createArtificialLayoutType();
  DeeperHead->Size = PointerSize;
  LTSN *DeeperMiddle = TS.createArtificialLayoutType();
  DeeperMiddle->Size = PointerSize;
  LTSN *DeeperTail = TS.createArtificialLayoutType();
  DeeperTail->Size = PointerSize;
  TS.addPointerLink(PointerToDeeper, DeeperHead);
  TS.addPointerLink(DeeperHead, DeeperMiddle);
  TS.addPointerLink(DeeperMiddle, DeeperTail);

  runMergePointeesOfPointerUnion(TS, PointerSize);

  revng_check(TS.verifyPointerDAG());

  // The scalar was merged with the head of the deeper chain, and not with the
  // pointee that reaches it.
  const LTSN *ScalarPointee = getOnlyPointee(PointerToScalar);
  revng_check(ScalarPointee == getOnlyPointee(PointerToDeeper));
  revng_check(ScalarPointee != getOnlyPointee(PointerToReaching));
}
