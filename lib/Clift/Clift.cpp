//
// This file is distributed under the MIT License. See LICENSE.md for details.
//

#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/SmallString.h"

#include "mlir/IR/Attributes.h"
#include "mlir/IR/FunctionImplementation.h"
#include "mlir/IR/RegionGraphTraits.h"

#include "revng/Clift/Clift.h"
#include "revng/Clift/CliftAttributes.h"
#include "revng/Clift/CliftC.h"
#include "revng/Clift/CliftOpHelpers.h"

std::unique_ptr<mlir::MLIRContext> clift::makeContext() {
  static constexpr auto Threading = mlir::MLIRContext::Threading::DISABLED;
  static const mlir::DialectRegistry Registry = []() -> mlir::DialectRegistry {
    mlir::DialectRegistry Registry;
    Registry.insert<clift::CliftDialect>();
    return Registry;
  }();

  auto Result = std::make_unique<mlir::MLIRContext>(Registry, Threading);
  Result->loadDialect<CliftDialect>();
  return Result;
}

mlir::OwningOpRef<mlir::ModuleOp>
clift::makeModule(mlir::MLIRContext *Context) {
  auto DebugLocation = mlir::UnknownLoc::get(Context);
  mlir::OwningOpRef<mlir::ModuleOp>
    Result = mlir::ModuleOp::create(DebugLocation);

  Result.get()->setAttr(CliftDialect::getModuleAttrName(),
                        mlir::UnitAttr::get(Context));

  return Result;
}

using UnresolvedOperandsVector = //
  llvm::SmallVectorImpl<mlir::OpAsmParser::UnresolvedOperand>;

static mlir::ParseResult parseCliftLoopLabels(mlir::OpAsmParser &Parser,
                                              mlir::IntegerAttr &LabelMask,
                                              UnresolvedOperandsVector &Labels);

static void printCliftLoopLabels(mlir::OpAsmPrinter &Printer,
                                 mlir::Operation *Op,
                                 mlir::IntegerAttr LabelMask,
                                 mlir::OperandRange Labels);

static mlir::ParseResult
parseCliftOpTypesImpl(mlir::OpAsmParser &Parser,
                      mlir::Type *Result,
                      llvm::ArrayRef<mlir::Type *> Arguments);

static void printCliftOpTypesImpl(mlir::OpAsmPrinter &Printer,
                                  mlir::Type Result,
                                  llvm::ArrayRef<mlir::Type> Arguments);

template<std::same_as<mlir::Type>... Ts>
static mlir::ParseResult parseCliftOpTypes(mlir::OpAsmParser &Parser,
                                           mlir::Type &Result,
                                           Ts &...Arguments) {
  static_assert(sizeof...(Ts) > 0);
  return parseCliftOpTypesImpl(Parser, &Result, { &Arguments... });
}

template<std::same_as<mlir::Type>... Ts>
static mlir::ParseResult
parseCliftOpOperandTypes(mlir::OpAsmParser &Parser, Ts &...Arguments) {
  static_assert(sizeof...(Ts) > 0);
  return parseCliftOpTypesImpl(Parser, nullptr, { &Arguments... });
}

template<std::same_as<mlir::Type>... Ts>
static void printCliftOpTypes(mlir::OpAsmPrinter &Printer,
                              mlir::Operation *Op,
                              mlir::Type Result,
                              Ts... Arguments) {
  static_assert(sizeof...(Ts) > 0);
  printCliftOpTypesImpl(Printer, Result, { Arguments... });
}

template<std::same_as<mlir::Type>... Ts>
static void printCliftOpOperandTypes(mlir::OpAsmPrinter &Printer,
                                     mlir::Operation *Op,
                                     Ts... Arguments) {
  static_assert(sizeof...(Ts) > 0);
  printCliftOpTypesImpl(Printer, nullptr, { Arguments... });
}

static mlir::ParseResult
parseCliftPointerArithmeticOpTypes(mlir::OpAsmParser &Parser,
                                   mlir::Type &Result,
                                   mlir::Type &Lhs,
                                   mlir::Type &Rhs);

static void printCliftPointerArithmeticOpTypes(mlir::OpAsmPrinter &Parser,
                                               mlir::Operation *Op,
                                               mlir::Type Result,
                                               mlir::Type Lhs,
                                               mlir::Type Rhs);

#define GET_OP_CLASSES
#include "revng/Clift/Clift.cpp.inc"

namespace func_impl = mlir::function_interface_impl;

using namespace clift;

void CliftDialect::registerOperations() {
  addOperations</* Include the auto-generated clift operations */
#define GET_OP_LIST
#include "revng/Clift/Clift.cpp.inc"
                /* End of operations list */>();
}

bool clift::isCliftModule(mlir::ModuleOp Module) {
  llvm::StringRef AttrName = CliftDialect::getModuleAttrName();
  return Module->hasAttrOfType<mlir::UnitAttr>(AttrName);
}

//===---------------------------- C data model ----------------------------===//

const CDataModel &clift::getDataModel(mlir::ModuleOp Module) {
  if (auto Attr = Module->getAttr(CliftDialect::getDataModelAttrName()))
    return mlir::cast<DataModelAttr>(Attr).getDataModel();

  if (auto Dialect = Module->getContext()->getLoadedDialect<CliftDialect>()) {
    if (const auto *DM = Dialect->getDefaultDataModel())
      return *DM;
  }

  revng_abort("The module does not specify a data model.");
}

const CDataModel &clift::getDataModel(mlir::Operation *Op) {
  auto Module = Op->getParentOfType<mlir::ModuleOp>();
  revng_assert(Module, "The operation must be contained within a module.");
  return getDataModel(Module);
}

const CDataModel &clift::getDataModel(mlir::Value Value) {
  return getDataModel(Value.getParentRegion()->getParentOp());
}

void clift::setDataModel(mlir::ModuleOp Module, const CDataModel &DataModel) {
  Module->setAttr(CliftDialect::getDataModelAttrName(),
                  DataModelAttr::get(Module.getContext(), DataModel));
}

//===------------------------------ C dialect -----------------------------===//

const CDialect &clift::getCDialect(mlir::ModuleOp Module) {
  if (auto Attr = Module->getAttr(CliftDialect::getCDialectAttrName()))
    return mlir::cast<CDialectAttr>(Attr).getDialect();

  return CDialect::Default;
}

const CDialect &clift::getCDialect(mlir::Operation *Op) {
  auto Module = Op->getParentOfType<mlir::ModuleOp>();
  revng_assert(Module, "The operation must be contained within a module.");
  return getCDialect(Module);
}

void clift::setCDialect(mlir::ModuleOp Module, const CDialect &Dialect) {
  Module->setAttr(CliftDialect::getCDialectAttrName(),
                  CDialectAttr::get(Module.getContext(), Dialect));
}

//===------------------------------ Utilities -----------------------------===//

YieldOp clift::getExpressionYieldOp(mlir::Region &R) {
  if (R.empty())
    return {};

  mlir::Block &B = R.front();

  if (B.empty())
    return {};

  return mlir::dyn_cast<clift::YieldOp>(B.back());
}

mlir::Value clift::getExpressionValue(mlir::Region &R) {
  if (auto Yield = getExpressionYieldOp(R))
    return Yield.getValue();

  return {};
}

mlir::Type clift::getExpressionType(mlir::Region &R) {
  if (auto Value = getExpressionValue(R))
    return Value.getType();

  return {};
}

//===---------------------------- Region types ----------------------------===//

bool clift::impl::verifyStatementRegion(mlir::Region &R) {
  if (not R.hasOneBlock())
    return false;

  mlir::Block &Block = R.front();
  mlir::Block::iterator Begin = Block.begin();
  mlir::Block::iterator End = Block.end();

  return std::all_of(Begin, End, [](mlir::Operation &Op) {
    return mlir::isa<StatementOpInterface>(&Op);
  });
}

bool clift::impl::verifyExpressionRegion(mlir::Region &R) {
  if (not R.hasOneBlock())
    return false;

  mlir::Block &Block = R.front();
  mlir::Block::iterator Begin = Block.begin();
  mlir::Block::iterator End = Block.end();

  if (Begin == End)
    return false;

  if (not mlir::isa<YieldOp>(&*--End))
    return false;

  return std::all_of(Begin, End, [](mlir::Operation &Op) {
    return mlir::isa<ExpressionOpInterface>(&Op) and Op.hasOneUse();
  });
}

bool clift::impl::verifyConditionRegion(mlir::Region &R) {
  return verifyExpressionRegion(R)
         and mlir::isa<BoolType>(getExpressionType(R));
}

//===-------------------------- Operation parsing -------------------------===//

template<typename TypeOrPointer>
static mlir::Type deduceResultType(llvm::ArrayRef<TypeOrPointer> Arguments) {
  const auto getType = [](TypeOrPointer Argument) -> mlir::Type {
    if constexpr (std::is_same_v<TypeOrPointer, mlir::Type>) {
      return Argument;
    } else {
      return *Argument;
    }
  };

  auto CommonType = removeConst(getType(Arguments.front()));
  for (TypeOrPointer Argument : Arguments.slice(0)) {
    if (removeConst(getType(Argument)) != CommonType)
      return {};
  }

  return CommonType;
}

/// Parses one or more operand types optionally followed by a result type.
///
/// The argument types can be specified in two forms:
///   * a single type, or
///   * one or more types separated by commas and delimited by parentheses.
///
/// If no parentheses are used, the single specified argument type is used for
/// all expected argument types. Otherwise the number of specified argument
/// types must match the number of expected argument types.
///
/// The trailing result type is only accepted when @p Result is not null. When
/// the result type is not specified, a default type is deduced by taking each
/// argument types T and removing const to produce the unqualified type U. If
/// all U are equal, then U is deduced. Otherwise the deduction is ambiguous
/// and the parse fails.
///
/// Examples:
///   - !a
///   - !a -> !c
///   - (!a, !b)
///   - (!a, !b) -> !c
static mlir::ParseResult
parseCliftOpTypesImpl(mlir::OpAsmParser &Parser,
                      mlir::Type *Result,
                      llvm::ArrayRef<mlir::Type *> Arguments) {
  mlir::Type &FirstArgument = *Arguments.front();
  if (Parser.parseOptionalLParen().succeeded()) {
    if (Parser.parseType(FirstArgument).failed())
      return mlir::failure();

    for (mlir::Type *Argument : Arguments.slice(1)) {
      if (Parser.parseComma().failed())
        return mlir::failure();
      if (Parser.parseType(*Argument).failed())
        return mlir::failure();
    }

    if (Parser.parseRParen().failed())
      return mlir::failure();
  } else {
    if (Parser.parseType(FirstArgument).failed())
      return mlir::failure();

    for (mlir::Type *Argument : Arguments.slice(1))
      *Argument = FirstArgument;
  }

  if (Result != nullptr) {
    if (Parser.parseOptionalArrow().succeeded()) {
      if (Parser.parseType(*Result).failed())
        return mlir::failure();
    } else if (mlir::Type Deduced = deduceResultType(Arguments)) {
      *Result = Deduced;
    } else {
      return Parser.emitError(Parser.getCurrentLocation(),
                              "expected arrow followed by result type");
    }
  }

  return mlir::success();
}

/// @see parseCliftOpTypes for a general description of the syntax.
///
/// If all argument types are equal, a single argument is printed. Otherwise
/// multiple arguments delimited by parentheses are printed.
///
/// If @p Result is not null and it cannot be deduced from the argument types,
/// a trailing type is printed.
static void printCliftOpTypesImpl(mlir::OpAsmPrinter &Printer,
                                  mlir::Type Result,
                                  llvm::ArrayRef<mlir::Type> Arguments) {
  bool ArgumentsEqual = llvm::all_equal(Arguments);
  mlir::Type FirstArgument = Arguments.front();

  if (ArgumentsEqual) {
    Printer << FirstArgument;
  } else {
    Printer << "(";
    Printer << FirstArgument;
    for (mlir::Type Argument : Arguments.slice(1)) {
      Printer << ", ";
      Printer << Argument;
    }
    Printer << ")";
  }

  if (Result) {
    bool IsDeducible = false;
    if (ArgumentsEqual) {
      if (Result == FirstArgument) {
        IsDeducible = true;
      } else {
        IsDeducible = Result == removeConst(FirstArgument);
      }
    } else {
      IsDeducible = Result == deduceResultType(Arguments);
    }

    if (not IsDeducible) {
      Printer << " -> ";
      Printer << Result;
    }
  }
}

//===----------------------------- FunctionOp -----------------------------===//

void FunctionOp::build(mlir::OpBuilder &Builder,
                       mlir::OperationState &State,
                       llvm::StringRef Name,
                       clift::FunctionType FunctionType) {
  size_t ArgumentCount = FunctionType.getArgumentTypes().size();

  llvm::SmallVector<mlir::Attribute> Array;
  Array.resize(std::max<size_t>(ArgumentCount, 1),
               mlir::DictionaryAttr::get(Builder.getContext()));

  auto GetArrayAttr = [&](unsigned Count) {
    return mlir::ArrayAttr::get(Builder.getContext(),
                                llvm::ArrayRef(Array).take_front(Count));
  };

  build(Builder,
        State,
        Name,
        FunctionType,
        /*arg_attrs=*/GetArrayAttr(ArgumentCount),
        /*res_attrs=*/GetArrayAttr(1));
}

mlir::ParseResult FunctionOp::parse(mlir::OpAsmParser &Parser,
                                    mlir::OperationState &Result) {
  mlir::StringAttr SymbolNameAttr;
  if (Parser
        .parseSymbolName(SymbolNameAttr,
                         mlir::SymbolTable::getSymbolAttrName(),
                         Result.attributes)
        .failed())
    return mlir::failure();

  if (Parser.parseLess().failed())
    return mlir::failure();

  auto FunctionTypeLoc = Parser.getCurrentLocation();
  mlir::Type Type;
  if (Parser.parseType(Type).failed())
    return mlir::failure();

  auto FunctionType = mlir::dyn_cast<clift::FunctionType>(Type);
  if (not FunctionType)
    return Parser.emitError(FunctionTypeLoc) << "expected Clift function or "
                                                "pointer-to-function type.";

  if (Parser.parseGreater().failed())
    return mlir::failure();

  llvm::SmallVector<mlir::OpAsmParser::Argument> Arguments;
  llvm::SmallVector<mlir::Type> ResultTypes;
  llvm::SmallVector<mlir::DictionaryAttr> ResultAttrs;
  bool IsVariadic = false;

  auto RoughResultTypeLocation = Parser.getCurrentLocation();
  if (func_impl::parseFunctionSignature(Parser,
                                        /*allowVariadic=*/false,
                                        Arguments,
                                        IsVariadic,
                                        ResultTypes,
                                        ResultAttrs)
        .failed())
    return mlir::failure();

  if (ResultTypes.size() > 1)
    return Parser.emitError(RoughResultTypeLocation) << "expected no more than "
                                                        "one result";

  if (ResultTypes.empty()) {
    ResultTypes.push_back(VoidType::get(Parser.getContext()));
    ResultAttrs.push_back(mlir::DictionaryAttr::get(Parser.getContext()));
  }

  llvm::SmallVector<mlir::Type> ArgumentTypes;
  for (auto &Argument : Arguments)
    ArgumentTypes.push_back(Argument.type);

  Result.addAttribute(getFunctionTypeAttrName(Result.name),
                      mlir::TypeAttr::get(FunctionType));

  if (Parser.parseOptionalAttrDictWithKeyword(Result.attributes).failed())
    return mlir::failure();

  func_impl::addArgAndResultAttrs(Parser.getBuilder(),
                                  Result,
                                  Arguments,
                                  ResultAttrs,
                                  getArgAttrsAttrName(Result.name),
                                  getResAttrsAttrName(Result.name));

  auto *Body = Result.addRegion();
  auto RegionParseResult = Parser.parseOptionalRegion(*Body, Arguments);
  if (RegionParseResult.has_value()) {
    if (mlir::failed(*RegionParseResult))
      return mlir::failure();

    // An empty block is needed to disambiguate between no definition and an
    // empty definition.
    if (Body->empty())
      Body->emplaceBlock();
  }

  return mlir::success();
}

void FunctionOp::print(mlir::OpAsmPrinter &Printer) {
  auto FunctionType = getFunctionType();

  Printer << ' ';
  Printer.printSymbolName(getSymName());
  Printer << '<';
  Printer.printType(FunctionType);
  Printer << '>';

  func_impl::printFunctionSignature(Printer,
                                    *this,
                                    FunctionType.getArgumentTypes(),
                                    /*isVariadic=*/false,
                                    FunctionType.getResultTypes());

  func_impl::printFunctionAttributes(Printer,
                                     *this,
                                     { getFunctionTypeAttrName(),
                                       getArgAttrsAttrName(),
                                       getResAttrsAttrName() });

  if (mlir::Region &Body = getBody(); !Body.empty()) {
    Printer << ' ';
    Printer.printRegion(Body,
                        /*printEntryBlockArgs=*/false,
                        /*printBlockTerminators=*/true);
  }
}

llvm::ArrayRef<mlir::Type> FunctionOp::getArgumentTypes() {
  return getFunctionType().getArgumentTypes();
}

llvm::ArrayRef<mlir::Type> FunctionOp::getResultTypes() {
  return getFunctionType().getResultTypes();
}

mlir::Type FunctionOp::cloneTypeWith(mlir::TypeRange Inputs,
                                     mlir::TypeRange Results) {
  revng_abort("Operation not supported");
}

//===-------------------------- GlobalVariableOp --------------------------===//

mlir::LogicalResult GlobalVariableOp::verify() {
  if (mlir::Region &R = getInitializer(); not R.empty()) {
    if (getExpressionType(R) != getType())
      return emitOpError() << getOperationName()
                           << " initializer type must match the variable type";
  }

  return mlir::success();
}

//===----------------------------- Statements -----------------------------===//

static mlir::IntegerAttr makeLoopLabelMask(mlir::MLIRContext *Context,
                                           unsigned Mask) {
  return mlir::IntegerAttr::get(Context, llvm::APSInt(llvm::APInt(2, Mask)));
}

/// \return true if control can leave \p Loop by breaking out of it
static bool hasEarlyBreak(LoopOpInterface Loop) {
  // A break naming the loop's own break label is the explicit form. Anything
  // else naming that label would leave the loop just the same, so no jump
  // statement nested in the loop may name it.
  if (mlir::Value Label = Loop.getBreakLabel()) {
    for (mlir::Operation *User : Label.getUsers()) {
      if (mlir::isa<JumpStatementOpInterface>(User) and Loop->isAncestor(User))
        return true;
    }
  }

  // A relative break names no label and means the innermost enclosing loop,
  // which is context-sensitive information. Only promote-break-continue
  // introduces one, in the context-sensitive phase, so no caller of this
  // predicate may ever see one.
  Loop.getBody().walk([](BreakToOp Break) {
    revng_assert(Break.getLabel(), "unexpected relative break statement");
  });

  return false;
}

/// If \p OtherLoop is non-null, assigned label operands are copied from it.
/// This is useful for any transforms which change the type of a loop, and must
/// preserve the assigned labels.
static void buildLoop(mlir::OpBuilder &Builder,
                      mlir::OperationState &State,
                      unsigned RegionCount,
                      LoopOpInterface OtherLoop = {}) {
  if (OtherLoop) {
    State.addOperands(OtherLoop->getOperands());
    State.addAttribute(clift::impl::LoopLabelMaskAttrName,
                       OtherLoop->getAttr(clift::impl::LoopLabelMaskAttrName));
  } else {
    State.addAttribute(clift::impl::LoopLabelMaskAttrName,
                       makeLoopLabelMask(Builder.getContext(), 0));
  }

  for (unsigned I = 0; I < RegionCount; ++I)
    State.addRegion();
}

static mlir::ParseResult
parseCliftLoopLabels(mlir::OpAsmParser &Parser,
                     mlir::IntegerAttr &LabelMask,
                     UnresolvedOperandsVector &Labels) {
  unsigned Mask = 0;

  if (Parser.parseOptionalKeyword("break").succeeded()) {
    mlir::OpAsmParser::UnresolvedOperand Operand;
    if (Parser.parseOperand(Operand).failed())
      return mlir::failure();
    Labels.push_back(Operand);
    Mask |= clift::impl::BreakLabelFlag;
  }

  if (Parser.parseOptionalKeyword("continue").succeeded()) {
    mlir::OpAsmParser::UnresolvedOperand Operand;
    if (Parser.parseOperand(Operand).failed())
      return mlir::failure();
    Labels.push_back(Operand);
    Mask |= clift::impl::ContinueLabelFlag;
  }

  LabelMask = makeLoopLabelMask(Parser.getContext(), Mask);

  return mlir::success();
}

static void printCliftLoopLabels(mlir::OpAsmPrinter &Printer,
                                 mlir::Operation *Op,
                                 mlir::IntegerAttr LabelMask,
                                 mlir::OperandRange Labels) {
  unsigned Mask = LabelMask.getValue().getZExtValue();

  unsigned Next = 0;

  // Each label is printed with a leading space. Loops using this directive
  // suppress the space the printer would otherwise emit before it, so an empty
  // label list produces no stray whitespace.
  if (Mask & clift::impl::BreakLabelFlag) {
    Printer << " break ";
    Printer.printOperand(Labels[Next++]);
  }

  if (Mask & clift::impl::ContinueLabelFlag) {
    Printer << " continue ";
    Printer.printOperand(Labels[Next++]);
  }
}

//===---------------------------- AssignLabelOp ---------------------------===//

unsigned AssignLabelOp::getAssignedLabelCount() {
  return 1;
}

mlir::Value AssignLabelOp::getAssignedLabel(unsigned Index) {
  revng_assert(Index == 0);
  return getLabel();
}

mlir::Value AssignLabelOp::getTrailingLabel() {
  return getLabel();
}

MakeLabelOp AssignLabelOp::getLabelOp() {
  return getLabel().getDefiningOp<MakeLabelOp>();
}

//===-------------------------- BlockStatementOp --------------------------===//

unsigned BlockStatementOp::getStatementRegionCount() {
  return 1;
}

mlir::Region &BlockStatementOp::getStatementRegion(unsigned Index) {
  revng_assert(Index == 0);
  return getBlock();
}

bool BlockStatementOp::isIndirectlyNoFallthrough() {
  return clift::isIndirectlyNoFallthrough(getBlock());
}

//===------------------------------ BreakToOp -----------------------------===//

mlir::LogicalResult BreakToOp::verify() {
  // Operand-less form: this represents a plain C `break`. It is valid only if
  // the innermost enclosing loop-or-switch construct is a loop, so that a plain
  // break targets that loop rather than an interposing switch.
  if (not getLabel()) {
    bool CrossedSwitch = false;
    LoopOpInterface Loop = getEnclosingLoop(getOperation(), &CrossedSwitch);

    if (not Loop) {
      return emitOpError() << getOperationName()
                           << " with no target label must be nested within a "
                              "loop.";
    }

    if (CrossedSwitch) {
      return emitOpError() << getOperationName()
                           << " with no target label may not be separated from "
                              "its target loop by a switch.";
    }

    return mlir::success();
  }

  mlir::Operation *Assignment = getLabelAssignmentOp();
  auto Loop = mlir::dyn_cast<LoopOpInterface>(Assignment);

  if (not Loop or getLabel() != Loop.getBreakLabel()) {
    return emitOpError() << getOperationName()
                         << " must target a loop break label.";
  }

  if (not Loop->isAncestor(getOperation())) {
    return emitOpError() << getOperationName()
                         << " must target a nesting loop label.";
  }

  return mlir::success();
}

//===---------------------------- ContinueToOp ----------------------------===//

mlir::LogicalResult ContinueToOp::verify() {
  // Operand-less form: this represents a plain C `continue`. It is valid as
  // long as it is nested within a loop (switches are transparent to continue).
  if (not getLabel()) {
    if (not getEnclosingLoop(getOperation())) {
      return emitOpError() << getOperationName()
                           << " with no target label must be nested within a "
                              "loop.";
    }

    return mlir::success();
  }

  mlir::Operation *Assignment = getLabelAssignmentOp();
  auto Loop = mlir::dyn_cast<LoopOpInterface>(Assignment);

  if (not Loop or getLabel() != Loop.getContinueLabel()) {
    return emitOpError() << getOperationName()
                         << " must target a loop continue label.";
  }

  if (not Loop->isAncestor(getOperation())) {
    return emitOpError() << getOperationName()
                         << " must target a nesting loop label.";
  }

  return mlir::success();
}

//===------------------------------ DoWhileOp -----------------------------===//

unsigned DoWhileOp::getStatementRegionCount() {
  return 1;
}

mlir::Region &DoWhileOp::getStatementRegion(unsigned Index) {
  revng_assert(Index == 0);
  return getBody();
}

unsigned DoWhileOp::getExpressionRegionCount() {
  return 1;
}

mlir::Region &DoWhileOp::getExpressionRegion(unsigned Index) {
  revng_assert(Index == 0);
  return getCondition();
}

void DoWhileOp::build(mlir::OpBuilder &Builder,
                      mlir::OperationState &State,
                      LoopOpInterface OtherLoop) {
  buildLoop(Builder, State, 2, OtherLoop);
}

bool DoWhileOp::isIndirectlyNoFallthrough() {
  return isTriviallyTrue(getCondition()) and not hasEarlyBreak(*this);
}

//===------------------------ ExpressionStatementOp -----------------------===//

unsigned ExpressionStatementOp::getExpressionRegionCount() {
  return 1;
}

mlir::Region &ExpressionStatementOp::getExpressionRegion(unsigned Index) {
  revng_assert(Index == 0);
  return getExpression();
}

bool ExpressionStatementOp::isIndirectlyNoFallthrough() {
  return isNoreturnExpression(getExpression());
}

bool ExpressionStatementOp::isDiscardedExpression(mlir::Region &R) {
  return true;
}

//===-------------------------------- ForOp -------------------------------===//

unsigned ForOp::getStatementRegionCount() {
  return 1;
}

mlir::Region &ForOp::getStatementRegion(unsigned Index) {
  revng_assert(Index == 0);
  return getBody();
}

static ExpressionRegionOpInterface getInitializerExpressionRegions(ForOp Op) {
  return getOnlyOp<ExpressionRegionOpInterface>(Op.getInitializer());
}

unsigned ForOp::getExpressionRegionCount() {
  auto Initializer = getInitializerExpressionRegions(*this);
  return 2 + (Initializer ? Initializer.getExpressionRegionCount() : 0);
}

mlir::Region &ForOp::getExpressionRegion(unsigned Index) {
  if (auto Initializer = getInitializerExpressionRegions(*this)) {
    unsigned InitializerCount = Initializer.getExpressionRegionCount();
    if (Index < InitializerCount)
      return Initializer.getExpressionRegion(Index);
    Index -= InitializerCount;
  }
  revng_assert(Index < 2);
  return Index == 0 ? getCondition() : getExpression();
}

bool ForOp::isDeclaratorRegion(mlir::Region &Region) {
  return &Region == &getInitializer();
}

mlir::Value ForOp::getBlockArgumentVariable(mlir::BlockArgument Argument) {
  return getOnlyOp<LocalVariableOp>(getInitializer());
}

bool ForOp::isDiscardedExpression(mlir::Region &R) {
  if (&R == &getInitializer())
    return not getOnlyOp<LocalVariableOp>(R);

  return &R == &getExpression();
}

void ForOp::build(mlir::OpBuilder &Builder,
                  mlir::OperationState &State,
                  LoopOpInterface OtherLoop) {
  buildLoop(Builder, State, 4, OtherLoop);
}

mlir::ParseResult ForOp::parse(mlir::OpAsmParser &Parser,
                               mlir::OperationState &Result) {
  mlir::IntegerAttr LabelMaskAttr;
  llvm::SmallVector<mlir::OpAsmParser::UnresolvedOperand, 2> LabelOperands;
  mlir::SMLoc LabelOperandsLoc = Parser.getCurrentLocation();

  if (parseCliftLoopLabels(Parser, LabelMaskAttr, LabelOperands))
    return mlir::failure();

  mlir::Type InitType = {};

  auto InitRegion = std::make_unique<mlir::Region>();
  if (Parser.parseOptionalKeyword("init").succeeded()) {
    if (Parser.parseOptionalColon().succeeded()) {
      if (Parser.parseType(InitType).failed())
        return mlir::failure();
    }

    if (Parser.parseRegion(*InitRegion).failed())
      return mlir::failure();
  }

  auto ParseRegion = [&Parser,
                      &InitType](mlir::Region &R) -> mlir::LogicalResult {
    llvm::SmallVector<mlir::OpAsmParser::Argument, 1> Arguments;

    mlir::SMLoc OperandLoc = Parser.getCurrentLocation();
    mlir::OpAsmParser::UnresolvedOperand Operand;

    if (Parser.parseOptionalLParen().succeeded()) {
      if (Parser.parseOperand(Operand).failed())
        return mlir::failure();
      if (Parser.parseRParen().failed())
        return mlir::failure();

      if (not InitType) {
        return Parser.emitError(OperandLoc,
                                "Region operand requires specifying the type "
                                "of the variable declared in the init region "
                                "of this operation.");
      }

      Arguments.emplace_back(Operand, InitType);
    }

    if (Parser.parseRegion(R, Arguments).failed())
      return mlir::failure();

    return mlir::success();
  };

  auto CondRegion = std::make_unique<mlir::Region>();
  if (Parser.parseOptionalKeyword("cond").succeeded()) {
    if (ParseRegion(*CondRegion).failed())
      return mlir::failure();
  }

  auto NextRegion = std::make_unique<mlir::Region>();
  if (Parser.parseOptionalKeyword("next").succeeded()) {
    if (ParseRegion(*NextRegion).failed())
      return mlir::failure();
  }

  if (Parser.parseKeyword("body").failed())
    return mlir::failure();

  auto BodyRegion = std::make_unique<mlir::Region>();
  if (ParseRegion(*BodyRegion).failed())
    return mlir::failure();

  if (Parser.parseOptionalAttrDictWithKeyword(Result.attributes))
    return mlir::failure();

  if (Parser
        .resolveOperands(LabelOperands,
                         LabelType::get(Parser.getContext()),
                         LabelOperandsLoc,
                         Result.operands)
        .failed())
    return mlir::failure();

  Result.addAttribute(clift::impl::LoopLabelMaskAttrName, LabelMaskAttr);
  Result.addRegion(std::move(InitRegion));
  Result.addRegion(std::move(CondRegion));
  Result.addRegion(std::move(NextRegion));
  Result.addRegion(std::move(BodyRegion));

  return mlir::success();
}

void ForOp::print(mlir::OpAsmPrinter &Printer) {
  mlir::Type InitType = {};

  auto SetInitType = [&InitType](mlir::Region &R) {
    if (not InitType and R.getNumArguments() != 0)
      InitType = R.getArgument(0).getType();
  };

  SetInitType(getCondition());
  SetInitType(getExpression());
  SetInitType(getBody());

  printCliftLoopLabels(Printer, *this, getLabelMaskAttr(), getLabels());

  if (InitType or not getInitializer().empty()) {
    Printer << " init ";

    if (InitType) {
      Printer << ':';
      Printer << ' ';
      Printer.printType(InitType);
      Printer << ' ';
    }

    Printer.printRegion(getInitializer());
  }

  auto PrintRegion = [&Printer](mlir::Region &R) {
    if (R.getNumArguments() != 0) {
      Printer << '(';
      Printer.printOperand(R.getArgument(0));
      Printer << ')';
      Printer << ' ';
    }

    Printer.printRegion(R, /*printEntryBlockArgs=*/false);
  };

  if (not getCondition().empty()) {
    Printer << " cond ";
    PrintRegion(getCondition());
  }

  if (not getExpression().empty()) {
    Printer << " next ";
    PrintRegion(getExpression());
  }

  Printer << " body ";
  PrintRegion(getBody());

  Printer.printOptionalAttrDictWithKeyword(getOperation()->getAttrs(),
                                           clift::impl::LoopLabelMaskAttrName);
}

mlir::LogicalResult ForOp::verify() {
  mlir::Region &Initializer = getInitializer();

  mlir::Type InitType = {};
  if (not Initializer.empty()) {
    mlir::Operation *Op = getOnlyOp(Initializer);

    if (not Op or not mlir::isa<ExpressionStatementOp, LocalVariableOp>(Op)) {
      return emitOpError() << getOperationName()
                           << " initializer region must be empty or contain"
                              " exactly one expression statement or local"
                              " variable declaration.";
    }

    if (auto Local = mlir::dyn_cast<LocalVariableOp>(Op))
      InitType = Local.getType();
  }

  auto CheckRegionArguments =
    [this, &InitType](llvm::StringRef Name,
                      mlir::Region &R) -> mlir::LogicalResult {
    if (R.getNumArguments() != 0) {
      if (R.getNumArguments() != 1) {
        return emitOpError() << getOperationName() << " " << Name
                             << " region may have no more than one argument.";
      }

      if (R.getArgument(0).getType() != InitType) {
        return emitOpError() << getOperationName() << " " << Name
                             << " region argument type must match the type of"
                                " the local variable declaration contained in "
                                " the init region.";
      }
    }

    return mlir::success();
  };

  if (CheckRegionArguments("condition", getCondition()).failed())
    return mlir::failure();
  if (CheckRegionArguments("expression", getExpression()).failed())
    return mlir::failure();
  if (CheckRegionArguments("body", getBody()).failed())
    return mlir::failure();

  return mlir::success();
}

bool ForOp::isIndirectlyNoFallthrough() {
  // A for-statement may omit its condition, and one that does never ends by
  // failing it.
  mlir::Region &Condition = getCondition();
  if (not Condition.empty() and not isTriviallyTrue(Condition))
    return false;

  return not hasEarlyBreak(*this);
}

//===------------------------------- GotoOp -------------------------------===//

MakeLabelOp GotoOp::getLabelOp() {
  return getLabel().getDefiningOp<MakeLabelOp>();
}

mlir::LogicalResult GotoOp::verify() {
  mlir::Operation *Assignment = getLabelAssignmentOp();

  if (mlir::isa<LoopOpInterface>(Assignment)) {
    if (Assignment->isAncestor(getOperation()))
      return emitOpError() << getOperationName()
                           << " may not target a nesting loop label.";
  }

  return mlir::success();
}

//===-------------------------------- IfOp --------------------------------===//

unsigned IfOp::getStatementRegionCount() {
  return 2;
}

mlir::Region &IfOp::getStatementRegion(unsigned Index) {
  revng_assert(Index < 2);
  return Index == 0 ? getThen() : getElse();
}

unsigned IfOp::getExpressionRegionCount() {
  return 1;
}

mlir::Region &IfOp::getExpressionRegion(unsigned Index) {
  revng_assert(Index == 0);
  return getCondition();
}

static bool isIndirectlyNoFallthroughImpl(BranchOpInterface Branch) {
  for (mlir::Region &R : Branch.getBranchRegions()) {
    if (not clift::isIndirectlyNoFallthrough(R))
      return false;
  }
  return true;
}

bool IfOp::isIndirectlyNoFallthrough() {
  return isIndirectlyNoFallthroughImpl(*this);
}

//===--------------------------- LocalVariableOp --------------------------===//

unsigned LocalVariableOp::getExpressionRegionCount() {
  return 1;
}

mlir::Region &LocalVariableOp::getExpressionRegion(unsigned Index) {
  revng_assert(Index == 0);
  return getInitializer();
}

mlir::Value
LocalVariableOp::getBlockArgumentVariable(mlir::BlockArgument Argument) {
  return *this;
}

mlir::ParseResult LocalVariableOp::parse(mlir::OpAsmParser &Parser,
                                         mlir::OperationState &Result) {
  if (Parser.parseColon())
    return mlir::failure();

  mlir::Type Type;
  if (Parser.parseType(Type))
    return mlir::failure();

  auto Initializer = std::make_unique<::mlir::Region>();
  if (Parser.parseOptionalEqual().succeeded()) {
    llvm::SmallVector<mlir::OpAsmParser::Argument, 1> Arguments;

    if (Parser.parseOptionalLParen().succeeded()) {
      mlir::OpAsmParser::UnresolvedOperand Operand;
      if (Parser.parseOperand(Operand).failed())
        return mlir::failure();
      if (Parser.parseRParen().failed())
        return mlir::failure();
      Arguments.emplace_back(Operand, Type);
    }

    if (Parser.parseRegion(*Initializer, Arguments).failed())
      return mlir::failure();
  }

  if (Parser.parseOptionalAttrDictWithKeyword(Result.attributes))
    return mlir::failure();

  Result.addRegion(std::move(Initializer));
  Result.addTypes({ Type });

  return mlir::success();
}

void LocalVariableOp::print(mlir::OpAsmPrinter &Printer) {
  Printer << " : ";
  Printer << getType();

  if (mlir::Region &R = getInitializer(); not R.empty()) {
    Printer << " = ";
    if (R.getNumArguments() != 0) {
      Printer << '(';
      Printer.printOperand(R.getArgument(0));
      Printer << ')';
      Printer << ' ';
    }
    Printer.printRegion(R, /*printEntryBlockArgs=*/false);
  }

  Printer.printOptionalAttrDictWithKeyword(getOperation()->getAttrs());
}

mlir::LogicalResult LocalVariableOp::verify() {
  if (mlir::Region &R = getInitializer(); not R.empty()) {
    if (R.getNumArguments() != 0) {
      if (R.getNumArguments() != 1) {
        return emitOpError() << getOperationName()
                             << " initializer region may have no more than one"
                                " argument.";
      }

      if (R.getArgument(0).getType() != getType()) {
        return emitOpError() << getOperationName()
                             << " initializer region argument type must match "
                                " the local variable type.";
      }
    }

    if (not equivalent(getExpressionType(R), getType()))
      return emitOpError() << getOperationName()
                           << " initializer type must match the variable type";
  }

  return mlir::success();
}

//===----------------------------- MakeLabelOp ----------------------------===//

LabelAssignmentOpInterface MakeLabelOp::getAssignment() {
  for (mlir::OpOperand &Use : getResult().getUses()) {
    if (auto Op = mlir::dyn_cast<LabelAssignmentOpInterface>(Use.getOwner()))
      return Op;
  }
  return {};
}

static std::pair<size_t, size_t> getNumLabelUsers(MakeLabelOp Op) {
  size_t Assignments = 0;
  size_t Jumps = 0;
  for (mlir::OpOperand &Operand : Op.getResult().getUses()) {
    if (mlir::isa<LabelAssignmentOpInterface>(Operand.getOwner()))
      ++Assignments;
    else if (mlir::isa<JumpStatementOpInterface>(Operand.getOwner()))
      ++Jumps;
  }
  return { Assignments, Jumps };
}

mlir::LogicalResult MakeLabelOp::canonicalize(MakeLabelOp Op,
                                              mlir::PatternRewriter &Rewriter) {
  const auto [Assignments, Jumps] = getNumLabelUsers(Op);

  if (Jumps != 0)
    return mlir::failure();

  if (Assignments != 0) {
    mlir::Operation *AssignmentOp = Op.getAssignment();
    revng_assert(AssignmentOp != nullptr);

    if (auto AssignOp = mlir::dyn_cast<AssignLabelOp>(AssignmentOp)) {
      Rewriter.eraseOp(AssignOp);
    } else if (auto LoopOp = mlir::dyn_cast<LoopOpInterface>(AssignmentOp)) {
      if (Op.getResult() == LoopOp.getBreakLabel())
        LoopOp.setBreakLabel(nullptr);
      else if (Op.getResult() == LoopOp.getContinueLabel())
        LoopOp.setContinueLabel(nullptr);
    }
  }

  Rewriter.eraseOp(Op);
  return mlir::success();
}

mlir::LogicalResult MakeLabelOp::verify() {
  const auto [Assignments, Jumps] = getNumLabelUsers(*this);

  if (Assignments > 1)
    return emitOpError() << getOperationName()
                         << " may only have one assignment.";

  if (Jumps != 0 and Assignments == 0)
    return emitOpError() << getOperationName()
                         << " with a use by a jump operation must have an"
                            " assignment.";

  return mlir::success();
}

//===------------------------------ RequireOp -----------------------------===//

LocalVariableOp RequireOp::getLocalOp() {
  return getLocal().getDefiningOp<LocalVariableOp>();
}

mlir::LogicalResult RequireOp::verify() {
  if (not getLocalOp())
    return emitOpError() << getOperationName()
                         << " operand must be defined by clift.local.";

  return mlir::success();
}

//===------------------------------ ReturnOp ------------------------------===//

unsigned ReturnOp::getExpressionRegionCount() {
  return 1;
}

mlir::Region &ReturnOp::getExpressionRegion(unsigned Index) {
  revng_assert(Index == 0);
  return getResult();
}

mlir::LogicalResult ReturnOp::verify() {
  mlir::Region &Expression = getResult();

  mlir::Type ExprType = Expression.empty() ? mlir::Type() :
                                             getExpressionType(Expression);

  if (ExprType and not clift::unwrapped_isa<VoidType, ValueType>(ExprType))
    return emitOpError() << getOperationName()
                         << " expression must have void or value type.";

  if (auto Function = getOperation()->getParentOfType<FunctionOp>()) {
    mlir::Type ReturnType = Function.getReturnType();
    mlir::Type UnqualifiedExprType = ExprType ? clift::removeConst(ExprType) :
                                                mlir::Type();

    if (clift::unwrapped_isa<VoidType>(ReturnType)) {
      if (ExprType)
        return emitOpError() << " cannot return expression in function "
                                " returning void.";
    } else if (UnqualifiedExprType != ReturnType) {
      return emitOpError() << getOperationName()
                           << " expression type must match the function return"
                              " type.";
    }
  }

  return mlir::success();
}

//===------------------------------ SwitchOp ------------------------------===//

unsigned SwitchOp::getStatementRegionCount() {
  return getOperation()->getRegions().size() - 1;
}

mlir::Region &SwitchOp::getStatementRegion(unsigned Index) {
  return getOperation()->getRegions()[Index + 1];
}

unsigned SwitchOp::getExpressionRegionCount() {
  return 1;
}

mlir::Region &SwitchOp::getExpressionRegion(unsigned Index) {
  revng_assert(Index == 0);
  return getCondition();
}

bool SwitchOp::isIndirectlyNoFallthrough() {
  return isIndirectlyNoFallthroughImpl(*this);
}

mlir::Type SwitchOp::getConditionType() {
  return getExpressionType(getConditionRegion());
}

void SwitchOp::build(mlir::OpBuilder &OdsBuilder,
                     mlir::OperationState &OdsState,
                     SwitchCaseArrayAttr CaseAttribute) {
  build(OdsBuilder, OdsState, CaseAttribute, CaseAttribute.getRegionCount());
}

mlir::ParseResult SwitchOp::parse(mlir::OpAsmParser &Parser,
                                  mlir::OperationState &Result) {
  // Condition region:
  Result.addRegion(std::make_unique<mlir::Region>());

  // Default case region:
  Result.addRegion(std::make_unique<mlir::Region>());

  if (Parser.parseRegion(*Result.regions[0]).failed())
    return Parser.emitError(Parser.getCurrentLocation(),
                            "Expected switch condition region");

  unsigned CaseRegionIndex = 0;
  llvm::SmallVector<SwitchCase, 16> Cases;

  while (Parser.parseOptionalKeyword("case").succeeded()) {
    auto ParseCase = [&]() -> mlir::LogicalResult {
      uint64_t CaseValue;
      if (Parser.parseInteger(CaseValue).failed())
        return mlir::failure();

      Cases.emplace_back(CaseRegionIndex, CaseValue);
      return mlir::success();
    };

    if (Parser.parseOptionalLParen().succeeded()) {
      if (Parser.parseCommaSeparatedList(ParseCase).failed())
        return mlir::failure();

      if (Parser.parseRParen().failed())
        return mlir::failure();
    } else {
      if (ParseCase().failed())
        return mlir::failure();
    }

    auto R = std::make_unique<mlir::Region>();
    if (Parser.parseRegion(*R).failed())
      return Parser.emitError(Parser.getCurrentLocation(),
                              "Expected switch case region");

    Result.addRegion(std::move(R));
    ++CaseRegionIndex;
  }

  if (Parser.parseOptionalKeyword("default").succeeded()) {
    if (Parser.parseRegion(*Result.regions[1]).failed())
      return Parser.emitError(Parser.getCurrentLocation(),
                              "Expected switch default region");
  }

  Result.attributes.set("cases",
                        SwitchCaseArrayAttr::get(Parser.getContext(), Cases));

  if (Parser.parseOptionalAttrDictWithKeyword(Result.attributes).failed())
    return mlir::failure();

  auto A = SwitchCaseArrayAttr::get(Parser.getContext(), Cases);
  revng_assert(Result.regions.size() == A.getRegionCount() + 2);

  return mlir::success();
}

void SwitchOp::print(mlir::OpAsmPrinter &Printer) {
  Printer << ' ';
  Printer.printRegion(getConditionRegion());

  for (unsigned I = 0, C = getCaseRegionCount(); I < C; ++I) {
    Printer << " case ";

    auto CaseValues = getCaseValues(I);
    if (CaseValues.size() == 1) {
      Printer << CaseValues.front();
    } else {
      Printer << '(';
      for (auto [J, V] : llvm::enumerate(CaseValues)) {
        if (J != 0)
          Printer << ", ";
        Printer << V;
      }
      Printer << ')';
    }

    Printer << ' ';
    Printer.printRegion(getCaseRegion(I));
  }

  if (hasDefaultCase()) {
    Printer << " default ";
    Printer.printRegion(getDefaultCaseRegion());
  }

  static constexpr llvm::StringRef Elided[] = { "cases" };
  Printer.printOptionalAttrDictWithKeyword(getOperation()->getAttrs(), Elided);
}

mlir::LogicalResult SwitchOp::verify() {
  if (not unwrapped_isa<IntegralType>(getExpressionType(getCondition())))
    return emitOpError() << getOperationName()
                         << " condition requires an integer type.";

  // One region for the condition, one for the default case and N for others.
  if (getNumRegions() != 2 + getCases().getRegionCount())
    return emitOpError() << getOperationName()
                         << " must have a case value for each case region.";

  return mlir::success();
}

//===------------------------------- WhileOp ------------------------------===//

unsigned WhileOp::getStatementRegionCount() {
  return 1;
}

mlir::Region &WhileOp::getStatementRegion(unsigned Index) {
  revng_assert(Index == 0);
  return getBody();
}

unsigned WhileOp::getExpressionRegionCount() {
  return 1;
}

mlir::Region &WhileOp::getExpressionRegion(unsigned Index) {
  revng_assert(Index == 0);
  return getCondition();
}

void WhileOp::build(mlir::OpBuilder &Builder,
                    mlir::OperationState &State,
                    LoopOpInterface OtherLoop) {
  buildLoop(Builder, State, 2, OtherLoop);
}

bool WhileOp::isIndirectlyNoFallthrough() {
  return isTriviallyTrue(getCondition()) and not hasEarlyBreak(*this);
}

//===----------------------------- Expressions ----------------------------===//

//===------------------------------- TestOp -------------------------------===//

mlir::LogicalResult TestOp::canonicalize(TestOp Op,
                                         mlir::PatternRewriter &Rewriter) {
  mlir::Value Operand = Op.getValue();

  if (not mlir::isa<BoolType>(Operand.getType()))
    return mlir::failure();

  Rewriter.replaceAllUsesWith(Op, Operand);
  return mlir::success();
}

//===--------------------------- ImplicitCastOp ---------------------------===//

mlir::LogicalResult ImplicitCastOp::verify() {
  CDialect Dialect = getCDialect(getOperation());

  // Conversion from void pointer to another pointer type is always considered
  // implicit when the converted expression is a null pointer constant.
  if (isNullPointerConstantInC(getValue()))
    Dialect.ImplicitVoidPointerConversions = true;

  if (!isImplicitlyConvertibleInC(getValue().getType(), getType(), Dialect))
    return emitOpError() << getOperationName()
                         << " conversion is not implicit.";

  return mlir::success();
}

//===----------------------------- ImmediateOp ----------------------------===//

// For the purposes of the assembly syntax, the signedness of the immediate type
// is ignored. The entire signed-min to unsigned-max range of values for a given
// bit-width is accepted, but all values are printed as if signed. This is the
// best choice because the immediate typing rarely has any correspondence with
// the meaning of the value, and so uniformity of representation is more useful
// than matching the value to the type.

mlir::ParseResult ImmediateOp::parse(mlir::OpAsmParser &Parser,
                                     mlir::OperationState &Result) {
  llvm::APInt Value;
  if (Parser.parseInteger(Value).failed())
    return mlir::failure();

  if (Parser.parseOptionalAttrDict(Result.attributes).failed())
    return mlir::failure();

  if (Parser.parseColon().failed())
    return mlir::failure();

  mlir::Type Type;
  if (Parser.parseType(Type).failed())
    return mlir::failure();

  if (clift::unwrapped_isa<IntegralType>(Type)) {
    unsigned Width = getObjectSize(Type) * 8;
    if (Value.getBitWidth() != Width) {
      if (Value.isSignBitSet()) {
        if (Value.getSignificantBits() <= Width)
          Value = Value.sextOrTrunc(Width);
      } else {
        if (Value.getActiveBits() <= Width)
          Value = Value.zextOrTrunc(Width);
      }
    }
  }

  Result.addTypes(Type);
  Result.addAttribute("value",
                      mlir::IntegerAttr::get(Parser.getContext(),
                                             llvm::APSInt(Value)));

  return mlir::success();
}

void ImmediateOp::print(mlir::OpAsmPrinter &Printer) {
  Printer << ' ';
  getValue().print(Printer.getStream(), /*isSigned=*/true);
  Printer.printOptionalAttrDict(getOperation()->getAttrs(), { "value" });
  Printer << " : ";
  Printer << getType();
}

mlir::LogicalResult ImmediateOp::verify() {
  const llvm::APInt &Value = getValue();

  if (Value.getBitWidth() != getObjectSize(getType()) * 8)
    return emitOpError() << getOperationName() << " value out of range.";

  return mlir::success();
}

//===---------------------------- FImmediateOp ----------------------------===//

mlir::ParseResult FImmediateOp::parse(mlir::OpAsmParser &Parser,
                                      mlir::OperationState &Result) {
  mlir::SMLoc ValueLoc = Parser.getCurrentLocation();

  // Skip the floating point token for now:
  {
    double Ignored;
    if (Parser.parseFloat(Ignored).failed())
      return mlir::failure();
  }

  llvm::StringRef ValueToken = llvm::StringRef(ValueLoc.getPointer(),
                                               Parser.getCurrentLocation()
                                                   .getPointer()
                                                 - ValueLoc.getPointer())
                                 .rtrim();

  if (ValueToken.starts_with("-"))
    return Parser.emitError(ValueLoc) << "Expected non-negative real number.";

  if (ValueToken.starts_with_insensitive("0x"))
    return Parser.emitError(ValueLoc) << "Expected decimal real number.";

  if (Parser.parseOptionalAttrDict(Result.attributes).failed())
    return mlir::failure();

  if (Parser.parseColon().failed())
    return mlir::failure();

  mlir::Type Type;
  if (Parser.parseType(Type))
    return mlir::failure();

  mlir::FloatAttr
    ValueAttr = mlir::FloatAttr::get(mlir::FloatType::getF64(Parser
                                                               .getContext()),
                                     0.0);

  if (auto FT = clift::unwrapped_dyn_cast<FloatType>(Type)) {
    llvm::APFloat Value(FT.getFloatSemantics());

    // The default rounding mode of IEEE 754 (nearest ties to even) is used to
    // ensure that the value is always round-tripped correctly.
    auto E = Value.convertFromString(ValueToken,
                                     llvm::APFloat::rmNearestTiesToEven);

    if (llvm::errorToBool(E.takeError()))
      return Parser.emitError(ValueLoc) << "Expected real number";

    ValueAttr = mlir::FloatAttr::get(FT.getBuiltinFloatType(), Value);
  }

  Result.addTypes(Type);
  Result.addAttribute("value", std::move(ValueAttr));

  return mlir::success();
}

void FImmediateOp::print(mlir::OpAsmPrinter &Printer) {
  llvm::SmallString<32> Value;
  getValue().toString(Value);

  // APFloat::toString omits the decimal point from integral values, which would
  // then be lexed as integer literals and rejected by the parser.
  if (not Value.str().contains('.'))
    Value += ".0";

  Printer << ' ' << Value;
  Printer.printOptionalAttrDict(getOperation()->getAttrs(), { "value" });
  Printer << " : ";
  Printer << getType();
}

mlir::LogicalResult FImmediateOp::verify() {
  const llvm::APFloat &Value = getValue();

  if (&Value.getSemantics() != &getFloatType().getFloatSemantics())
    return emitOpError() << getOperationName()
                         << " value format does not match the operation type.";

  if (Value.isNegative())
    return emitOpError() << getOperationName() << " value is negative.";

  if (not Value.isFinite())
    return emitOpError() << getOperationName() << " value is non-finite.";

  return mlir::success();
}

//===------------------------------ StringOp ------------------------------===//

bool StringOp::isLvalueExpression() {
  return true;
}

mlir::LogicalResult StringOp::verify() {
  auto ArrayT = mlir::dyn_cast<ArrayType>(getType());
  if (not ArrayT or not isConst(ArrayT))
    return emitOpError() << getOperationName()
                         << " result must have const array type.";

  auto CharT = mlir::dyn_cast<IntegerType>(ArrayT.getElementType());
  if (not CharT or CharT.getSize() != 1)
    return emitOpError() << getOperationName()
                         << " result element type must be an 8-bit wide"
                            " primitive integer type.";

  if (ArrayT.getElementsCount() != getValue().size() + 1)
    return emitOpError() << getOperationName()
                         << " result type length must match string length"
                            " (including null terminator).";

  return mlir::success();
}

//===------------------- Pointer arithmetic expressions -------------------===//

mlir::ParseResult static parseCliftPointerArithmeticOpTypes(mlir::OpAsmParser
                                                              &Parser,
                                                            mlir::Type &Result,
                                                            mlir::Type &Lhs,
                                                            mlir::Type &Rhs) {
  mlir::SMLoc TypesLoc = Parser.getCurrentLocation();

  if (Parser.parseType(Lhs).failed())
    return mlir::failure();

  if (Parser.parseComma().failed())
    return mlir::failure();

  if (Parser.parseType(Rhs).failed())
    return mlir::failure();

  auto LhsPT = clift::unwrapped_dyn_cast<PointerType>(Lhs);
  auto RhsPT = clift::unwrapped_dyn_cast<PointerType>(Rhs);

  if (static_cast<bool>(LhsPT) == static_cast<bool>(RhsPT))
    return Parser.emitError(TypesLoc, "Expected exactly one pointer type.");

  Result = clift::removeConst(LhsPT ? Lhs : Rhs);

  return mlir::success();
}

static void printCliftPointerArithmeticOpTypes(mlir::OpAsmPrinter &Printer,
                                               mlir::Operation *Op,
                                               mlir::Type Result,
                                               mlir::Type Lhs,
                                               mlir::Type Rhs) {
  Printer << Lhs;
  Printer << ',';
  Printer << Rhs;
}

static mlir::LogicalResult verifyPointerArithmeticOp(ExpressionOpInterface Op) {
  mlir::Type LhsT = Op->getOperand(0).getType();
  mlir::Type RhsT = Op->getOperand(1).getType();

  auto LhsPT = clift::unwrapped_dyn_cast<PointerType>(LhsT);
  auto RhsPT = clift::unwrapped_dyn_cast<PointerType>(RhsT);

  if (static_cast<bool>(LhsPT) == static_cast<bool>(RhsPT))
    return Op->emitOpError() << "requires exactly one pointer operand.";

  auto PtrType = LhsPT ? LhsPT : RhsPT;
  auto IntType = clift::unwrapped_dyn_cast<IntegerType>(LhsPT ? RhsT : LhsT);

  if (not IntType)
    return Op->emitOpError() << "requires an integer operand.";

  if (mlir::isa<PtrSubOp>(Op)) {
    if (not LhsPT)
      return Op->emitOpError() << "left operand must have pointer type.";
  }

  if (IntType.getSize() != PtrType.getPointerSize())
    return Op->emitOpError() << "pointer and integer operand sizes must "
                                "match.";

  if (not clift::unwrapped_isa<ObjectType>(PtrType.getPointeeType()))
    return Op->emitOpError() << "operand pointee must have object type.";

  if (Op.getType() != removeConst(LhsPT ? LhsT : RhsT))
    return Op->emitOpError() << "result and pointer operand types must match.";

  return mlir::success();
}

unsigned
clift::impl::getPointerArithmeticPointerOperandIndex(mlir::Operation *Op) {
  return clift::unwrapped_isa<PointerType>(Op->getOperand(0).getType()) ? 0 : 1;
}

unsigned
clift::impl::getPointerArithmeticOffsetOperandIndex(mlir::Operation *Op) {
  return clift::unwrapped_isa<PointerType>(Op->getOperand(0).getType()) ? 1 : 0;
}

//===------------------------------ PtrAddOp ------------------------------===//

mlir::LogicalResult PtrAddOp::verify() {
  return verifyPointerArithmeticOp(getOperation());
}

//===------------------------------ PtrSubOp ------------------------------===//

mlir::LogicalResult PtrSubOp::verify() {
  return verifyPointerArithmeticOp(getOperation());
}

//===------------------------------ PtrDiffOp -----------------------------===//

mlir::LogicalResult PtrDiffOp::verify() {
  auto LHS = clift::unwrapped_cast<PointerType>(getLhs().getType());
  auto RHS = clift::unwrapped_cast<PointerType>(getRhs().getType());

  if (not clift::equivalent(clift::unwrapTypedefs(LHS.getPointeeType()),
                            clift::unwrapTypedefs(RHS.getPointeeType())))
    return emitOpError() << getOperationName()
                         << " operand pointee types must be equal (ignoring"
                            " cv-qualifiers).";

  if (not clift::unwrapped_isa<ObjectType>(LHS.getPointeeType()))
    return emitOpError() << getOperationName()
                         << " operand pointee must have object type.";

  auto IntType = mlir::dyn_cast<IntegerType>(getType());
  if (not IntType or not IntType.isSigned()
      or IntType.getSize() != LHS.getPointerSize())
    return emitOpError() << getOperationName()
                         << " result must have primitive signed integer type"
                            " with size matching that of the operand type.";

  return mlir::success();
}

//===------------------------------- DecayOp ------------------------------===//

LvalueToRvalueConversion
DecayOp::lvalueToRvalueConversion(mlir::OpOperand &Operand) {
  revng_assert(Operand.getOwner() == getOperation());
  return LvalueToRvalueConversion::No;
}

void DecayOp::build(mlir::OpBuilder &Builder,
                    mlir::OperationState &State,
                    mlir::Value Operand,
                    uint64_t PointerSize) {
  mlir::Type OpType = Operand.getType();
  mlir::Type Pointee;
  if (auto Array = clift::unwrapped_dyn_cast<ArrayType>(OpType)) {
    Pointee = Array.getElementType();
    if (isConst(OpType))
      Pointee = addConst(Pointee);
  } else if (auto Function = clift::unwrapped_dyn_cast<FunctionType>(OpType)) {
    Pointee = Function;
  }

  mlir::Type Type = PointerType::get(Pointee, PointerSize);

  build(Builder, State, Type, Operand);
}

//===----------------------------- PtrResizeOp ----------------------------===//

mlir::LogicalResult PtrResizeOp::verify() {
  auto ResT = getType();
  auto ArgT = getValueType();

  if (getObjectSize(ResT) == getObjectSize(ArgT))
    return emitOpError() << getOperationName()
                         << " operand size must not match the result.";

  return mlir::success();
}

//===----------------------------- AddressofOp ----------------------------===//

LvalueToRvalueConversion
AddressofOp::lvalueToRvalueConversion(mlir::OpOperand &Operand) {
  revng_assert(Operand.getOwner() == getOperation());
  return LvalueToRvalueConversion::No;
}

//===---------------------------- IndirectionOp ---------------------------===//

bool IndirectionOp::isLvalueExpression() {
  return true;
}

//===------------------------------ AssignOp ------------------------------===//

bool AssignOp::isLvalueExpression() {
  return true;
}

LvalueToRvalueConversion
AssignOp::lvalueToRvalueConversion(mlir::OpOperand &Operand) {
  revng_assert(Operand.getOwner() == getOperation());

  // The left (assigned) operand does not apply l-value-to-r-value conversions.
  return Operand.getOperandNumber() == 0 ? LvalueToRvalueConversion::No :
                                           LvalueToRvalueConversion::Yes;
}

//===--------------------------- DirectAccessOp ---------------------------===//

template<typename OpT>
static mlir::LogicalResult verifyAccessOp(OpT Op, ClassType Class) {
  auto Fields = Class.getFields();

  const uint64_t Index = Op.getMemberIndex();
  if (Index >= Fields.size())
    return Op.emitOpError() << Op.getOperationName()
                            << " struct or union member index out of range.";

  auto FieldType = Fields[Index].getType();

  // If the object is const-qualified, then the accessed subobject must be too.
  if (isConst(Class))
    FieldType = addConst(FieldType);

  if (Op.getType() != FieldType)
    return Op.emitOpError() << Op.getOperationName()
                            << " result type must match the accessed member"
                               " type.";

  return mlir::success();
}

bool DirectAccessOp::isLvalueExpression() {
  return clift::isLvalueExpression(getValue());
}

LvalueToRvalueConversion
DirectAccessOp::lvalueToRvalueConversion(mlir::OpOperand &Operand) {
  revng_assert(Operand.getOwner() == getOperation());

  // Direct member accesses are transparent to l-value-to-r-value conversion. In
  // other words, an l-value-to-r-value is applied to this operand, if one is
  // applied to the result of this operation.
  return LvalueToRvalueConversion::Transparent;
}

ClassType DirectAccessOp::getClassType() {
  auto ObjectType = unwrapTypedefs(getValue().getType());
  return mlir::cast<ClassType>(removeConst(ObjectType));
}

void DirectAccessOp::build(mlir::OpBuilder &Builder,
                           mlir::OperationState &State,
                           mlir::Value Operand,
                           uint64_t MemberIndex) {
  auto Class = clift::unwrapped_cast<ClassType>(Operand.getType());
  auto Type = Class.getFields()[MemberIndex].getType();

  if (isConst(Operand.getType()))
    Type = addConst(Type);

  build(Builder, State, Type, Operand, MemberIndex);
}

mlir::LogicalResult DirectAccessOp::verify() {
  auto Class = mlir::dyn_cast<ClassType>(collapseTypedefs(getValue()
                                                            .getType()));
  if (not Class)
    return emitOpError() << getOperationName()
                         << " operand must have struct or union type.";

  return verifyAccessOp(*this, Class);
}

//===-------------------------- IndirectAccessOp --------------------------===//

bool IndirectAccessOp::isLvalueExpression() {
  return true;
}

ClassType IndirectAccessOp::getClassType() {
  auto PtrType = clift::unwrapped_cast<PointerType>(getValue().getType());
  auto ObjectType = unwrapTypedefs(PtrType.getPointeeType());
  return mlir::cast<ClassType>(removeConst(ObjectType));
}

void IndirectAccessOp::build(mlir::OpBuilder &Builder,
                             mlir::OperationState &State,
                             mlir::Value Operand,
                             uint64_t MemberIndex) {
  auto Pointer = clift::unwrapped_cast<PointerType>(Operand.getType());
  auto Class = clift::unwrapped_cast<ClassType>(Pointer.getPointeeType());
  auto Type = Class.getFields()[MemberIndex].getType();

  if (isConst(Pointer.getPointeeType()))
    Type = addConst(Type);

  build(Builder, State, Type, Operand, MemberIndex);
}

mlir::LogicalResult IndirectAccessOp::verify() {
  auto PtrType = clift::unwrapped_dyn_cast<PointerType>(getValue().getType());
  if (not PtrType)
    return emitOpError() << getOperationName()
                         << " operand must have pointer type.";

  auto Class = mlir::dyn_cast<ClassType>(collapseTypedefs(PtrType
                                                            .getPointeeType()));
  if (not Class)
    return emitOpError() << getOperationName()
                         << " operand must have pointer to struct or union"
                            " type.";

  return verifyAccessOp(*this, Class);
}

//===----------------------------- SubscriptOp ----------------------------===//

bool SubscriptOp::isLvalueExpression() {
  return true;
}

//===------------------------------- CommaOp ------------------------------===//

bool CommaOp::isLvalueExpression() {
  return clift::isLvalueExpression(getRhs());
}

bool CommaOp::isDiscardedOperand(mlir::OpOperand &Operand) {
  return &Operand == &getOperation()->getOpOperand(0);
}

//===-------------------------------- UseOp -------------------------------===//

bool UseOp::isLvalueExpression() {
  return true;
}

GlobalOpInterface UseOp::getUsedGlobal() {
  if (auto Module = getOperation()->getParentOfType<mlir::ModuleOp>()) {
    mlir::Operation
      *Op = mlir::SymbolTable::lookupSymbolIn(Module, getSymbolNameAttr());
    return mlir::cast_or_null<GlobalOpInterface>(Op);
  }
  return nullptr;
}

mlir::LogicalResult
UseOp::verifySymbolUses(mlir::SymbolTableCollection &SymbolTable) {
  auto Module = getOperation()->getParentOfType<mlir::ModuleOp>();
  mlir::Operation *Op = SymbolTable.lookupSymbolIn(Module, getSymbolNameAttr());

  if (auto V = mlir::dyn_cast_or_null<GlobalVariableOp>(Op)) {
    if (getType() != V.getType())
      return emitOpError() << getOperationName()
                           << " result type must match the type of the global"
                              " variable being referenced.";
  } else if (auto F = mlir::dyn_cast_or_null<FunctionOp>(Op)) {
    if (getType() != F.getFunctionType())
      return emitOpError() << getOperationName()
                           << " result type must match the type of the function"
                              " being referenced.";
  } else {
    return emitOpError() << getOperationName()
                         << " must reference a global variable or function in"
                            " the enclosing 'builtin.module' operation.";
  }

  return mlir::success();
}

//===-------------------------------- CallOp ------------------------------===//

static FunctionType unwrapCalleeType(mlir::Type CalleeType) {
  CalleeType = unwrapTypedefs(CalleeType);

  if (auto P = mlir::dyn_cast<PointerType>(CalleeType))
    CalleeType = unwrapTypedefs(P.getPointeeType());

  return mlir::dyn_cast<FunctionType>(CalleeType);
}

FunctionOp CallOp::getCalledFunction() {
  if (auto Use = getCallee().getDefiningOp<UseOp>()) {
    if (mlir::Operation *Global = Use.getUsedGlobal())
      return mlir::dyn_cast<FunctionOp>(Global);
  }
  return {};
}

FunctionType CallOp::getFunctionType() {
  return unwrapCalleeType(getCalleeType());
}

namespace {

using DefaultArgumentTypeProvider = llvm::function_ref<mlir::Type(unsigned)>;

/// Parses an argument list delimited by parentheses with optional operand
/// types. After parsing, default operand types may be provided.
///
/// Syntax examples:
///   (%0)
///   (%0, %1)
///   (%0 : !int32_t, %1)
///   (%0 : !int32_t, %1 : !int32_t)
class ArgumentListParser {
public:
  mlir::ParseResult parse(mlir::OpAsmParser &Parser, bool RequireTypes) {
    Location = Parser.getCurrentLocation();

    if (Parser.parseLParen().failed())
      return mlir::failure();

    if (Parser.parseOptionalRParen().failed()) {
      do {
        if (Parser.parseOperand(Operands.emplace_back()).failed())
          return mlir::failure();

        mlir::Type Type = {};
        if (Parser.parseOptionalColon().succeeded()) {
          if (Parser.parseType(Type).failed())
            return mlir::failure();
        } else if (RequireTypes) {
          // Parsing an optional colon already failed, but it was actually
          // required. The easiest way to produce the appropriate error message
          // is to try parsing a non-optional colon again.
          return Parser.parseColon();
        }

        Types.push_back(Type);
      } while (Parser.parseOptionalComma().succeeded());

      if (Parser.parseRParen().failed())
        return mlir::failure();
    }

    return mlir::success();
  }

  mlir::ParseResult resolveOperands(mlir::OpAsmParser &Parser,
                                    mlir::OperationState &Result) {
    return Parser.resolveOperands(Operands, Types, Location, Result.operands);
  }

  mlir::ParseResult
  resolveOperands(mlir::OpAsmParser &Parser,
                  mlir::OperationState &Result,
                  DefaultArgumentTypeProvider GetDefaultType) {
    for (auto [I, T] : llvm::enumerate(Types)) {
      if (not T) {
        if (mlir::Type DefaultType = GetDefaultType(I))
          T = removeConst(DefaultType);
      }
    }

    return resolveOperands(Parser, Result);
  }

private:
  mlir::SMLoc Location;
  llvm::SmallVector<mlir::OpAsmParser::UnresolvedOperand> Operands;
  llvm::SmallVector<mlir::Type> Types;
};

} // namespace

static void printArgumentList(mlir::OpAsmPrinter &Printer,
                              mlir::OperandRange Operands,
                              DefaultArgumentTypeProvider GetDefaultType) {
  Printer << '(';
  for (auto [I, V] : llvm::enumerate(Operands)) {
    if (I != 0)
      Printer << ", ";

    Printer << V;
    if (mlir::Type DefaultType = GetDefaultType(I))
      if (V.getType() != removeConst(DefaultType))
        Printer << " : " << V.getType();
  }
  Printer << ')';
}

static auto makeCallArgumentTypeAccessor(clift::FunctionType Function) {
  return [Function](unsigned I) -> mlir::Type {
    if (Function) {
      auto ParameterTypes = Function.getArgumentTypes();
      if (I < ParameterTypes.size())
        return ParameterTypes[I];
    }
    return {};
  };
}

mlir::ParseResult CallOp::parse(mlir::OpAsmParser &Parser,
                                mlir::OperationState &Result) {
  mlir::OpAsmParser::UnresolvedOperand FunctionOperand;
  if (Parser.parseOperand(FunctionOperand).failed())
    return mlir::failure();

  ArgumentListParser Arguments;
  if (Arguments.parse(Parser, /*RequireTypes=*/false).failed())
    return mlir::failure();

  if (Parser.parseOptionalAttrDict(Result.attributes).failed())
    return mlir::failure();

  if (Parser.parseColon().failed())
    return mlir::failure();

  mlir::SMLoc CalleeTypeLoc = Parser.getCurrentLocation();

  mlir::Type CalleeType;
  if (Parser.parseType(CalleeType).failed())
    return mlir::failure();

  FunctionType FunctionType = unwrapCalleeType(CalleeType);

  if (FunctionType)
    Result.addTypes(FunctionType.getResultTypes());
  else
    Result.addTypes({ VoidType::get(Parser.getContext()) });

  if (Parser.resolveOperand(FunctionOperand, CalleeType, Result.operands)
        .failed())
    return mlir::failure();

  if (Arguments
        .resolveOperands(Parser,
                         Result,
                         makeCallArgumentTypeAccessor(FunctionType))
        .failed())
    return mlir::failure();

  return mlir::success();
}

void CallOp::print(mlir::OpAsmPrinter &Printer) {
  FunctionType FunctionType = getFunctionType();

  Printer << ' ';
  Printer << getCallee();
  printArgumentList(Printer,
                    getArguments(),
                    makeCallArgumentTypeAccessor(FunctionType));

  Printer.printOptionalAttrDict(getOperation()->getAttrs(), {});
  Printer << ' ' << ':' << ' ' << getCalleeType();
}

mlir::LogicalResult CallOp::verify() {
  FunctionType FunctionType = unwrapCalleeType(getCalleeType());
  if (not FunctionType)
    return emitOpError() << getOperationName()
                         << " callee must have function or"
                            " pointer-to-function type.";

  auto ArgumentTypes = getArguments().getTypes();
  auto ParameterTypes = FunctionType.getArgumentTypes();

  if (ArgumentTypes.size() != ParameterTypes.size())
    return emitOpError() << getOperationName()
                         << " argument count must match the number of function"
                            " parameters.";

  for (auto &&[ArgumentT, ParameterT] :
       llvm::zip_equal(ArgumentTypes, ParameterTypes)) {
    if (removeConst(ArgumentT) != removeConst(ParameterT))
      return emitOpError() << getOperationName()
                           << " argument types must match the parameter types"
                              " of the function, ignoring qualifiers.";
  }

  if (getType() != removeConst(FunctionType.getReturnType()))
    return emitOpError() << getOperationName()
                         << " result type must match the return type of the"
                            " function, ignoring qualifiers.";

  return mlir::success();
}

//===----------------------------- AggregateOp ----------------------------===//

static auto makeAggregateArgumentTypeAccessor(mlir::Type Type) {
  auto UnderlyingType = unwrapTypedefs(Type);
  return [UnderlyingType](unsigned I) -> mlir::Type {
    if (auto Array = mlir::dyn_cast<ArrayType>(UnderlyingType))
      return Array.getElementType();

    if (auto Struct = mlir::dyn_cast<StructType>(UnderlyingType)) {
      auto Fields = Struct.getFields();
      return I < Fields.size() ? Fields[I].getType() : mlir::Type();
    }

    return {};
  };
}

mlir::ParseResult AggregateOp::parse(mlir::OpAsmParser &Parser,
                                     mlir::OperationState &Result) {
  ArgumentListParser Arguments;
  if (Arguments.parse(Parser, /*Requiretypes=*/false).failed())
    return mlir::failure();

  if (Parser.parseOptionalAttrDict(Result.attributes).failed())
    return mlir::failure();

  if (Parser.parseColon().failed())
    return mlir::failure();

  mlir::Type ResultType;
  if (Parser.parseType(ResultType).failed())
    return mlir::failure();

  if (Arguments
        .resolveOperands(Parser,
                         Result,
                         makeAggregateArgumentTypeAccessor(ResultType))
        .failed())
    return mlir::failure();

  Result.addTypes({ ResultType });

  return mlir::success();
}

void AggregateOp::print(mlir::OpAsmPrinter &Printer) {
  mlir::Type ResultType = getType();

  printArgumentList(Printer,
                    getInitializers(),
                    makeAggregateArgumentTypeAccessor(ResultType));

  Printer.printOptionalAttrDict(getOperation()->getAttrs(), {});

  Printer << " : ";
  Printer << ResultType;
}

mlir::LogicalResult AggregateOp::verify() {
  auto InitializerTypes = getInitializers().getTypes();
  auto AT = unwrapTypedefs(getType());

  if (auto T = mlir::dyn_cast<StructType>(AT)) {
    auto Fields = T.getFields();

    if (InitializerTypes.size() != Fields.size())
      return emitOpError() << getOperationName()
                           << " must initialize all struct members.";

    for (auto [IT, SF] : llvm::zip(InitializerTypes, Fields)) {
      if (not clift::equivalent(IT, SF.getType()))
        return emitOpError() << getOperationName()
                             << " initializer types must match the struct field"
                                " types.";
    }
  } else if (auto T = mlir::dyn_cast<ArrayType>(AT)) {
    if (InitializerTypes.size() != T.getElementsCount())
      return emitOpError() << getOperationName()
                           << " must initialize all array elements.";

    for (auto IT : InitializerTypes) {
      if (not clift::equivalent(IT, T.getElementType()))
        return emitOpError() << getOperationName()
                             << " initializer types must match the array"
                                " element type.";
    }
  } else {
    return emitOpError() << getOperationName()
                         << " result have struct or array type.";
  }

  return mlir::success();
}
