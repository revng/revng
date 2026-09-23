//
// This file is distributed under the MIT License. See LICENSE.md for details.
//

#include <set>

#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/TypeSwitch.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Support/LogicalResult.h"

#include "revng/ADT/STLExtras.h"
#include "revng/Clift/CliftAttributes.h"
#include "revng/Clift/CliftDialect.h"
#include "revng/Clift/CliftInterfaces.h"
#include "revng/Clift/CliftTypes.h"

#include "CliftBytecode.h"

// This include should stay here for correct build procedure
//
#define GET_ATTRDEF_CLASSES
#include "revng/Clift/CliftAttributes.cpp.inc"
#define GET_ATTRDEF_CLASSES
#include "revng/Clift/CliftAttributesBytecode.cpp.inc"

using namespace clift;

using EmitErrorType = llvm::function_ref<mlir::InFlightDiagnostic()>;

//===----------------------- Implementation helpers -----------------------===//

static auto getEmitError(mlir::AsmParser &Parser, const mlir::SMLoc &Location) {
  return [&Parser, Location]() { return Parser.emitError(Location); };
}

static void printString(mlir::AsmPrinter &Printer, llvm::StringRef String) {
  Printer << '\"';
  llvm::printEscapedString(String, Printer.getStream());
  Printer << '\"';
}

static mlir::ParseResult parseBool(mlir::AsmParser &Parser, bool &Out) {
  mlir::SMLoc Loc = Parser.getCurrentLocation();

  if (Parser.parseOptionalKeyword("true").succeeded()) {
    Out = true;
    return mlir::success();
  }

  if (Parser.parseOptionalKeyword("false").succeeded()) {
    Out = false;
    return mlir::success();
  }

  return Parser.emitError(Loc) << "expected boolean";
}

static void printBool(mlir::AsmPrinter &Printer, bool Value) {
  Printer << (Value ? "true" : "false");
}

//===-------------------------- Class attributes --------------------------===//

using WalkAttrT = llvm::function_ref<void(mlir::Attribute)>;
using WalkTypeT = llvm::function_ref<void(mlir::Type)>;

using ReplaceAttrT = llvm::ArrayRef<mlir::Attribute>;
using ReplaceTypeT = llvm::ArrayRef<mlir::Type>;

namespace clift {

class MutableStringAttrStorage : public mlir::AttributeStorage {
  struct Pair {
    mlir::Attribute Key;
    llvm::StringRef Value;

    explicit Pair(mlir::Attribute Key) : Key(Key) {}

    friend bool operator==(const Pair &LHS, const Pair &RHS) {
      return LHS.Key.getAsOpaquePointer() == RHS.Key.getAsOpaquePointer();
    }

    [[nodiscard]] llvm::hash_code hashValue() const {
      return llvm::hash_value(Key.getAsOpaquePointer());
    }
  };

  Pair TheKey;

public:
  using KeyTy = Pair;

  const Pair &getAsKey() const { return TheKey; }

  static llvm::hash_code hashKey(const Pair &Key) { return Key.hashValue(); }

  friend bool operator==(const MutableStringAttrStorage &LHS, const Pair &RHS) {
    return LHS.TheKey == RHS;
  }

  explicit MutableStringAttrStorage(mlir::Attribute Key) : TheKey(Key) {}

  static MutableStringAttrStorage *
  construct(mlir::StorageUniquer::StorageAllocator &Allocator,
            const Pair &Key) {
    void *Storage = Allocator.allocate<MutableStringAttrStorage>();
    auto *S = new (Storage) MutableStringAttrStorage(Key.Key);
    return S;
  }

  mlir::LogicalResult mutate(mlir::StorageUniquer::StorageAllocator &Allocator,
                             llvm::StringRef Value) {
    TheKey.Value = Allocator.copyInto(Value);
    return mlir::success();
  }

  mlir::Attribute getKey() const { return TheKey.Key; }
  llvm::StringRef getValue() const { return TheKey.Value; }
};

MutableStringAttr MutableStringAttr::get(mlir::MLIRContext *Context,
                                         mlir::Attribute Key) {
  return Base::get(Context, Key);
}

mlir::Attribute MutableStringAttr::getKey() const {
  return getImpl()->getKey();
}

llvm::StringRef MutableStringAttr::getValue() const {
  return getImpl()->getValue();
}

void MutableStringAttr::setValue(llvm::StringRef Value) {
  (void) Base::mutate(Value);
}

void MutableStringAttr::walkImmediateSubElements(WalkAttrT WalkAttrs,
                                                 WalkTypeT WalkTypes) const {
  WalkAttrs(getImpl()->getKey());
}

mlir::Attribute
MutableStringAttr::replaceImmediateSubElements(ReplaceAttrT NewAttrs,
                                               ReplaceTypeT NewTypes) const {
  revng_assert(NewAttrs.size() == 1);
  revng_assert(NewTypes.size() == 0);
  return MutableStringAttr::get(getContext(), NewAttrs.front());
}

class ClassAttrStorage : public mlir::AttributeStorage {
  struct Key {
    llvm::StringRef Handle;
    std::optional<ClassDefinition> Definition;

    explicit Key(llvm::StringRef Handle) : Handle(Handle) {}

    friend bool operator==(const Key &LHS, const Key &RHS) {
      return LHS.Handle == RHS.Handle;
    }

    [[nodiscard]] llvm::hash_code hashValue() const {
      return llvm::hash_value(Handle);
    }
  };

  Key TheKey;

public:
  using KeyTy = Key;

  const Key &getAsKey() const { return TheKey; }

  static llvm::hash_code hashKey(const Key &Key) { return Key.hashValue(); }

  friend bool operator==(const ClassAttrStorage &LHS, const Key &RHS) {
    return LHS.TheKey == RHS;
  }

  explicit ClassAttrStorage(llvm::StringRef Handle) : TheKey(Handle) {}

  static ClassAttrStorage *
  construct(mlir::StorageUniquer::StorageAllocator &Allocator, const Key &Key) {
    void *Storage = Allocator.allocate<ClassAttrStorage>();
    llvm::StringRef Handle = Allocator.copyInto(Key.Handle);
    auto *S = new (Storage) ClassAttrStorage(Handle);
    if (Key.Definition.has_value()) {
      mlir::LogicalResult Result = S->mutate(Allocator, *Key.Definition);
      revng_assert(Result.succeeded());
    }
    return S;
  }

  mlir::LogicalResult mutate(mlir::StorageUniquer::StorageAllocator &Allocator,
                             const ClassDefinition &Definition) {
    if (TheKey.Definition)
      return mlir::success(Definition == TheKey.Definition);

    TheKey.Definition.emplace(Definition.Name,
                              Definition.Comment,
                              Definition.Size,
                              Definition.IsOpaque,
                              Allocator.copyInto(Definition.Fields),
                              Definition.CAttributeList);

    return mlir::success();
  }

  llvm::StringRef getHandle() const { return TheKey.Handle; }

  const ClassDefinition *getDefinitionOrNull() const {
    return TheKey.Definition ? &*TheKey.Definition : nullptr;
  }

  const ClassDefinition &getDefinition() const {
    revng_check(TheKey.Definition);
    return *TheKey.Definition;
  }

  ClassDefinition &getMutableDefinition() {
    revng_check(TheKey.Definition);
    return *TheKey.Definition;
  }
};

template<typename AttrT>
llvm::StringRef ClassAttrImpl<AttrT>::getHandle() const {
  return Base::getImpl()->getHandle();
}

template<typename AttrT>
bool ClassAttrImpl<AttrT>::hasDefinition() const {
  return Base::getImpl()->getDefinitionOrNull() != nullptr;
}

template<typename AttrT>
const ClassDefinition *ClassAttrImpl<AttrT>::getDefinitionOrNull() const {
  return Base::getImpl()->getDefinitionOrNull();
}

template<typename AttrT>
const ClassDefinition &ClassAttrImpl<AttrT>::getDefinition() const {
  return Base::getImpl()->getDefinition();
}

template<typename AttrT>
void ClassAttrImpl<AttrT>::walkImmediateSubElements(WalkAttrT WalkAttr,
                                                    WalkTypeT WalkType) const {
  for (auto Field : getDefinition().getFields())
    WalkAttr(Field);
}

template<typename AttrT>
mlir::Attribute
ClassAttrImpl<AttrT>::replaceImmediateSubElements(ReplaceAttrT NewAttrs,
                                                  ReplaceTypeT NewTypes) const {
  revng_abort("Cannot replace sub-elements of a class attribute.");
}

template class ClassAttrImpl<StructAttr>;
template class ClassAttrImpl<UnionAttr>;

} // namespace clift

//===---------------------------- DataModelAttr ---------------------------===//

mlir::LogicalResult DataModelAttr::verify(EmitErrorType EmitError,
                                          CDataModel DM) {
  if (not DM.verify())
    return EmitError() << "the specified data model is invalid";

  return mlir::success();
}

bool DataModelAttr::getAlias(llvm::raw_ostream &OS) const {
  OS << "data_model";
  return true;
}

mlir::Attribute DataModelAttr::parse(mlir::AsmParser &Parser, mlir::Type) {
  mlir::SMLoc AttrLoc = Parser.getCurrentLocation();

  CDataModel DM;
  auto ParseTypeDefinition = [&]() -> mlir::LogicalResult {
    mlir::SMLoc KWLoc = Parser.getCurrentLocation();

    llvm::StringRef Keyword;
    if (Parser.parseKeyword(&Keyword).failed())
      return mlir::failure();

    std::string Name = std::string(Keyword);
    while (Parser.parseOptionalKeyword(&Keyword).succeeded()) {
      Name += ' ';
      Name += std::string_view(Keyword);
    }

    uint8_t *SizeField = &DM.PointerSize;
    if (Name != "pointer") {
      // In order to provide good diagnostics like GCC, the special case of
      // extremely long integer types is handled separately.
      if (Name.starts_with("long long long"))
        return Parser.emitError(KWLoc) << Name << " is too long for Clift.";

      auto Type = findCStandardType(Name);
      if (not Type)
        return Parser.emitError(KWLoc) << "invalid type '" << Name << "'";

      SizeField = &DM.getStandardTypeSize(*Type);
    }

    if (Parser.parseEqual().failed())
      return mlir::failure();

    uint8_t NewSize;
    mlir::SMLoc SizeLoc = Parser.getCurrentLocation();
    if (Parser.parseInteger(NewSize).failed())
      return mlir::failure();

    if (NewSize == 0)
      return Parser.emitError(SizeLoc)
             << "the size of type '" << Name << "' cannot be 0";

    if (*SizeField != 0)
      return Parser.emitError(KWLoc)
             << "the size of type '" << Name << "' was already specified";

    *SizeField = NewSize;
    return mlir::success();
  };

  if (Parser
        .parseCommaSeparatedList(mlir::AsmParser::Delimiter::LessGreater,
                                 ParseTypeDefinition,
                                 " in data model definition")
        .failed())
    return {};

  if (DM.PointerSize == 0) {
    Parser.emitError(AttrLoc) << "size of pointer must be specified";
    return {};
  }

  auto Defaults = CDataModel::getDefaultDataModel(DM.PointerSize);

  // Set each unspecified field to its default value based on the pointer size.
  for (int I = 0; I < static_cast<int>(CStandardType::Count); ++I) {
    uint8_t &SizeField = DM.StandardTypeSize[I];

    if (SizeField == 0)
      SizeField = Defaults.StandardTypeSize[I];
  }

  return DataModelAttr::get(Parser.getContext(), DM);
}

void DataModelAttr::print(mlir::AsmPrinter &Printer) const {
  const CDataModel &DM = getDataModel();

  Printer << '<';

  bool PrintComma = false;
  auto PrintTypeDefinition = [&](llvm::StringRef Name, unsigned Size) {
    revng_assert(Size != 0);

    if (std::exchange(PrintComma, true))
      Printer << ',';

    Printer << '\n';
    Printer << "  ";
    Printer << Name;
    Printer << " = ";
    Printer << Size;
  };

  PrintTypeDefinition("pointer", DM.PointerSize);

  auto Defaults = CDataModel::getDefaultDataModel(DM.PointerSize);

  // Print any field that does not have its default value.
  for (int I = 0; I < static_cast<int>(CStandardType::Count); ++I) {
    uint8_t Size = DM.StandardTypeSize[I];
    if (Size != Defaults.StandardTypeSize[I])
      PrintTypeDefinition(CStandardTypeName[I], Size);
  }

  Printer << '\n';
  Printer << '>';
}

//===--------------------------- CDialectAttr ---------------------------===//

namespace {
namespace c_dialect {

struct Option {
  std::string_view Key;
  bool(CDialect::*Pointer);
};

static constexpr size_t fillOptions(Option *Options = nullptr) {
  size_t Count = 0;
  CDialect::visitOptionPointers([&](const auto &Key, auto Pointer) {
    if (Options != nullptr)
      Options[Count] = { Key, Pointer };

    ++Count;
  });
  return Count;
}

using OptionsType = std::array<Option, fillOptions(nullptr)>;

static constexpr OptionsType makeOptions() {
  OptionsType Options;
  fillOptions(Options.data());
  std::ranges::sort(Options, std::less(), &Option::Key);
  return Options;
}

static constexpr OptionsType Options = makeOptions();

} // namespace c_dialect
} // namespace

bool CDialectAttr::getAlias(llvm::raw_ostream &OS) const {
  OS << "c_dialect";
  return true;
}

mlir::Attribute CDialectAttr::parse(mlir::AsmParser &Parser, mlir::Type) {
  std::bitset<std::size(c_dialect::Options)> Configured;
  CDialect Dialect = CDialect::Default;

  auto ParseOption = [&]() -> mlir::ParseResult {
    mlir::SMLoc KeyLoc = Parser.getCurrentLocation();
    llvm::StringRef KeyStringRef;
    if (Parser.parseKeyword(&KeyStringRef).failed())
      return mlir::failure();

    std::string_view Key = KeyStringRef;
    auto I = std::ranges::lower_bound(c_dialect::Options,
                                      Key,
                                      std::less(),
                                      &c_dialect::Option::Key);

    if (I == std::ranges::end(c_dialect::Options) or Key != I->Key)
      return Parser.emitError(KeyLoc)
             << "Invalid C dialect option: '" << Key << "'";

    if (Parser.parseEqual().failed())
      return mlir::failure();

    if (parseBool(Parser, Dialect.*(I->Pointer)).failed())
      return mlir::failure();

    unsigned Index = I - std::ranges::begin(c_dialect::Options);

    if (Configured.test(Index))
      return Parser.emitError(KeyLoc) << "C dialect option has already been "
                                         "specified: '"
                                      << Key << "'";

    Configured.set(Index);
    return mlir::success();
  };

  if (Parser
        .parseCommaSeparatedList(mlir::AsmParser::Delimiter::LessGreater,
                                 ParseOption)
        .failed())
    return {};

  return CDialectAttr::get(Parser.getContext(), Dialect);
}

void CDialectAttr::print(mlir::AsmPrinter &Printer) const {
  const CDialect &Dialect = getDialect();

  Printer << '<';

  bool PrintedAnyOptions = false;
  for (const auto &Option : c_dialect::Options) {
    bool Value = Dialect.*(Option.Pointer);
    if (Value != CDialect::Default.*(Option.Pointer)) {
      if (std::exchange(PrintedAnyOptions, true))
        Printer << ',';

      Printer << '\n' << "  " << Option.Key << " = ";
      printBool(Printer, Value);
    }
  }

  if (PrintedAnyOptions)
    Printer << '\n';

  Printer << '>';
}

//===--------------------------- CAttributeAttr ---------------------------===//

static mlir::LogicalResult
parseCIdentifierImpl(mlir::AsmParser &Parser, clift::CIdentifierAttr &Result) {
  mlir::SMLoc Loc = Parser.getCurrentLocation();

  std::string Name;
  if (Parser.parseString(&Name).failed())
    return mlir::failure();

  std::string Handle;
  if (Parser.parseOptionalColon().succeeded()) {
    if (Parser.parseString(&Handle).failed())
      return mlir::failure();
  }

  Result = Result.getChecked(getEmitError(Parser, Loc),
                             Parser.getContext(),
                             Name,
                             Handle);

  return mlir::success();
}

mlir::Attribute CIdentifierAttr::parse(mlir::AsmParser &Parser, mlir::Type) {
  mlir::SMLoc Loc = Parser.getCurrentLocation();

  if (Parser.parseLess().failed())
    return {};

  CIdentifierAttr Result;
  if (parseCIdentifierImpl(Parser, Result).failed())
    return {};

  if (Parser.parseGreater().failed())
    return {};

  return Result;
}

mlir::Attribute CAttributeAttr::parse(mlir::AsmParser &Parser, mlir::Type) {
  mlir::SMLoc Loc = Parser.getCurrentLocation();

  if (Parser.parseLess().failed())
    return {};

  clift::CIdentifierAttr Name;
  if (parseCIdentifierImpl(Parser, Name).failed())
    return {};

  mlir::ArrayAttr Arguments = nullptr;
  if (Parser.parseOptionalGreater().failed()) {
    if (Parser.parseAttribute(Arguments).failed())
      return {};

    if (Parser.parseGreater().failed())
      return {};

    if (not Arguments)
      Arguments = mlir::ArrayAttr::get(Parser.getContext(), {});
  }

  return CAttributeAttr::getChecked(getEmitError(Parser, Loc),
                                    Parser.getContext(),
                                    Name,
                                    Arguments);
}

static void printCIdentifierImpl(mlir::AsmPrinter &Printer,
                                 clift::CIdentifierAttr Identifier) {
  printString(Printer, Identifier.getName());

  if (not Identifier.getHandle().empty()) {
    Printer << " : ";
    printString(Printer, Identifier.getHandle());
  }
}

void CIdentifierAttr::print(mlir::AsmPrinter &Printer) const {
  Printer << '<';

  printCIdentifierImpl(Printer, *this);

  Printer << '>';
}

void CAttributeAttr::print(mlir::AsmPrinter &Printer) const {
  Printer << '<';

  printCIdentifierImpl(Printer, getName());

  if (const auto &Arguments = getArguments()) {
    Printer << ' ';
    Printer.printAttribute(Arguments);
  }

  Printer << '>';
}

//===------------------------- CAttributeListAttr -------------------------===//

mlir::LogicalResult
CAttributeListAttr::verify(EmitErrorType EmitError,
                           llvm::ArrayRef<CAttributeAttr> Attributes) {
  if (Attributes.empty())
    return EmitError() << "A C attribute list requires at least one attribute.";

  return mlir::success();
}

//===------------------------------ FieldAttr -----------------------------===//

mlir::LogicalResult FieldAttr::verify(EmitErrorType EmitError,
                                      llvm::StringRef Handle,
                                      MutableStringAttr Name,
                                      MutableStringAttr Comment,
                                      uint64_t Offset,
                                      mlir::Type ElementType) {
  if (not clift::unwrapped_isa<ObjectType>(ElementType)) {
    return EmitError() << "Struct and union field types must be object types. "
                       << "Field at offset " << Offset << " is not.";
  }

  return mlir::success();
}

//===---------------------------- EnumFieldAttr ---------------------------===//

mlir::LogicalResult EnumFieldAttr::verify(EmitErrorType EmitError,
                                          llvm::StringRef Handle,
                                          MutableStringAttr Name,
                                          MutableStringAttr Comment,
                                          uint64_t RawValue) {
  return mlir::success();
}

template<std::same_as<EnumFieldAttr>>
static EnumFieldAttr readAttr(mlir::DialectBytecodeReader &Reader) {
  llvm::StringRef Handle;
  if (Reader.readString(Handle).failed())
    return {};

  llvm::StringRef Name;
  if (Reader.readString(Name).failed())
    return {};

  llvm::StringRef Comment;
  if (Reader.readString(Comment).failed())
    return {};

  uint64_t RawValue;
  if (Reader.readVarInt(RawValue).failed())
    return {};

  return EnumFieldAttr::get(Reader.getContext(),
                            Handle,
                            makeNameAttr<EnumFieldAttr>(Reader.getContext(),
                                                        Handle,
                                                        Name),
                            makeCommentAttr<EnumFieldAttr>(Reader.getContext(),
                                                           Handle,
                                                           Comment),
                            RawValue);
}

static void writeAttr(EnumFieldAttr Attr, mlir::DialectBytecodeWriter &Writer) {
  Writer.writeOwnedString(Attr.getHandle());
  Writer.writeOwnedString(Attr.getName());
  Writer.writeOwnedString(Attr.getComment());
  Writer.writeVarInt(Attr.getRawValue());
}

//===------------------------------ EnumAttr ------------------------------===//

mlir::LogicalResult EnumAttr::verify(EmitErrorType EmitError,
                                     llvm::StringRef Handle,
                                     MutableStringAttr Name,
                                     MutableStringAttr Comment,
                                     mlir::Type UnderlyingType,
                                     llvm::ArrayRef<EnumFieldAttr> Fields) {
  auto [DealiasedType, HasConst] = decomposeTypedef(UnderlyingType);

  auto IntType = mlir::dyn_cast<IntegerType>(DealiasedType);
  if (not IntType or HasConst or isConst(IntType))
    return EmitError() << "Underlying type of enum must be a non-const "
                          "integer type";

  const uint64_t BitWidth = IntType.getSize() * 8;

  if (Fields.empty())
    return EmitError() << "enum requires at least one field";

  uint64_t MinValue = 0;
  uint64_t MaxValue = 0;
  bool IsSigned = false;

  switch (IntType.getKind()) {
  case IntegerKind::Unsigned:
    MaxValue = llvm::APInt::getMaxValue(BitWidth).getZExtValue();
    break;
  case IntegerKind::Signed:
    MinValue = llvm::APInt::getSignedMinValue(BitWidth).getSExtValue();
    MaxValue = llvm::APInt::getSignedMaxValue(BitWidth).getSExtValue();
    IsSigned = true;
    break;
  default:
    return EmitError() << "enum underlying type must be an integral type";
  }

  uint64_t LastValue = 0;
  bool CheckEqual = false;

  for (const auto &Field : Fields) {
    const uint64_t Value = Field.getRawValue();

    const auto UsingSigned = [&](auto Callable, const auto... V) {
      return IsSigned ? Callable(static_cast<int64_t>(V)...) : Callable(V...);
    };

    const auto CheckSigned =
      [EmitError](const auto Value,
                  const auto MinValue,
                  const auto MaxValue) -> mlir::LogicalResult {
      if (Value < MinValue)
        return EmitError() << "enum field " << Value
                           << " is less than the min value of the "
                              "underlying type "
                           << MinValue;

      if (Value > MaxValue)
        return EmitError() << "enum field " << Value
                           << " is greater than the max value of the "
                              "underlying type "
                           << MaxValue;

      return mlir::success();
    };

    const mlir::LogicalResult R = UsingSigned(CheckSigned,
                                              Value,
                                              MinValue,
                                              MaxValue);

    if (failed(R))
      return R;

    if (Value < LastValue || (CheckEqual && Value == LastValue))
      return EmitError() << "enum fields must be strictly ordered by their "
                            "unsigned values";

    LastValue = Value;
    CheckEqual = true;
  }

  return mlir::success();
}

template<std::same_as<EnumAttr>>
static EnumAttr readAttr(mlir::DialectBytecodeReader &Reader) {
  llvm::StringRef Handle;
  if (Reader.readString(Handle).failed())
    return {};

  llvm::StringRef Name;
  if (Reader.readString(Name).failed())
    return {};

  llvm::StringRef Comment;
  if (Reader.readString(Comment).failed())
    return {};

  mlir::Type UnderlyingType;
  if (Reader.readType(UnderlyingType).failed())
    return {};

  auto ReadField = [&](EnumFieldAttr &Field) {
    return Reader.readAttribute(Field);
  };

  llvm::SmallVector<EnumFieldAttr> Fields;
  if (Reader.readList(Fields, ReadField).failed())
    return {};

  return EnumAttr::get(Reader.getContext(),
                       Handle,
                       makeNameAttr<EnumAttr>(Reader.getContext(),
                                              Handle,
                                              Name),
                       makeCommentAttr<EnumAttr>(Reader.getContext(),
                                                 Handle,
                                                 Comment),
                       UnderlyingType,
                       std::move(Fields));
}

static void writeAttr(EnumAttr Attr, mlir::DialectBytecodeWriter &Writer) {
  Writer.writeOwnedString(Attr.getHandle());
  Writer.writeOwnedString(Attr.getName());
  Writer.writeOwnedString(Attr.getComment());
  Writer.writeType(Attr.getUnderlyingType());
  Writer.writeList(Attr.getFields(), [&](EnumFieldAttr Field) {
    return Writer.writeAttribute(Field);
  });
}

//===----------------------------- TypedefAttr ----------------------------===//

mlir::LogicalResult TypedefAttr::verify(EmitErrorType EmitError,
                                        llvm::StringRef Handle,
                                        MutableStringAttr Name,
                                        MutableStringAttr Comment,
                                        mlir::Type UnderlyingType) {
  if (not mlir::isa<clift::AddressableType>(UnderlyingType))
    return mlir::failure();

  return mlir::success();
}

template<std::same_as<TypedefAttr>>
static TypedefAttr readAttr(mlir::DialectBytecodeReader &Reader) {
  llvm::StringRef Handle;
  if (Reader.readString(Handle).failed())
    return {};

  llvm::StringRef Name;
  if (Reader.readString(Name).failed())
    return {};

  llvm::StringRef Comment;
  if (Reader.readString(Comment).failed())
    return {};

  mlir::Type UnderlyingType;
  if (Reader.readType(UnderlyingType).failed())
    return {};

  return TypedefAttr::get(Reader.getContext(),
                          Handle,
                          makeNameAttr<TypedefAttr>(Reader.getContext(),
                                                    Handle,
                                                    Name),
                          makeCommentAttr<TypedefAttr>(Reader.getContext(),
                                                       Handle,
                                                       Comment),
                          UnderlyingType);
}

static void writeAttr(TypedefAttr Attr, mlir::DialectBytecodeWriter &Writer) {
  Writer.writeOwnedString(Attr.getHandle());
  Writer.writeOwnedString(Attr.getName());
  Writer.writeOwnedString(Attr.getComment());
  Writer.writeType(Attr.getUnderlyingType());
}

//===----------------------------- StructAttr -----------------------------===//

mlir::LogicalResult StructAttr::verify(EmitErrorType EmitError,
                                       llvm::StringRef Handle) {
  return mlir::success();
}

mlir::LogicalResult StructAttr::verify(EmitErrorType EmitError,
                                       llvm::StringRef Handle,
                                       const ClassDefinition &Definition) {
  return mlir::success();
}

mlir::LogicalResult StructAttr::verify(EmitErrorType EmitError,
                                       llvm::StringRef Handle,
                                       MutableStringAttr Name,
                                       MutableStringAttr Comment,
                                       uint64_t Size,
                                       llvm::ArrayRef<FieldAttr> Fields,
                                       CAttributeListAttr AttributeList) {
  return mlir::success();
}

mlir::LogicalResult
StructAttr::verifyDefinition(EmitErrorType EmitError) const {
  const ClassDefinition &Definition = getDefinition();

  if (Definition.getSize() == 0)
    return EmitError() << "struct type cannot have a size of zero";

  if (not Definition.getFields().empty()) {
    if (Definition.isOpaque())
      return EmitError() << "Opaque struct type may not have fields.";

    uint64_t LastEndOffset = 0;

    llvm::SmallSet<llvm::StringRef, 16> NameSet;
    for (const auto &Field : Definition.getFields()) {
      if (Field.getOffset() < LastEndOffset)
        return EmitError() << "Fields of structs must be ordered by offset, "
                              "and they cannot overlap";

      LastEndOffset = Field.getOffset() + getObjectSize(Field.getType());

      if (not Field.getName().empty()) {
        if (not NameSet.insert(Field.getName()).second)
          return EmitError() << "struct field names must be empty or unique";
      }
    }

    if (LastEndOffset > Definition.getSize())
      return EmitError() << "offset + size of field of struct type is greater "
                            "than the struct type size.";
  }

  return mlir::success();
}

StructAttr StructAttr::get(mlir::MLIRContext *Context, llvm::StringRef Handle) {
  return Base::get(Context, Handle);
}

StructAttr StructAttr::getChecked(EmitErrorType EmitError,
                                  mlir::MLIRContext *Context,
                                  llvm::StringRef Handle) {
  return Base::get(Context, Handle);
}

StructAttr StructAttr::get(mlir::MLIRContext *Context,
                           llvm::StringRef Handle,
                           const ClassDefinition &Definition) {
  auto Attr = Base::get(Context, Handle);

  auto R = Attr.Base::mutate(Definition);
  if (not R.succeeded()) {
    std::string Error = "Attempted to mutate the definition of an already "
                        "defined struct attribute: '"
                        + Handle.str() + "'.";
    revng_abort(Error.c_str());
  }

  return Attr;
}

StructAttr StructAttr::getChecked(EmitErrorType EmitError,
                                  mlir::MLIRContext *Context,
                                  llvm::StringRef Handle,
                                  const ClassDefinition &Definition) {
  return get(Context, Handle, Definition);
}

StructAttr StructAttr::get(mlir::MLIRContext *Context,
                           llvm::StringRef Handle,
                           MutableStringAttr Name,
                           MutableStringAttr Comment,
                           uint64_t Size,
                           bool IsOpaque,
                           llvm::ArrayRef<FieldAttr> Fields,
                           CAttributeListAttr AttributeList) {
  return get(Context,
             Handle,
             ClassDefinition{
               Name, Comment, Size, IsOpaque, Fields, AttributeList });
}

StructAttr StructAttr::getChecked(EmitErrorType EmitError,
                                  mlir::MLIRContext *Context,
                                  llvm::StringRef Handle,
                                  MutableStringAttr Name,
                                  MutableStringAttr Comment,
                                  uint64_t Size,
                                  bool IsOpaque,
                                  llvm::ArrayRef<FieldAttr> Fields,
                                  CAttributeListAttr AttributeList) {
  return getChecked(EmitError,
                    Context,
                    Handle,
                    ClassDefinition{
                      Name, Comment, Size, IsOpaque, Fields, AttributeList });
}

//===------------------------------ UnionAttr -----------------------------===//

static uint64_t getUnionSize(llvm::ArrayRef<FieldAttr> Fields) {
  uint64_t Max = 0;
  for (auto const &Field : Fields)
    Max = std::max(Max, getObjectSize(Field.getType()));
  return Max;
}

mlir::LogicalResult UnionAttr::verify(EmitErrorType EmitError,
                                      llvm::StringRef Handle) {
  return mlir::success();
}

mlir::LogicalResult UnionAttr::verify(EmitErrorType EmitError,
                                      llvm::StringRef Handle,
                                      const ClassDefinition &Definition) {
  return mlir::success();
}

mlir::LogicalResult UnionAttr::verify(EmitErrorType EmitError,
                                      llvm::StringRef Handle,
                                      MutableStringAttr Name,
                                      MutableStringAttr Comment,
                                      llvm::ArrayRef<FieldAttr> Fields,
                                      CAttributeListAttr AttributeList) {
  return mlir::success();
}

mlir::LogicalResult UnionAttr::verifyDefinition(EmitErrorType EmitError) const {
  const ClassDefinition &Definition = getDefinition();

  if (Definition.isOpaque())
    return EmitError() << "union types may not be opaque";

  if (Definition.getFields().empty())
    return EmitError() << "union types must have at least one field";

  llvm::SmallSet<llvm::StringRef, 16> NameSet;
  for (const auto &Field : Definition.getFields()) {
    if (Field.getOffset() != 0)
      return EmitError() << "union field offsets must be zero";

    if (not Field.getName().empty()) {
      if (not NameSet.insert(Field.getName()).second)
        return EmitError() << "union field names must be empty or unique";
    }
  }

  return mlir::success();
}

UnionAttr UnionAttr::get(mlir::MLIRContext *Context, llvm::StringRef Handle) {
  return Base::get(Context, Handle);
}

UnionAttr UnionAttr::getChecked(EmitErrorType EmitError,
                                mlir::MLIRContext *Context,
                                llvm::StringRef Handle) {
  return Base::get(Context, Handle);
}

UnionAttr UnionAttr::get(mlir::MLIRContext *Context,
                         llvm::StringRef Handle,
                         const ClassDefinition &Definition) {
  auto Attr = Base::get(Context, Handle);

  ClassDefinition MutableDefinition = Definition;
  if (MutableDefinition.Size == 0) {
    if (const auto *ExistingDefinition = Attr.getDefinitionOrNull())
      MutableDefinition.Size = ExistingDefinition->Size;
  }

  auto R = Attr.Base::mutate(MutableDefinition);
  if (not R.succeeded()) {
    std::string Error = "Attempted to mutate the definition of an already "
                        "defined union attribute: '"
                        + Handle.str() + "'.";
    revng_abort(Error.c_str());
  }

  return Attr;
}

UnionAttr UnionAttr::getChecked(EmitErrorType EmitError,
                                mlir::MLIRContext *Context,
                                llvm::StringRef Handle,
                                const ClassDefinition &Definition) {
  return get(Context, Handle, Definition);
}

UnionAttr UnionAttr::get(mlir::MLIRContext *Context,
                         llvm::StringRef Handle,
                         MutableStringAttr Name,
                         MutableStringAttr Comment,
                         llvm::ArrayRef<FieldAttr> Fields,
                         CAttributeListAttr AttributeList) {
  return get(Context,
             Handle,
             ClassDefinition{ Name,
                              Comment,
                              /*Size=*/0,
                              /*IsOpaque=*/false,
                              Fields,
                              AttributeList });
}

UnionAttr UnionAttr::getChecked(EmitErrorType EmitError,
                                mlir::MLIRContext *Context,
                                llvm::StringRef Handle,
                                MutableStringAttr Name,
                                MutableStringAttr Comment,
                                llvm::ArrayRef<FieldAttr> Fields,
                                CAttributeListAttr AttributeList) {
  return getChecked(EmitError,
                    Context,
                    Handle,
                    ClassDefinition{ Name,
                                     Comment,
                                     /*Size=*/0,
                                     /*IsOpaque=*/false,
                                     Fields,
                                     AttributeList });
}

uint64_t UnionAttr::getSize() const {
  ClassDefinition &Definition = Base::getImpl()->getMutableDefinition();

  uint64_t Size = Definition.Size;
  if (Size == 0) {
    // Technically since this is a const member function, another thread could
    // be concurrently observing the zero size and mutating the same object.
    // While this is technically UB (std::atomic_ref should be used instead but
    // is not yet available), it should not be a problem because both threads
    // are expected to compute the same value, and the shared object is only
    // used for caching and not synchronisation.
    Definition.Size = Size = getUnionSize(Definition.Fields);
  }
  return Size;
}

//===--------------------------- CAttributeAttr ---------------------------===//

mlir::LogicalResult clift::CAttributeAttr::verify(EmitErrorType EmitError,
                                                  clift::CIdentifierAttr Name,
                                                  mlir::ArrayAttr Arguments) {
  if (not Arguments) {
    // Missing array indicates that `()` should not be emitted.
    return mlir::success();
  }

  if (Arguments.empty()) {
    // Empty array indicates that `()` should be emitted with nothing inside.
    return mlir::success();
  }

  // If it has arguments, check they can be emitted correctly.
  for (mlir::Attribute ArgumentAttribute : Arguments) {
    if (not mlir::isa<clift::CIdentifierAttr,
                      mlir::IntegerAttr,
                      mlir::TypeAttr>(ArgumentAttribute)) {
      return EmitError() << "Only identifier, integer and type C-Attribute "
                            "arguments are currently supported.";
    }
  }

  return mlir::success();
}

//===------------------------ SwitchCaseArrayAttr ------------------------===//

mlir::LogicalResult
SwitchCaseArrayAttr::verify(EmitErrorType EmitError,
                            llvm::ArrayRef<SwitchCase> Cases) {
  llvm::SmallSet<uint64_t, 16> Set;
  unsigned PrevIndex = -1;

  for (const auto &[Index, Value] : Cases) {
    if (Index != PrevIndex and Index != PrevIndex + 1)
      return EmitError() << "case region indices must be ordered and with no "
                            "gaps; "
                         << Index << " does not follow " << PrevIndex;

    if (not Set.insert(Value).second) {
      return EmitError() << "case values must be unique; " << Value
                         << " appeared twice";
    }

    PrevIndex = Index;
  }

  return mlir::success();
}

mlir::Attribute SwitchCaseArrayAttr::parse(mlir::AsmParser &Parser,
                                           mlir::Type) {
  mlir::SMLoc Loc = Parser.getCurrentLocation();

  llvm::SmallVector<SwitchCase> Cases;

  unsigned NextRegion = 0;
  auto ParseRegionCases = [&]() -> mlir::LogicalResult {
    unsigned Region = NextRegion++;
    auto ParseCase = [&]() -> mlir::LogicalResult {
      uint64_t Value;
      if (Parser.parseInteger(Value).failed())
        return mlir::failure();

      Cases.emplace_back(Region, Value);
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

    return mlir::success();
  };

  if (Parser
        .parseCommaSeparatedList(mlir::AsmParser::Delimiter::LessGreater,
                                 ParseRegionCases,
                                 " in switch case list")
        .failed())
    return {};

  return SwitchCaseArrayAttr::get(Parser.getContext(), Cases);
}

void SwitchCaseArrayAttr::print(mlir::AsmPrinter &Printer) const {
  Printer << '<';

  auto Cases = getCases();
  auto Begin = Cases.begin();
  auto End = Cases.end();
  auto RegionBegin = Begin;

  // TODO: Use std::views::chunk_by once it is available.
  while (RegionBegin != End) {
    if (RegionBegin != Begin)
      Printer << ", ";

    auto RegionEnd = std::next(RegionBegin);
    while (RegionEnd != End and RegionEnd->Region == RegionBegin->Region)
      ++RegionEnd;

    if (RegionEnd - RegionBegin > 1)
      Printer << '(';

    for (auto I = RegionBegin; I != RegionEnd; ++I) {
      if (I != RegionBegin)
        Printer << ", ";
      Printer << I->Value;
    }

    if (RegionEnd - RegionBegin > 1)
      Printer << ')';

    RegionBegin = RegionEnd;
  }

  Printer << '>';
}

//===---------------------------- CliftDialect ----------------------------===//

void CliftDialect::registerAttributes() {
  addAttributes<MutableStringAttr, StructAttr, UnionAttr, BytecodeClassAttr,
  // Include the list of auto-generated attributes
#define GET_ATTRDEF_LIST
#include "revng/Clift/CliftAttributes.cpp.inc"
                /* End of auto-generated list */>();
}

/// Parse an attribute registered to this dialect
mlir::Attribute CliftDialect::parseAttribute(mlir::DialectAsmParser &Parser,
                                             mlir::Type Type) const {
  const llvm::SMLoc AttrLoc = Parser.getCurrentLocation();

  llvm::StringRef Mnemonic;
  if (mlir::Attribute Attr;
      generatedAttributeParser(Parser, &Mnemonic, Type, Attr).has_value())
    return Attr;

  Parser.emitError(AttrLoc) << "unknown attribute `" << Mnemonic
                            << "` in dialect `" << getNamespace() << "`";
  return {};
}

/// Print an attribute registered to this dialect
void CliftDialect::printAttribute(mlir::Attribute Attr,
                                  mlir::DialectAsmPrinter &Printer) const {
  if (mlir::succeeded(generatedAttributePrinter(Attr, Printer)))
    return;

  revng_abort("cannot print attribute");
}

namespace {

enum class CliftAttrKind : uint8_t {
  Typedef,
  EnumField,
  Enum,
  Struct,
  Union,

  N
};

} // namespace

static mlir::LogicalResult readAttrKind(CliftAttrKind &TypeKind,
                                        mlir::DialectBytecodeReader &Reader) {
  uint64_t Value;
  if (Reader.readVarInt(Value).failed())
    return mlir::failure();

  if (Value >= static_cast<uint64_t>(CliftAttrKind::N))
    return mlir::failure();

  TypeKind = static_cast<CliftAttrKind>(Value);
  return mlir::success();
}

mlir::Attribute clift::readAttr(mlir::DialectBytecodeReader &Reader) {
  CliftAttrKind TypeKind;
  if (readAttrKind(TypeKind, Reader).failed())
    return {};

  switch (TypeKind) {
  case CliftAttrKind::Typedef:
    return ::readAttr<clift::TypedefAttr>(Reader);
  case CliftAttrKind::EnumField:
    return ::readAttr<clift::EnumFieldAttr>(Reader);
  case CliftAttrKind::Enum:
    return ::readAttr<clift::EnumAttr>(Reader);
  case CliftAttrKind::Struct:
    return BytecodeClassAttr::get(Reader.getContext(),
                                  clift::readStructDefinition(Reader));
  case CliftAttrKind::Union:
    return BytecodeClassAttr::get(Reader.getContext(),
                                  clift::readUnionDefinition(Reader));

  case CliftAttrKind::N:
    break;
  }
  revng_abort();
}

mlir::LogicalResult clift::writeAttr(mlir::Attribute Attr,
                                     mlir::DialectBytecodeWriter &Writer) {
  auto WriteKind = [&](CliftAttrKind TypeKind) {
    Writer.writeVarInt(static_cast<uint64_t>(TypeKind));
  };

  auto Write = [&](auto T, CliftAttrKind TypeKind) {
    WriteKind(TypeKind);
    ::writeAttr(T, Writer);
    return mlir::success();
  };

  if (auto A = mlir::dyn_cast<clift::TypedefAttr>(Attr))
    return Write(A, CliftAttrKind::Typedef);
  if (auto A = mlir::dyn_cast<clift::EnumFieldAttr>(Attr))
    return Write(A, CliftAttrKind::EnumField);
  if (auto A = mlir::dyn_cast<clift::EnumAttr>(Attr))
    return Write(A, CliftAttrKind::Enum);

  if (auto A = mlir::dyn_cast<clift::BytecodeClassAttr>(Attr)) {
    if (auto T = mlir::dyn_cast<clift::StructType>(A.getType())) {
      WriteKind(CliftAttrKind::Struct);
      writeStructDefinition(T, Writer);
      return mlir::success();
    }
    if (auto T = mlir::dyn_cast<clift::UnionType>(A.getType())) {
      WriteKind(CliftAttrKind::Union);
      writeUnionDefinition(T, Writer);
      return mlir::success();
    }
  }

  return mlir::failure();
}
