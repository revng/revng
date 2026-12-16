//
// This file is distributed under the MIT License. See LICENSE.md for details.
//

#define BOOST_TEST_MODULE Model
bool init_unit_test();
#include "boost/test/unit_test.hpp"

#include "revng/Model/Binary.h"
#include "revng/Model/Dependencies.h"
#include "revng/Model/GlobalVariableBuilder.h"
#include "revng/Model/Pass/AllPasses.h"
#include "revng/Model/Processing.h"
#include "revng/Support/MetaAddress.h"
#include "revng/Support/MetaAddress/YAMLTraits.h"
#include "revng/Support/YAMLTraits.h"
#include "revng/TupleTree/DiffError.h"
#include "revng/TupleTree/Introspection.h"
#include "revng/TupleTree/TrackingImpl.h"
#include "revng/TupleTree/TupleTreeDiff.h"
#include "revng/TupleTree/VisitsImpl.h"
#include "revng/UnitTestHelpers/UnitTestHelpers.h"

using namespace model;

static_assert(revng::__any_imp::_IsSmallObject<MetaAddress>::value);

auto ARM1000 = MetaAddress::fromString("0x1000:Code_arm");
auto ARM2000 = MetaAddress::fromString("0x2000:Code_arm");
auto ARM3000 = MetaAddress::fromString("0x3000:Code_arm");

struct GlobalVariableBuilderFixture {
  TupleTree<model::Binary> Model;
  MetaAddress Start = MetaAddress::fromString("0x1000:Generic64");

  GlobalVariableBuilderFixture() {
    Model->Architecture() = model::Architecture::x86_64;
    auto &&[Struct, Type] = Model->makeStructDefinition(64);
    Struct.IsSingleton() = true;
    auto &Segment = Model->Segments()[Start];
    Segment.VirtualSize() = Struct.Size();
    Segment.FileSize() = Struct.Size();
    Segment.Type() = std::move(Type);
  }

  model::StructDefinition &segmentType() {
    return *Model->Segments().at(Start).Type()->getStruct();
  }
};

BOOST_FIXTURE_TEST_CASE(TestReplaceGlobalPlaceholder,
                        GlobalVariableBuilderFixture) {
  auto &&[Placeholder, Type] = Model->makeStructDefinition(8);
  auto &Field = segmentType().addField(8, Type.copy());
  Field.Name() = "global";
  Field.Comment() = "Keep this comment";
  segmentType().addField(24, Type.copy());

  GlobalVariableBuilder Builder(*Model);
  auto Array = ArrayType::make(PrimitiveType::makeConstUnsigned(2), 4);
  revng_check(Builder.insert(Start + 8, std::move(Array)));
  const auto &Replaced = segmentType().Fields().at(8);
  revng_check(Replaced.Name() == "global");
  revng_check(Replaced.Comment() == "Keep this comment");
  revng_check(Replaced.Type()->isArray());
  revng_check(Replaced.Type()->toArray().ElementType()->isConst());
  revng_check(Placeholder.Fields().empty());
  revng_check(*segmentType().Fields().at(24).Type() == *Type);
  revng_check(Model->verify(true));

  // Only one instance remains: inserting into its interior is now safe.
  revng_check(Builder.insert(Start + 28, PrimitiveType::makeUnsigned(4)));
  revng_check(Placeholder.Fields().size() == 1);
  revng_check(Placeholder.Fields().at(4).Type()->isUnsignedPrimitive());
  revng_check(Model->verify(true));
}

BOOST_FIXTURE_TEST_CASE(TestPreserveGlobalDefinitions,
                        GlobalVariableBuilderFixture) {
  auto &&[Named, NamedType] = Model->makeStructDefinition(8);
  Named.Name() = "named";
  segmentType().addField(0, NamedType.copy());
  auto &&[Annotated, AnnotatedType] = Model->makeStructDefinition(8);
  Annotated.Comment() = "Keep this definition";
  segmentType().addField(8, AnnotatedType.copy());
  auto &&[Singleton, SingletonType] = Model->makeStructDefinition(8);
  Singleton.IsSingleton() = true;
  segmentType().addField(16, SingletonType.copy());
  auto &&[Underlying, UnderlyingType] = Model->makeStructDefinition(8);
  auto &&[Alias,
          AliasType] = Model->makeTypedefDefinition(UnderlyingType.copy());
  segmentType().addField(24, AliasType.copy());
  auto &&[Populated, PopulatedType] = Model->makeStructDefinition(8);
  Populated.addField(0, PrimitiveType::makeUnsigned(8));
  segmentType().addField(32, PopulatedType.copy());
  auto &&[Constant, ConstantType] = Model->makeStructDefinition(8);
  ConstantType->IsConst() = true;
  segmentType().addField(40, ConstantType.copy());
  auto &&[Element, ElementType] = Model->makeStructDefinition(8);
  auto Array = ArrayType::make(std::move(ElementType), 1);
  segmentType().addField(48, Array.copy());
  revng_check(Model->verify(true));

  GlobalVariableBuilder Builder(*Model);
  for (uint64_t Offset : { 0, 8, 16, 24, 40 }) {
    const auto Original = segmentType().Fields().at(Offset).Type().copy();
    revng_check(Builder.insert(Start + Offset, PrimitiveType::makeUnsigned(8)));
    revng_check(*segmentType().Fields().at(Offset).Type() == *Original);
  }
  revng_check(not Builder.insert(Start + 32, PrimitiveType::makeUnsigned(8)));
  revng_check(*segmentType().Fields().at(32).Type() == *PopulatedType);
  revng_check(not Builder.insert(Start + 48, PrimitiveType::makeUnsigned(8)));
  revng_check(*segmentType().Fields().at(48).Type() == *Array);
  revng_check(Model->verify(true));
}

BOOST_FIXTURE_TEST_CASE(TestGlobalInsertionRanges,
                        GlobalVariableBuilderFixture) {
  auto &&[Placeholder, Type] = Model->makeStructDefinition(8);
  segmentType().addField(8, Type.copy());

  GlobalVariableBuilder Builder(*Model);
  revng_check(not Builder.insert(Start + 4, PrimitiveType::makeUnsigned(8)));
  revng_check(not Builder.insert(Start + 12, PrimitiveType::makeUnsigned(8)));
  revng_check(Placeholder.Fields().empty());
  revng_check(*segmentType().Fields().at(8).Type() == *Type);
  revng_check(Builder.insert(Start + 24, PrimitiveType::makeUnsigned(8)));
  revng_check(segmentType().Fields().at(24).Type()->isUnsignedPrimitive());

  // Inserting another instance must prevent later mutations of the shared type.
  revng_check(Builder.insert(Start + 40, Type.copy()));
  revng_check(not Builder.insert(Start + 12, PrimitiveType::makeUnsigned(4)));
  revng_check(Placeholder.Fields().empty());
  revng_check(Model->verify(true));
}

BOOST_AUTO_TEST_CASE(TestSingletonContainment) {
  TupleTree<model::Binary> Model;
  Model->Architecture() = model::Architecture::x86_64;
  auto &&[Parent, ParentType] = Model->makeStructDefinition();
  Parent.Size() = 16;
  Parent.IsSingleton() = true;
  auto &&[Child, ChildType] = Model->makeStructDefinition();
  Child.Size() = 8;
  Child.IsSingleton() = true;
  Parent.Fields()[0].Type() = ChildType.copy();
  revng_check(Model->verify(true));

  Parent.Fields()[0].Type() = PointerType::make(ChildType.copy(), 8);
  revng_check(not Model->verify());
  Parent.Fields()[0].Type() = ArrayType::make(ChildType.copy(), 1);
  revng_check(not Model->verify());

  Parent.Fields()[0].Type() = ChildType.copy();
  Parent.IsSingleton() = false;
  revng_check(not Model->verify());
  Child.IsSingleton() = false;
  revng_check(Model->verify(true));

  Child.CanContainCode() = true;
  revng_check(not Model->verify());
  Child.IsSingleton() = true;
  Parent.IsSingleton() = true;
  revng_check(Model->verify(true));
}

BOOST_AUTO_TEST_CASE(TestSingletonTypedef) {
  TupleTree<model::Binary> Model;
  Model->Architecture() = model::Architecture::x86_64;
  auto &&[Struct, StructType] = Model->makeStructDefinition();
  Struct.Size() = 8;
  Struct.IsSingleton() = true;
  auto &&[Alias, AliasType] = Model->makeTypedefDefinition(StructType.copy());
  revng_check(not Model->verify());

  auto &&[Parent, ParentType] = Model->makeStructDefinition();
  Parent.Size() = 8;
  Parent.IsSingleton() = true;
  Parent.Fields()[0].Type() = AliasType.copy();
  revng_check(not Model->verify());

  Struct.IsSingleton() = false;
  revng_check(Model->verify(true));
}

BOOST_AUTO_TEST_CASE(TestSingletonPrototypeTypes) {
  TupleTree<model::Binary> Model;
  Model->Architecture() = model::Architecture::x86_64;
  auto &&[Struct, StructType] = Model->makeStructDefinition();
  Struct.Size() = 8;
  Struct.IsSingleton() = true;
  auto &&[Prototype, PrototypeType] = Model->makeCABIFunctionDefinition();
  Prototype.ABI() = model::ABI::SystemV_x86_64;
  Prototype.ReturnType() = StructType.copy();
  Model->DefaultPrototype() = PrototypeType.copy();
  revng_check(not Model->verify());

  Prototype.ReturnType() = model::UpcastableType{};
  Prototype.addArgument(StructType.copy());
  revng_check(not Model->verify());
  Struct.IsSingleton() = false;
  revng_check(Model->verify(true));
}

BOOST_AUTO_TEST_CASE(TestSingletonFunctionTypes) {
  TupleTree<model::Binary> Model;
  Model->Architecture() = model::Architecture::x86_64;
  auto &&[Code, CodeType] = Model->makeStructDefinition();
  Code.Size() = 4096;
  Code.IsSingleton() = true;
  Code.CanContainCode() = true;
  auto &Segment = Model->Segments()[MetaAddress::fromString("0x1000:"
                                                            "Generic64")];
  Segment.VirtualSize() = Code.Size();
  Segment.FileSize() = Code.Size();
  Segment.IsExecutable() = true;
  Segment.Type() = CodeType.copy();

  auto Entry = MetaAddress::fromString("0x1000:Code_x86_64");
  auto &Function = Model->Functions()[Entry];
  auto &&[Frame, FrameType] = Model->makeStructDefinition();
  Frame.Size() = 8;
  Frame.IsSingleton() = true;
  Function.StackFrame().Type() = FrameType.copy();
  revng_check(Model->verify(true));

  auto &&[Struct, StructType] = Model->makeStructDefinition();
  Struct.Size() = 8;
  Struct.IsSingleton() = true;
  auto &Variable = Function.LocalVariables()["local"];
  Variable.Location().insert(Entry);
  Variable.Type() = StructType.copy();
  revng_check(not Model->verify());
  Variable.Type() = PointerType::make(StructType.copy(), 8);
  revng_check(not Model->verify());
  Struct.IsSingleton() = false;
  revng_check(Model->verify(true));

  Code.IsSingleton() = false;
  revng_check(not Model->verify());
}

BOOST_AUTO_TEST_CASE(TestIntrospection) {
  using namespace llvm;

  Function TheFunction(MetaAddress::invalid());

  // Use get
  TheFunction.Name() = "FunctionName";
  revng_check(get<1>(TheFunction) == "FunctionName");

  // Test std::tuple_size
  static_assert(std::tuple_size<Function>::value >= 2);

  // Test TupleLikeTraits
  static_assert(TraitedTupleLike<Function>);
  using TLT = TupleLikeTraits<Function>;
  static_assert(std::is_same_v<std::tuple_element_t<1, Function> &,
                               decltype(TheFunction.Name())>);
  revng_check(StringRef(TLT::Name) == "Function");
  revng_check(StringRef(TLT::FullName) == "model::Function");
  revng_check(StringRef(TLT::FieldNames[1]) == "Name");
}

BOOST_AUTO_TEST_CASE(TestPathAccess) {
  Binary Binary;

  TupleTreePath Zero;
  Zero.push_back(size_t(0));
  auto *FirstField = getByPath<uint64_t>(Zero, Binary);
  revng_check(FirstField == &Binary.Version());

  using FunctionsType = std::decay_t<decltype(Binary.Functions())>;
  auto *FunctionsField = getByPath<FunctionsType>("/Functions", Binary);
  revng_check(FunctionsField == &Binary.Functions());

  // Test non existing field
  revng_check(getByPath<FunctionsType>("/Function", Binary) == nullptr);

  // Test non existing entry in container
  revng_check(getByPath<Function>("/Functions/:Invalid", Binary) == nullptr);

  // Test existing entry in container
  Function &F = Binary.Functions()[MetaAddress::invalid()];
  revng_check(getByPath<Function>("/Functions/:Invalid", Binary) == &F);

  // Test UpcastablePointer
  auto &&[Typedef, TypedefType] = Binary.makeTypedefDefinition();
  Typedef.UnderlyingType() = model::PrimitiveType::make(PrimitiveKind::Unsigned,
                                                        8);

  std::string Path = "/TypeDefinitions/" + toString(Typedef.key())
                     + "/TypedefDefinition::Name";
  auto *OriginalNamePointer = getByPath<std::string>(Path, Binary);
  revng_check(OriginalNamePointer == &Typedef.Name());

  Path = "/TypeDefinitions/" + toString(Typedef.key());
  revng_check(getByPath<model::TypeDefinition>(Path, Binary) == &Typedef);
}

BOOST_AUTO_TEST_CASE(TestPathAssignment) {
  Binary Binary;
  auto Set = [&Binary](llvm::StringRef String,
                       const AllowedTupleTreeTypes<model::Binary> &Value) {
    auto Path = stringAsPath<model::Binary>(String);
    BOOST_REQUIRE(Path.has_value());
    return setByPath(*Path, Binary, Value);
  };

  BOOST_CHECK(Set("/Version", uint64_t(42)));
  BOOST_CHECK_EQUAL(Binary.Version(), 42);
  BOOST_CHECK(not Set("/Version", std::string("wrong type")));
  BOOST_CHECK_EQUAL(Binary.Version(), 42);

  Function &F = Binary.Functions()[MetaAddress::invalid()];
  BOOST_CHECK(Set("/Functions/:Invalid/Name", std::string("renamed")));
  BOOST_CHECK_EQUAL(F.Name(), "renamed");

  Function Replacement(MetaAddress::invalid());
  Replacement.Name() = "replacement";
  BOOST_CHECK(Set("/Functions/:Invalid", Replacement));
  BOOST_CHECK_EQUAL(F.Name(), "replacement");

  auto &&[Typedef, TypedefType] = Binary.makeTypedefDefinition();
  std::string Prefix = "/TypeDefinitions/" + toString(Typedef.key())
                       + "/TypedefDefinition::";
  BOOST_CHECK(Set(Prefix + "Name", std::string("renamed_type")));
  BOOST_CHECK_EQUAL(Typedef.Name(), "renamed_type");

  // Validate the path before replacing a non-null pointer with a null one.
  auto Primitive = model::PrimitiveType::make(PrimitiveKind::Unsigned, 8);
  Typedef.UnderlyingType() = Primitive;
  BOOST_CHECK(Set(Prefix + "UnderlyingType", model::UpcastableType::empty()));
  BOOST_CHECK(Typedef.UnderlyingType() == nullptr);

  using FunctionsType = std::decay_t<decltype(Binary.Functions())>;
  BOOST_CHECK(Set("/Functions", FunctionsType{}));
  BOOST_CHECK(Binary.Functions().empty());
  BOOST_CHECK(not Set("/Functions/:Invalid", Replacement));
  BOOST_CHECK(Binary.Functions().empty());

  // Neither an empty path nor an out-of-range field index selects a value.
  BOOST_CHECK(not setByPath({}, Binary, uint64_t(0)));
  TupleTreePath InvalidPath;
  InvalidPath.push_back(std::tuple_size_v<model::Binary>);
  BOOST_CHECK(not setByPath(InvalidPath, Binary, uint64_t(0)));
  BOOST_CHECK_EQUAL(Binary.Version(), 42);
}

BOOST_AUTO_TEST_CASE(TestCompositeScalar) {
  // MetaAddress pair
  {
    model::Segment::Key BlockKey = ARM2000;
    auto BlockKeyName = getNameFromYAMLScalar(BlockKey);
    revng_check(BlockKeyName == "0x2000:Code_arm");
  }
}

BOOST_AUTO_TEST_CASE(TestStringPathConversion) {
  revng_check(stringAsPath<Binary>("/").value() == TupleTreePath{});
  TupleTreePath Zero;
  Zero.push_back(size_t(0));
  revng_check(stringAsPath<Binary>("/Version").value() == Zero);

  TupleTreePath InvalidFunctionPath;
  auto FunctionIndex = TupleLikeTraits<model::Binary>::Fields::Functions;
  InvalidFunctionPath.push_back(static_cast<size_t>(FunctionIndex));
  InvalidFunctionPath.push_back(MetaAddress::invalid());
  auto MaybeInvalidFunctionPath = stringAsPath<Binary>("/Functions/:Invalid");
  revng_check(MaybeInvalidFunctionPath.value() == InvalidFunctionPath);

  TupleTreePath InvalidFunctionNamePath = InvalidFunctionPath;
  auto NameIndex = TupleLikeTraits<model::Function>::Fields::Name;
  InvalidFunctionNamePath.push_back(static_cast<size_t>(NameIndex));
  auto MaybePath = stringAsPath<Binary>("/Functions/:Invalid/Name");
  revng_check(MaybePath.value() == InvalidFunctionNamePath);

  auto CheckRoundTrip = [](const char *String) {
    auto Path = stringAsPath<Binary>(String).value();
    auto StringAgain = pathAsString<Binary>(Path);
    revng_check(StringAgain == String);
  };

  CheckRoundTrip("/Functions");
  CheckRoundTrip("/Functions/:Invalid");
  CheckRoundTrip("/Functions/:Invalid/Entry");
  CheckRoundTrip("/Functions/0x1000:Code_arm/Entry");
}

BOOST_AUTO_TEST_CASE(TestPathMatcher) {
  //
  // Test regular matcher
  //
  {
    auto Matcher = PathMatcher::create<Binary>("/Functions/*/Entry").value();

    auto ARM1000EntryPath = pathAsString<Binary>(Matcher.apply(ARM1000));
    revng_check(ARM1000EntryPath == "/Functions/0x1000:Code_arm/Entry");

    auto MaybeToMatch = stringAsPath<Binary>("/Functions/0x1000:Code_arm/"
                                             "Entry");
    auto MaybeMatch = Matcher.match<MetaAddress>(MaybeToMatch.value());
    revng_check(MaybeMatch);
    revng_check(std::get<0>(*MaybeMatch) == ARM1000);
  }

  //
  // Test matching through an UpcastablePointer
  //
  {
    auto Matcher = PathMatcher::create<Binary>("/TypeDefinitions"
                                               "/*-RawFunctionDefinition/"
                                               "RawFunctionDefinition::"
                                               "FinalStackOffset")
                     .value();

    model::TypeDefinition::Key Key{
      1000, model::TypeDefinitionKind::RawFunctionDefinition
    };
    auto Path1000 = pathAsString<Binary>(Matcher.apply(Key));
    std::string SerializedPath1000 = "/TypeDefinitions"
                                     "/1000-RawFunctionDefinition/"
                                     "RawFunctionDefinition::FinalStackOffset";
    revng_check(Path1000 == SerializedPath1000);

    auto ToMatch = stringAsPath<Binary>(*Path1000);
    revng_check(ToMatch);
    auto Match = Matcher.match<model::TypeDefinition::Key>(ToMatch.value());
    revng_check(Match);
    revng_check(std::get<0>(*Match) == Key);

    ToMatch = stringAsPath<Binary>("/TypeDefinitions"
                                   "/1000-CABIFunctionDefinition/"
                                   "CABIFunctionDefinition::ID");
    Match = Matcher.match<model::TypeDefinition::Key>(ToMatch.value());
    revng_check(not Match);
  }
}

BOOST_AUTO_TEST_CASE(TestModelDeduplication) {
  TupleTree<model::Binary> Model;
  auto Dedup = [&Model]() {
    int64_t OldTypesCount = Model->TypeDefinitions().size();
    deduplicateEquivalentTypes(Model);
    int64_t NewTypesCount = Model->TypeDefinitions().size();
    return OldTypesCount - NewTypesCount;
  };

  auto UInt32 = model::PrimitiveType::makeGeneric(4);

  // Two typedefs
  {
    auto &Typedef1 = Model->makeTypedefDefinition(UInt32.copy()).first;
    auto &Typedef2 = Model->makeTypedefDefinition(UInt32.copy()).first;

    revng_check(Dedup() == 0);

    Typedef1.Name() = "MyUInt8";
    Typedef2.Name() = "MyUInt8";

    revng_check(Dedup() == 1);
  }

  // Two structs
  {
    auto &Struct1 = Model->makeStructDefinition().first;
    Struct1.Fields()[0].Name() = "FirstField";
    Struct1.Fields()[0].Type() = UInt32.copy();
    Struct1.Name() = "MyStruct";

    auto &Struct2 = Model->makeStructDefinition().first;
    Struct2.Fields()[0].Name() = "DifferentName";
    Struct2.Fields()[0].Type() = UInt32.copy();
    Struct2.Name() = "MyStruct";

    revng_check(Dedup() == 0);

    Struct1.Fields()[0].Name() = Struct2.Fields()[0].Name();

    revng_check(Dedup() == 1);
  }

  // Two pairs of cross-referencing structs
  {
    using Pointer = model::PointerType;

    auto &&[LeftStruct1, LeftType1] = Model->makeStructDefinition();
    auto &&[LeftStruct2, LeftType2] = Model->makeStructDefinition();

    LeftStruct1.Fields()[0].Type() = Pointer::make(std::move(LeftType2), 8);
    LeftStruct2.Fields()[0].Type() = Pointer::make(std::move(LeftType1), 8);

    LeftStruct1.Name() = "LoopingStructs1";
    LeftStruct2.Name() = "LoopingStructs2";

    auto &&[RightStruct1, RightType1] = Model->makeStructDefinition();
    auto &&[RightStruct2, RightType2] = Model->makeStructDefinition();

    RightStruct1.Fields()[0].Type() = Pointer::make(std::move(RightType2), 8);

    auto DoublePtr = Pointer::make(Pointer::make(std::move(RightType1), 8), 8);
    RightStruct2.Fields()[0].Type() = std::move(DoublePtr);

    RightStruct1.Name() = "LoopingStructs1";
    RightStruct2.Name() = "LoopingStructs2";

    revng_check(Dedup() == 0);

    model::UpcastableType &FieldType = RightStruct2.Fields()[0].Type();
    FieldType = std::move(llvm::cast<Pointer>(*FieldType).PointeeType());

    revng_check(Dedup() == 2);
  }
}

BOOST_AUTO_TEST_CASE(TestTupleTreeDiff) {
  model::Binary Left;
  model::Binary Right;
  diff(Left, Right).dump();
}

BOOST_AUTO_TEST_CASE(TestTupleTreeDiffSerialization) {
  model::Binary Left;
  model::Binary Right;
  auto Diff = diff(Left, Right);

  std::string S;
  llvm::raw_string_ostream Stream(S);
  serialize(Stream, Diff);
}

BOOST_AUTO_TEST_CASE(TestTupleTreeDiffDeserialization) {
  model::Binary Empty;
  model::Binary New;

  MetaAddress Address(0x1000, MetaAddressType::Code_aarch64);
  New.ExtraCodeAddresses().insert(Address);

  auto Diff = diff(Empty, New);
  std::string S = toString(Diff);

  auto Diff2 = llvm::cantFail(fromString<TupleTreeDiff<model::Binary>>(S));
  std::string S2 = toString(Diff2);

  BOOST_TEST(S == S2);
}

BOOST_AUTO_TEST_CASE(CABIFunctionTypePathShouldParse) {
  const char *Path = "/TypeDefinitions/10000-CABIFunctionDefinition";
  auto MaybeParsed = stringAsPath<model::Binary>(Path);
  BOOST_TEST(MaybeParsed.has_value());
}

BOOST_AUTO_TEST_CASE(CABIFunctionTypeArgumentsPathShouldParse) {
  const char *Path = "/TypeDefinitions/10000-CABIFunctionDefinition/"
                     "CABIFunctionDefinition::Arguments";
  auto MaybeParsed = stringAsPath<model::Binary>(Path);
  BOOST_TEST(MaybeParsed.has_value());
}

BOOST_AUTO_TEST_CASE(UnreadableTypeDefinitionsShouldNotAbort) {
  // A `TypeDefinitions` entry whose concrete type cannot be established leaves
  // the upcastable pointer empty. Each of these has to be reported as an error
  // rather than dereferenced.
  const char *BadModels[] = {
    // Not a mapping, so there is no `Kind` to read
    R"(Architecture: x86_64
TypeDefinitions:
  - null
)",
    // A mapping without a `Kind`
    R"(Architecture: x86_64
TypeDefinitions:
  - ID: 0
)",
    // An empty `Kind`
    R"(Architecture: x86_64
TypeDefinitions:
  - Kind:
)",
    // A `Kind` naming no concrete type
    R"(Architecture: x86_64
TypeDefinitions:
  - Kind: NotAKind
)",
    // A `Kind` that is not a scalar
    R"(Architecture: x86_64
TypeDefinitions:
  - Kind: { Nested: Mapping }
)",
    R"(Architecture: x86_64
TypeDefinitions:
  - Kind: [ Sequence ]
)",
    // An unreadable entry among readable ones, so that the container is left
    // holding it and sorts it against the others
    R"(Architecture: x86_64
TypeDefinitions:
  - Kind: StructDefinition
    ID: 0
    Size: 8
  - null
  - Kind: StructDefinition
    ID: 1
    Size: 8
)",
  };

  for (const char *BadModel : BadModels) {
    auto MaybeModel = TupleTree<model::Binary>::fromString(BadModel);
    bool Parsed = static_cast<bool>(MaybeModel);
    BOOST_TEST(not Parsed);
    llvm::consumeError(MaybeModel.takeError());
  }

  // The same entries, all readable, still parse.
  const char *GoodModel = R"(Architecture: x86_64
TypeDefinitions:
  - Kind: StructDefinition
    ID: 0
    Size: 8
  - Kind: StructDefinition
    ID: 1
    Size: 8
)";
  auto MaybeModel = TupleTree<model::Binary>::fromString(GoodModel);
  bool Parsed = static_cast<bool>(MaybeModel);
  BOOST_TEST(Parsed);
  llvm::consumeError(MaybeModel.takeError());
}

class LocationExample : public revng::LocationBase {
public:
  std::string toString() const final { return "don't care"; };
  ~LocationExample() override = default;
  static std::string getTypeName() { return "LocationExample"; }
};

class DocumentErrorExample
  : public revng::DocumentError<DocumentErrorExample, LocationExample> {
public:
  using DocumentError<DocumentErrorExample, LocationExample>::DocumentError;
  inline static char ID = '0';
  std::string getTypeName() const override { return "Example1"; }
};

class DocumentErrorExample2
  : public revng::DocumentError<DocumentErrorExample2, LocationExample> {
public:
  using DocumentError<DocumentErrorExample2, LocationExample>::DocumentError;
  inline static char ID = '0';
  std::string getTypeName() const override { return "Example2"; }
};

BOOST_AUTO_TEST_CASE(ModelErrors) {
  llvm::Error Error = llvm::make_error<DocumentErrorExample>("something",
                                                             LocationExample());
  BOOST_TEST(Error.isA<DocumentErrorExample>());
  BOOST_TEST(not Error.isA<DocumentErrorExample2>());
  BOOST_TEST(Error.isA<revng::DocumentErrorBase>());
  llvm::consumeError(std::move(Error));
}

namespace {

struct ReadFields {
public:
  llvm::SmallVector<TupleTreePath> Read;
  llvm::SmallVector<TupleTreePath> ExactVectors;

public:
  void read(const TupleTreePath &Path) { Read.push_back(Path); }
  void exact(const TupleTreePath &Path) { ExactVectors.push_back(Path); }

  void deduplicate() {
    llvm::sort(Read);
    Read.erase(std::unique(Read.begin(), Read.end()), Read.end());
    llvm::sort(ExactVectors);
    ExactVectors.erase(std::unique(ExactVectors.begin(), ExactVectors.end()),
                       ExactVectors.end());
  }
};

ReadFields collectReadFields(const model::Binary &Binary) {
  ReadFields Result;
  revng::Tracking::collect(Binary, Result);
  Result.deduplicate();
  return Result;
}

} // namespace

static_assert(revng::TrackedTupleTree<model::Binary>);
static_assert(not revng::TrackedTupleTree<int>);
static_assert(not revng::TrackedTupleTree<std::tuple<int>>);
static_assert(revng::TrackingCollector<ReadFields>);
static_assert(not revng::TrackingCollector<int>);

BOOST_AUTO_TEST_CASE(CollectReadFieldsShouldCompile) {
  model::Binary Model;
  collectReadFields(Model);
}

BOOST_AUTO_TEST_CASE(TrackingResetterShouldCompile) {
  model::Binary Model;
  revng::Tracking::clearAndResume(Model);
}

BOOST_AUTO_TEST_CASE(TrackingPushAndPopperShouldCompile) {
  model::Binary Model;
  revng::Tracking::push(Model);
  revng::Tracking::pop(Model);
}

BOOST_AUTO_TEST_CASE(CollectReadFieldsShouldBeEmptyAtFirst) {
  model::Binary Model;
  auto MetaAddress = MetaAddress::fromPC(model::Architecture::x86_64, 0);
  Model.Segments().insert(Segment(MetaAddress));
  revng::Tracking::clearAndResume(Model);

  auto Collected = collectReadFields(Model);
  BOOST_TEST(Collected.Read.size() == 0U);
}

static llvm::SmallVector<TupleTreePath>
toTupleTreePaths(const std::vector<std::string> &Strings) {
  llvm::SmallVector<TupleTreePath> Result;
  for (const std::string &String : Strings)
    Result.push_back(*stringAsPath<model::Binary>(String));
  return Result;
}

using TupleTreePathSet = decltype(ReadFields::Read);

BOOST_AUTO_TEST_CASE(CollectReadFieldsShouldCollectSegments) {
  model::Binary Model;
  const auto MetaAddress = MetaAddress::fromPC(model::Architecture::x86_64, 0);
  Model.Segments().insert(Segment(MetaAddress));
  revng::Tracking::clearAndResume(Model);
  const auto &ConstModel = Model;
  ConstModel.Segments().at(MetaAddress).StartAddress();

  auto Collected = collectReadFields(Model);
  BOOST_TEST(Collected.Read.size() == 1U);

  auto Expected = toTupleTreePaths({ "/Segments/0x0:Code_x86_64" });

  BOOST_TEST(Collected.Read == Expected);
}

BOOST_AUTO_TEST_CASE(CollectReadFieldsShouldCollectNotFoundSegments) {
  model::Binary Model;
  const auto MetaAddress = MetaAddress::fromPC(model::Architecture::x86_64, 0);
  revng::Tracking::clearAndResume(Model);
  const auto &ConstModel = Model;
  ConstModel.Segments().tryGet(MetaAddress);

  auto Collected = collectReadFields(Model);
  BOOST_TEST(Collected.Read.size() == 1U);

  auto Expected = toTupleTreePaths({ "/Segments/0x0:Code_x86_64" });
  BOOST_TEST(Collected.Read == Expected);
}

BOOST_AUTO_TEST_CASE(CollectReadFieldsShouldCollectAllSegments) {
  model::Binary Model;
  const auto MetaAddress = MetaAddress::fromPC(model::Architecture::x86_64, 0);
  Model.Segments().insert(Segment(MetaAddress));
  revng::Tracking::clearAndResume(Model);
  const auto &ConstModel = Model;
  ConstModel.Segments().begin();

  auto Collected = collectReadFields(Model);

  BOOST_TEST(Collected.Read.size() == 0U);

  auto Expected = toTupleTreePaths({ "/Segments" });
  BOOST_TEST(Collected.ExactVectors == Expected);
}

BOOST_AUTO_TEST_CASE(DiffPathsShouldMentionTheAddedElement) {
  const auto Address = MetaAddress::fromPC(model::Architecture::x86_64, 0);

  model::Binary Before;
  model::Binary After;
  After.Segments().insert(Segment(Address));

  std::set<std::string> Paths = diff(Before, After).paths();
  BOOST_TEST(Paths.contains("/Segments"));
  BOOST_TEST(Paths.contains("/Segments/0x0:Code_x86_64"));
}

BOOST_AUTO_TEST_CASE(DiffPathsShouldMentionTheRemovedElement) {
  const auto Address = MetaAddress::fromPC(model::Architecture::x86_64, 0);

  model::Binary Before;
  Before.Segments().insert(Segment(Address));
  model::Binary After;

  std::set<std::string> Paths = diff(Before, After).paths();
  BOOST_TEST(Paths.contains("/Segments"));
  BOOST_TEST(Paths.contains("/Segments/0x0:Code_x86_64"));
}

BOOST_AUTO_TEST_CASE(DiffPathsShouldMentionTheAddedAttribute) {
  model::Binary Before;
  Before.Functions().insert(Function(ARM1000));

  model::Binary After = Before;
  auto &Attributes = After.Functions().at(ARM1000).Attributes();
  Attributes.insert(model::FunctionAttribute::NoReturn);

  std::set<std::string> Paths = diff(Before, After).paths();
  BOOST_TEST(Paths.contains("/Functions/0x1000:Code_arm/Attributes"));
  BOOST_TEST(Paths.contains("/Functions/0x1000:Code_arm/Attributes/NoReturn"));
}

namespace {

struct DependencyOracle {
public:
  ReadFields Paths;
  revng::DependencyCollector Compact;

public:
  void read(const TupleTreePath &Path) {
    Paths.read(Path);
    Compact.read(Path);
  }
  void exact(const TupleTreePath &Path) {
    Paths.exact(Path);
    Compact.exact(Path);
  }
};

} // namespace

BOOST_AUTO_TEST_CASE(CompactDependenciesMatchTrackedPaths) {
  using namespace revng;
  model::Binary Binary;
  Binary.Functions().insert(Function(ARM1000));
  const auto &Const = Binary;
  Tracking::clearAndResume(Binary);
  const auto &F = Const.Functions().at(ARM1000);
  F.Name();
  F.Comment();
  F.Attributes().contains(model::FunctionAttribute::NoReturn);
  Const.Functions().tryGet(ARM2000);
  Const.Functions().tryGet(MetaAddress::invalid());
  Const.Segments().begin();

  DependencyOracle Oracle;
  Tracking::collect(Binary, Oracle);
  DependencyCollector Expected;
  for (const auto &Path : Oracle.Paths.Read)
    Expected.read(Path);
  for (const auto &Path : Oracle.Paths.ExactVectors)
    Expected.read(Path);
  BOOST_CHECK(Oracle.Compact.take() == Expected.take());

  // Collect clears the current scope; push/pop must not leak inner reads.
  DependencyCollector Empty;
  Tracking::collect(Binary, Empty);
  BOOST_CHECK(Empty.take().empty());
  Tracking::push(Binary);
  Const.Functions().at(ARM1000).Comment();
  Tracking::pop(Binary);
  Tracking::collect(Binary, Empty);
  BOOST_CHECK(Empty.take().empty());
}

BOOST_AUTO_TEST_CASE(CompactObjectDependencyKeysSeparateStructsAndMembership) {
  using namespace revng;
  std::vector<std::string> Paths = {
    "/Functions/0x1000:Code_arm/Name",
    "/Functions/0x1000:Code_arm/Comment",
    "/Functions/0x2000:Code_arm/Name",
    "/Functions/0x1000:Code_arm",
    "/Functions/0x1000:Code_arm/Attributes/NoReturn",
    "/Functions/0x1000:Code_arm/CallSitePrototypes/0x2000:Code_arm/Prototype",
    "/TypeDefinitions/1-StructDefinition/StructDefinition::Name",
    "/TypeDefinitions/1-StructDefinition/StructDefinition::Size",
    "/TypeDefinitions/1-StructDefinition/StructDefinition::Fields/0/Name",
  };
  std::vector<ModelObjectDependency> Encoded;
  for (const auto &String : Paths) {
    auto Path = stringAsPath<model::Binary>(String);
    BOOST_REQUIRE_MESSAGE(Path.has_value(), String);
    Encoded.push_back(ModelObjectDependency::fromPath(*Path));
#ifdef PIPELINE_USE_PATH
    BOOST_CHECK(stringAsPath<model::Binary>(Encoded.back().Key).has_value());
#endif
  }
  BOOST_CHECK(Encoded[0].Key == Encoded[1].Key);
  BOOST_CHECK_EQUAL(Encoded[0].Mask & Encoded[1].Mask, 0U);
  BOOST_CHECK(Encoded[6].Key == Encoded[7].Key);
  BOOST_CHECK_EQUAL(Encoded[6].Mask & Encoded[7].Mask, 0U);
  for (size_t I : { 2, 3, 4, 5, 6, 8 })
    BOOST_CHECK(Encoded[0].Key != Encoded[I].Key);
  BOOST_CHECK(Encoded[6].Key != Encoded[8].Key);
}

BOOST_AUTO_TEST_CASE(CompactObjectDependencyKeysPreserveScalarComponents) {
  using namespace revng;
  using namespace MetaAddressType;
  std::set<ObjectDependencyKey> Keys;
  for (const auto &Address : { MetaAddress(0x1000, Code_arm),
                               MetaAddress(0x2000, Code_arm),
                               MetaAddress(0x1000, Code_arm_thumb),
                               MetaAddress(0x1000, Code_arm, 1),
                               MetaAddress(0x1000, Code_arm, 0, 1),
                               MetaAddress::invalid() }) {
    TupleTreePath Path;
    Path.push_back(size_t(TupleLikeTraits<model::Binary>::Fields::Functions));
    Path.push_back(Address);
    auto Encoded = ModelObjectDependency::fromPath(Path);
    BOOST_CHECK(Keys.insert(Encoded.Key).second);
  }
}
