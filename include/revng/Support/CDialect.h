#pragma once

//
// This file is distributed under the MIT License. See LICENSE.md for details.
//

#include "llvm/ADT/Hashing.h"

/// Describes the set of features supported by a dialect of C.
/// \note See `revng/Support/CDialect.inc` for the list of options.
struct CDialect {
  static const CDialect Default;

  // IMPORTANT: If you add new options, you must be sure to update all users
  //            that process the entire set.

  /// Conversions between incompatible pointer types (e.g. int and float) are
  /// considered implicit.
  bool ImplicitIncompatiblePointerConversions = false;

  /// Conversions between pointers to integer types with different signedness
  /// (e.g. signed int and unsigned int) are considered implicit
  bool ImplicitPointerSignConversions = false;

  /// Conversions between pointer types where qualifiers are discarded are
  /// considered implicit.
  bool ImplicitQualifierDiscardingConversions = false;

  /// Conversions from pointers-to-void to pointers-to-object-type are
  /// considered implicit.
  bool ImplicitVoidPointerConversions = false;

  template<typename VisitorT>
  static constexpr void visitOptionPointers(VisitorT &&Visitor) {
    Visitor("ImplicitIncompatiblePointerConversions",
            &CDialect::ImplicitIncompatiblePointerConversions);

    Visitor("ImplicitPointerSignConversions",
            &CDialect::ImplicitPointerSignConversions);

    Visitor("ImplicitQualifierDiscardingConversions",
            &CDialect::ImplicitQualifierDiscardingConversions);

    Visitor("ImplicitVoidPointerConversions",
            &CDialect::ImplicitVoidPointerConversions);
  }

  template<typename VisitorT>
  constexpr void visit(VisitorT &&Visitor) {
    visitOptionPointers([&](const auto &N, auto P) { Visitor(N, this->*P); });
  }

  template<typename VisitorT>
  constexpr void visit(VisitorT &&Visitor) const {
    visitOptionPointers([&](const auto &N, auto P) { Visitor(N, this->*P); });
  }

  [[nodiscard]] friend size_t hash_value(const CDialect &C) {
    size_t HashCode = 0;
    C.visit([&](const auto &Name, const auto &Option) {
      HashCode = llvm::hash_combine(HashCode, llvm::hash_code(Option));
    });
    return HashCode;
  }

  [[nodiscard]] friend bool operator==(const CDialect &,
                                       const CDialect &) = default;
};

inline constexpr CDialect CDialect::Default;
