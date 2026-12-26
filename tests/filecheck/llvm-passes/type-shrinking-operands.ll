;
; This file is distributed under the MIT License. See LICENSE.md for details.
;

; RUN: %root/bin/revng opt -S -type-shrinking -early-cse -verify %s | FileCheck %s
; RUN: %root/bin/revng opt -S -type-shrinking -verify %s | FileCheck %s --check-prefix=RAW

; The 35-bit offset cannot fit in i32, but its input can. Sharing the trunc
; with the guard lets range analysis bound the offset without bounding x.
define i64 @masked_index(i64 %x) {
; CHECK-LABEL: @masked_index(
; CHECK: [[LOW:%.*]] = trunc i64 %x to i32
; CHECK: switch i32 [[LOW]], label %default
entry:
  %low = trunc i64 %x to i32
  switch i32 %low, label %default [
    i32 10, label %dispatch
    i32 20, label %dispatch
  ]
dispatch:
; CHECK: dispatch:
; CHECK-NEXT: [[WIDE:%.*]] = zext i32 [[LOW]] to i64
; CHECK-NEXT: [[SHIFT:%.*]] = shl i64 [[WIDE]], 3
; CHECK-NEXT: {{%.*}} = and i64 [[SHIFT]], u0x7fffffff8
  %shifted = shl i64 %x, 3
  %offset = and i64 %shifted, 34359738360
  ret i64 %offset
default:
  ret i64 -1
}

; Per-use narrowing leaves other uses of the same input fully wide.
define i64 @other_wide_use(i64 %x, ptr %out) {
; CHECK-LABEL: @other_wide_use(
; CHECK: store i64 %x, ptr %out
; CHECK: [[LOW:%.*]] = trunc i64 %x to i32
; CHECK-NEXT: [[WIDE:%.*]] = zext i32 [[LOW]] to i64
; CHECK-NEXT: shl i64 [[WIDE]], 3
  store i64 %x, ptr %out
  %shifted = shl i64 %x, 3
  %offset = and i64 %shifted, 34359738360
  ret i64 %offset
}

; Range-driven variable shifts use the same operand planning mechanism.
define i64 @variable_shift(i64 %x, i64 %amount) {
; CHECK-LABEL: @variable_shift(
; CHECK: [[LOW:%.*]] = trunc i64 %x to i32
; CHECK-NEXT: [[WIDE:%.*]] = zext i32 [[LOW]] to i64
; CHECK: shl i64 [[WIDE]],
  %low = and i64 %amount, 7
  %shift = add i64 %low, 8
  %shifted = shl i64 %x, %shift
  %offset = and i64 %shifted, 1099511627775
  ret i64 %offset
}

; A narrow comparison does not justify discarding the high bits of an
; unmasked index. In particular, 0x10000000a must not become 10.
define i64 @unmasked_index(i64 %x) {
; CHECK-LABEL: @unmasked_index(
; CHECK: dispatch:
; CHECK-NEXT: %shifted = shl i64 %x, 3
  %low = trunc i64 %x to i32
  switch i32 %low, label %default [
    i32 10, label %dispatch
    i32 20, label %dispatch
  ]
dispatch:
  %shifted = shl i64 %x, 3
  ret i64 %shifted
default:
  ret i64 -1
}

; Remove a dead division before narrowing its divisor.
define i64 @dead_division(i64 %x) {
; CHECK-LABEL: @dead_division(
; CHECK: trunc i64 %x to i32
; RAW-LABEL: @dead_division(
; RAW: trunc i64 %x to i32
; RAW-NOT: udiv
; RAW: ret i64
  %divisor = shl i64 %x, 8
  %unused = udiv i64 42, %divisor
  %offset = and i64 %divisor, 1099511627520
  ret i64 %offset
}

; Demanded bits can ignore flags. Rebuilding must not retain nsw when
; clearing high input bits would make a previously negative value positive.
define i32 @flagged_add(i64 %x) {
; CHECK-LABEL: @flagged_add(
; CHECK-NOT: nsw
; CHECK: ret i32
  %sum = add nsw i64 %x, 1
  %low = trunc i64 %sum to i32
  ret i32 %low
}

; Narrowing an input is useful even when no instruction result gets narrower.
define i64 @full_width_result(i64 %x) {
; CHECK-LABEL: @full_width_result(
; CHECK: [[LOW:%.*]] = trunc i64 %x to i32
; CHECK-NEXT: [[WIDE:%.*]] = zext i32 [[LOW]] to i64
; CHECK-NEXT: shl i64 [[WIDE]], 32
  %r = shl i64 %x, 32
  ret i64 %r
}

; No assumption that the computation itself fits in a machine word.
define i128 @wide_integer(i128 %x) {
; CHECK-LABEL: @wide_integer(
; CHECK: [[LOW:%.*]] = trunc i128 %x to i64
; CHECK-NEXT: [[WIDE:%.*]] = zext i64 [[LOW]] to i128
; CHECK-NEXT: shl i128 [[WIDE]], 64
  %r = shl i128 %x, 64
  ret i128 %r
}

; A division with zero-demand uses is removable too.
define i64 @zero_demand_div(i64 %x) {
; RAW-LABEL: @zero_demand_div(
; RAW-NEXT: ret i64 0
  %q = udiv i64 42, %x
  %r = and i64 %q, 0
  ret i64 %r
}

define i64 @zero_demand_div_computed(i64 %x) {
; RAW-LABEL: @zero_demand_div_computed(
; RAW-NEXT: ret i64 0
  %d = or i64 %x, 256
  %q = udiv i64 42, %d
  %r = and i64 %q, 0
  ret i64 %r
}

; A narrow producer extends directly to the shift's computation width.
define i64 @already_narrow_unsigned(i8 %x) {
; RAW-LABEL: @already_narrow_unsigned(
; RAW-NEXT: [[WIDE:%.*]] = zext i8 %x to i64
; RAW-NEXT: {{%.*}} = shl i64 [[WIDE]], 32
  %a = zext i8 %x to i64
  %r = shl i64 %a, 32
  ret i64 %r
}

define i64 @already_narrow_signed(i8 %x) {
; RAW-LABEL: @already_narrow_signed(
; RAW-NEXT: [[WIDE:%.*]] = sext i8 %x to i64
; RAW-NEXT: {{%.*}} = shl i64 [[WIDE]], 32
  %a = sext i8 %x to i64
  %r = shl i64 %a, 32
  ret i64 %r
}

; Sign extension would reconstruct bit 40 from bit 15, which demand did not
; retain. The stored producer stays wide enough, but its OR use was narrowed.
define i64 @sparse_sign_demand(i64 %x, i64 %y, ptr %out) {
; RAW-LABEL: @sparse_sign_demand(
; RAW: [[KNOWN:%.*]] = or i64 %y, u0x10000000000
; RAW: [[MERGED:%.*]] = or i64 {{%.*}}, [[KNOWN]]
; RAW-NEXT: [[BIT:%.*]] = and i64 [[MERGED]], u0x10000000000
; RAW-NEXT: ret i64 [[BIT]]
  %a = or i64 %x, -32768
  store i64 %a, ptr %out
  %b = or i64 %y, 1099511627776
  %r = or i64 %a, %b
  %h = and i64 %r, 1099511627776
  ret i64 %h
}

; Without the store, the same dependency could already be lost by result
; narrowing in a producer, even before per-use operand shrinking existed.
define i64 @sparse_sign_demand_without_store(i64 %x, i64 %y) {
; RAW-LABEL: @sparse_sign_demand_without_store(
; RAW: [[KNOWN:%.*]] = or i64 %y, u0x10000000000
; RAW: [[MERGED:%.*]] = or i64 0, [[KNOWN]]
; RAW-NEXT: [[BIT:%.*]] = and i64 [[MERGED]], u0x10000000000
; RAW-NEXT: ret i64 [[BIT]]
  %a = or i64 %x, -32768
  %b = or i64 %y, 1099511627776
  %r = or i64 %a, %b
  %h = and i64 %r, 1099511627776
  ret i64 %h
}

; Rebuilding drops flags, so input narrowing is available for flagged shifts.
define i64 @flagged_shift(i64 %x) {
; RAW-LABEL: @flagged_shift(
; RAW: [[LOW:%.*]] = trunc i64 %x to i32
; RAW-NEXT: [[WIDE:%.*]] = zext i32 [[LOW]] to i64
; RAW-NEXT: {{%.*}} = shl i64 [[WIDE]], 3
  %r = shl nuw nsw i64 %x, 3
  %offset = and i64 %r, 34359738360
  ret i64 %offset
}

; A one-hop guard on %e misses %d, whose only user is live. With x=1,
; narrowing %d first makes %e zero and introduces immediate UB at the udiv.
define i8 @dead_division_chain(i64 %x) {
; RAW-LABEL: @dead_division_chain(
; RAW: xor i8 {{%.*}}, 1
; RAW-NOT: udiv
; RAW: ret i8
  %d = or i64 %x, 256
  %e = xor i64 %d, 1
  %unused = udiv i64 42, %e
  %r = trunc i64 %e to i8
  ret i8 %r
}

; The same chain when the division is visited but none of its bits matter.
define i8 @zero_demand_division_chain(i64 %x, ptr %out) {
; RAW-LABEL: @zero_demand_division_chain(
; RAW: xor i8 {{%.*}}, 1
; RAW-NOT: udiv
; RAW: store i64 0, ptr %out
; RAW: ret i8
  %d = or i64 %x, 256
  %e = xor i64 %d, 1
  %q = udiv i64 42, %e
  %z = and i64 %q, 0
  store i64 %z, ptr %out
  %r = trunc i64 %e to i8
  ret i8 %r
}

; Zero-demand vector computations also disappear, without scalar narrowing.
define <2 x i64> @zero_demand_vector(<2 x i64> %x) {
; RAW-LABEL: @zero_demand_vector(
; RAW-NEXT: [[ZERO:%.*]] = and <2 x i64> zeroinitializer, zeroinitializer
; RAW-NEXT: ret <2 x i64> [[ZERO]]
  %d = or <2 x i64> %x, <i64 256, i64 256>
  %q = udiv <2 x i64> <i64 42, i64 42>, %d
  %z = and <2 x i64> %q, zeroinitializer
  ret <2 x i64> %z
}

; Zero result demand must not erase a call with side effects, or lose any
; bits of its argument.
declare i64 @effect(i64)
define i8 @side_effects(i64 %x) {
; RAW-LABEL: @side_effects(
; RAW: [[SUM:%.*]] = add i64 %x, 1
; RAW: call i64 @effect(i64 [[SUM]])
; RAW: [[ZERO:%.*]] = and i8 {{%.*}}, 0
; RAW-NEXT: ret i8 [[ZERO]]
  %sum = add i64 %x, 1
  %call = call i64 @effect(i64 %sum)
  %z = and i64 %call, 0
  %low = trunc i64 %z to i8
  ret i8 %low
}

; Scalar narrowing may feed a partial-demand vector operation which is not
; rebuilt. The input's high bits change, invalidating its nsw flag.
define <2 x i64> @vector_flags(i64 %x) {
; RAW-LABEL: @vector_flags(
; RAW: add i8
; RAW-NOT: nsw
; RAW: add <2 x i64>
; RAW: ret <2 x i64>
  %sum = add i64 %x, 1
  %v = insertelement <2 x i64> zeroinitializer, i64 %sum, i32 0
  %mixed = xor <2 x i64> %v, <i64 1, i64 0>
  %sumv = add nsw <2 x i64> %mixed, <i64 9223372036854775807, i64 0>
  %low = and <2 x i64> %sumv, <i64 255, i64 255>
  ret <2 x i64> %low
}

; A volatile load is not removable even if its value is unused.
define void @volatile_load(ptr %p) {
; RAW-LABEL: @volatile_load(
; RAW-NEXT: %loaded = load volatile i64, ptr %p
; RAW-NEXT: ret void
  %loaded = load volatile i64, ptr %p
  ret void
}

; Replace dead pointer uses with poison before erasing the definition.
; Unreachable users stay valid without visiting their block for cleanup.
define i8 @unreachable_dead_users(i64 %x) {
; RAW-LABEL: @unreachable_dead_users(
; RAW: add i8
; RAW-NOT: inttoptr
; RAW: ret i8
; RAW: dead:
; RAW-NEXT: %q = getelementptr i8, ptr poison, i64 1
; RAW-NEXT: %unused = load i8, ptr %q
; RAW-NEXT: ret i8 0
entry:
  %sum = add i64 %x, 1
  %p = inttoptr i64 %sum to ptr
  %low = trunc i64 %sum to i8
  ret i8 %low
dead:
  %q = getelementptr i8, ptr %p, i64 1
  %unused = load i8, ptr %q
  ret i8 0
}

; A narrowed arithmetic shift would introduce a dependency on input bit 31.
; Only bit 40 survives demand analysis, so keep the computation wide enough
; to shift that bit directly instead of filling from the discarded bit 31.
define i64 @sparse_ashr(i64 %x, i64 %y) {
; RAW-LABEL: @sparse_ashr(
; RAW: ashr i64 {{%.*}}, 30
; RAW: ret i64
  %a = or i64 %x, -32768
  %b = or i64 %y, 1099511627776
  %r = or i64 %a, %b
  %s = ashr i64 %r, 30
  %h = and i64 %s, 1024
  ret i64 %h
}
