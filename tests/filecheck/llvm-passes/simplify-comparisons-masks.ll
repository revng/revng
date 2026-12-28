;
; This file is distributed under the MIT License. See LICENSE.md for details.
;

; RUN: %root/bin/revng opt -S -simplify-comparisons -dce -verify %s | FileCheck %s
; RUN: %root/bin/revng opt -S -type-shrinking -simplify-comparisons -dce -verify %s | FileCheck %s --check-prefix=ORDER

; Aligned cutoffs make the mask redundant; unaligned cutoffs must round up.
; All four unsigned predicates use the unmasked source, including endpoints
; that represent the full or empty set. Constants are not limited to 64 bits.

; The lifted guard clears high bits too. Type shrinking first exposes the
; 32-bit selector; only then does the mask clear a low-bit prefix alone.
; CHECK-LABEL: @wide_guard(
; ORDER-LABEL: @wide_guard(
define i1 @wide_guard(i64 %x) {
  %masked = and i64 %x, 4294967294
  %cmp = icmp ugt i64 %masked, 5
  ; CHECK: %cmp = icmp ugt i64 %masked, 5
  ; ORDER: %[[SELECTOR:[^ ]+]] = trunc i64 %x to i32
  ; ORDER-NEXT: %[[CMP:[^ ]+]] = icmp uge i32 %[[SELECTOR]], 6
  ; ORDER-NEXT: ret i1 %[[CMP]]
  ret i1 %cmp
}
; CHECK-LABEL: @aligned_gt(
define i1 @aligned_gt(i32 %x) {
  %masked = and i32 %x, -2
  %cmp = icmp ugt i32 %masked, 5
  ; CHECK-NOT: and
  ; CHECK: %cmp = icmp uge i32 %x, 6
  ; CHECK-NEXT: ret i1 %cmp
  ret i1 %cmp
}

; CHECK-LABEL: @aligned_le(
define i1 @aligned_le(i32 %x) {
  %masked = and i32 %x, -2
  %cmp = icmp ule i32 %masked, 5
  ; CHECK-NOT: and
  ; CHECK: %cmp = icmp ult i32 %x, 6
  ; CHECK-NEXT: ret i1 %cmp
  ret i1 %cmp
}

; CHECK-LABEL: @rounded_lt(
define i1 @rounded_lt(i32 %x) {
  %masked = and i32 %x, -4
  %cmp = icmp ult i32 %masked, 5
  ; CHECK-NOT: and
  ; CHECK: %cmp = icmp ult i32 %x, 8
  ; CHECK-NEXT: ret i1 %cmp
  ret i1 %cmp
}

; CHECK-LABEL: @rounded_ge(
define i1 @rounded_ge(i32 %x) {
  %masked = and i32 %x, -4
  %cmp = icmp uge i32 %masked, 5
  ; CHECK-NOT: and
  ; CHECK: %cmp = icmp uge i32 %x, 8
  ; CHECK-NEXT: ret i1 %cmp
  ret i1 %cmp
}

; CHECK-LABEL: @rounded_gt(
define i1 @rounded_gt(i32 %x) {
  %masked = and i32 %x, -4
  %cmp = icmp ugt i32 %masked, 4
  ; CHECK-NOT: and
  ; CHECK: %cmp = icmp uge i32 %x, 8
  ; CHECK-NEXT: ret i1 %cmp
  ret i1 %cmp
}

; CHECK-LABEL: @rounded_le(
define i1 @rounded_le(i32 %x) {
  %masked = and i32 %x, -4
  %cmp = icmp ule i32 %masked, 4
  ; CHECK-NOT: and
  ; CHECK: %cmp = icmp ult i32 %x, 8
  ; CHECK-NEXT: ret i1 %cmp
  ret i1 %cmp
}

; CHECK-LABEL: @first_bucket(
define i1 @first_bucket(i32 %x) {
  %masked = and i32 %x, -8
  %cmp = icmp ult i32 %masked, 3
  ; CHECK-NOT: and
  ; CHECK: %cmp = icmp ult i32 %x, 8
  ; CHECK-NEXT: ret i1 %cmp
  ret i1 %cmp
}

; CHECK-LABEL: @empty_lt(
define i1 @empty_lt(i8 %x) {
  %masked = and i8 %x, -2
  %cmp = icmp ult i8 %masked, 0
  ; CHECK-NOT: icmp
  ; CHECK: ret i1 false
  ret i1 %cmp
}

; CHECK-LABEL: @full_ge(
define i1 @full_ge(i8 %x) {
  %masked = and i8 %x, -2
  %cmp = icmp uge i8 %masked, 0
  ; CHECK-NOT: icmp
  ; CHECK: ret i1 true
  ret i1 %cmp
}

; CHECK-LABEL: @full_le(
define i1 @full_le(i8 %x) {
  %masked = and i8 %x, -2
  %cmp = icmp ule i8 %masked, 255
  ; CHECK-NOT: icmp
  ; CHECK: ret i1 true
  ret i1 %cmp
}

; CHECK-LABEL: @empty_gt(
define i1 @empty_gt(i8 %x) {
  %masked = and i8 %x, -2
  %cmp = icmp ugt i8 %masked, 255
  ; CHECK-NOT: icmp
  ; CHECK: ret i1 false
  ret i1 %cmp
}

; CHECK-LABEL: @round_to_full(
define i1 @round_to_full(i8 %x) {
  %masked = and i8 %x, -16
  %cmp = icmp ult i8 %masked, 255
  ; CHECK-NOT: icmp
  ; CHECK: ret i1 true
  ret i1 %cmp
}

; CHECK-LABEL: @round_to_empty(
define i1 @round_to_empty(i8 %x) {
  %masked = and i8 %x, -16
  %cmp = icmp uge i8 %masked, 255
  ; CHECK-NOT: icmp
  ; CHECK: ret i1 false
  ret i1 %cmp
}

; CHECK-LABEL: @wide_constant(
define i1 @wide_constant(i128 %x) {
  %masked = and i128 %x, -8
  %cmp = icmp ult i128 %masked, 18446744073709551617
  ; CHECK-NOT: and
  ; CHECK: %cmp = icmp ult i128 %x, {{(18446744073709551624|u0x10000000000000008)}}
  ; CHECK-NEXT: ret i1 %cmp
  ret i1 %cmp
}

; Shared masks keep the comparison on the same value as their other users.
; CHECK-LABEL: @shared_mask(
define i32 @shared_mask(i32 %x) {
  %masked = and i32 %x, -4
  %cmp = icmp ult i32 %masked, 5
  %flag = zext i1 %cmp to i32
  %result = add i32 %masked, %flag
  ; CHECK: %masked = and i32 %x, {{(-4|u0xfffffffc)}}
  ; CHECK-NEXT: %cmp = icmp ult i32 %masked, 5
  ; CHECK-NEXT: %flag = zext i1 %cmp to i32
  ; CHECK-NEXT: %result = add i32 %masked, %flag
  ; CHECK-NEXT: ret i32 %result
  ret i32 %result
}

; Signed comparisons use the same endpoint rounding.
; CHECK-LABEL: @signed_comparison(
define i1 @signed_comparison(i32 %x) {
  %masked = and i32 %x, -4
  %cmp = icmp slt i32 %masked, 5
  ; CHECK-NOT: and
  ; CHECK: %cmp = icmp slt i32 %x, 8
  ret i1 %cmp
}

; CHECK-LABEL: @mask_with_holes(
define i1 @mask_with_holes(i32 %x) {
  %masked = and i32 %x, -11
  %cmp = icmp ult i32 %masked, 5
  ; CHECK: %cmp = icmp ult i32 %masked, 5
  ret i1 %cmp
}

; Clearing high bits does not produce a single unsigned interval for x.
; CHECK-LABEL: @low_bit_mask(
define i1 @low_bit_mask(i32 %x) {
  %masked = and i32 %x, 255
  %cmp = icmp ult i32 %masked, 5
  ; CHECK: %cmp = icmp ult i32 %masked, 5
  ret i1 %cmp
}

; CHECK-LABEL: @signed_le(
define i1 @signed_le(i8 %x) {
  %masked = and i8 %x, -4
  %cmp = icmp sle i8 %masked, -5
  ; CHECK: %cmp = icmp slt i8 %x, -4
  ret i1 %cmp
}

; CHECK-LABEL: @signed_gt(
define i1 @signed_gt(i8 %x) {
  %masked = and i8 %x, -4
  %cmp = icmp sgt i8 %masked, -5
  ; CHECK: %cmp = icmp sge i8 %x, -4
  ret i1 %cmp
}

; CHECK-LABEL: @signed_ge(
define i1 @signed_ge(i8 %x) {
  %masked = and i8 %x, -4
  %cmp = icmp sge i8 %masked, -5
  ; CHECK: %cmp = icmp sge i8 %x, -4
  ret i1 %cmp
}

; Rounding across the signed boundary must not turn a full set into empty.
; CHECK-LABEL: @signed_full(
define i1 @signed_full(i8 %x) {
  %masked = and i8 %x, -4
  %cmp = icmp slt i8 %masked, 127
  ; CHECK: ret i1 true
  ret i1 %cmp
}

; CHECK-LABEL: @signed_empty(
define i1 @signed_empty(i8 %x) {
  %masked = and i8 %x, -4
  %cmp = icmp sge i8 %masked, 127
  ; CHECK: ret i1 false
  ret i1 %cmp
}
