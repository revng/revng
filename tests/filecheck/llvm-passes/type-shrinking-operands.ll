;
; This file is distributed under the MIT License. See LICENSE.md for details.
;

; RUN: %root/bin/revng opt -S -type-shrinking -verify %s | FileCheck %s --check-prefix=RAW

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
; RAW: [[MERGED:%.*]] = or i64 {{%.*}}, [[KNOWN]]
; RAW-NEXT: [[BIT:%.*]] = and i64 [[MERGED]], u0x10000000000
; RAW-NEXT: ret i64 [[BIT]]
  %a = or i64 %x, -32768
  %b = or i64 %y, 1099511627776
  %r = or i64 %a, %b
  %h = and i64 %r, 1099511627776
  ret i64 %h
}

