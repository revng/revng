;
; This file is distributed under the MIT License. See LICENSE.md for details.
;

; RUN: %root/bin/revng opt -S -simplify-cfg-with-hoist-and-sink -verify %s | FileCheck %s
; RUN: %root/bin/revng opt -S -simplify-cfg-with-hoist-and-sink -instcombine -simplify-cfg-with-hoist-and-sink -verify %s | FileCheck %s

; Keep the original selector and address cases. LLVM's default range reduction
; would subtract 4096 and rotate by three, obscuring the selector for later
; materialization. InstCombine would then express the rotation as a funnel shift.

; CHECK-LABEL: define i32 @dispatch(
; CHECK-NEXT: entry:
; CHECK-NEXT: switch i64 %address, label %default [
; CHECK-NEXT: i64 u0x1000, label %case0
; CHECK-NEXT: i64 u0x1008, label %case1
; CHECK-NEXT: i64 u0x1010, label %case2
; CHECK-NEXT: i64 u0x1018, label %case3
; CHECK-NEXT: ]

target datalayout = "e-m:e-p:64:64-i64:64-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"
declare i32 @action0()
declare i32 @action1()
declare i32 @action2()
declare i32 @action3()
declare i32 @action4()
define i32 @dispatch(i64 %address) {
entry:
  switch i64 %address, label %default [
    i64 4096, label %case0
    i64 4104, label %case1
    i64 4112, label %case2
    i64 4120, label %case3
  ]
case0:
  %r0 = call i32 @action0()
  ret i32 %r0
case1:
  %r1 = call i32 @action1()
  ret i32 %r1
case2:
  %r2 = call i32 @action2()
  ret i32 %r2
case3:
  %r3 = call i32 @action3()
  ret i32 %r3
default:
  %r4 = call i32 @action4()
  ret i32 %r4
}

; Fold a range guard into its switch while retaining the original selector.
; CHECK-LABEL: define i32 @guarded_dispatch(
; CHECK-NEXT: entry:
; CHECK-NEXT: switch i64 %index, label %default [
; CHECK-NEXT: i64 0, label %case0
; CHECK-NEXT: i64 1, label %case1
; CHECK-NEXT: i64 2, label %case2
; CHECK-NEXT: i64 3, label %case3
; CHECK-NEXT: ]
define i32 @guarded_dispatch(i64 %index) {
entry:
  %outside = icmp ugt i64 %index, 3
  br i1 %outside, label %default, label %dispatch

dispatch:
  switch i64 %index, label %unexpected [
    i64 0, label %case0
    i64 1, label %case1
    i64 2, label %case2
    i64 3, label %case3
  ]
case0:
  %r0 = call i32 @action0()
  ret i32 %r0
case1:
  %r1 = call i32 @action1()
  ret i32 %r1
case2:
  %r2 = call i32 @action2()
  ret i32 %r2
case3:
  %r3 = call i32 @action3()
  ret i32 %r3
default:
  %r4 = call i32 @action4()
  ret i32 %r4
unexpected:
  unreachable
}
