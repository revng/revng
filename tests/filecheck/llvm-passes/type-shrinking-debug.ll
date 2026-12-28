;
; This file is distributed under the MIT License. See LICENSE.md for details.
;

; RUN: %root/bin/revng opt -S -type-shrinking -verify %s | FileCheck %s

; Salvage the dead user's expression before replacing its producer with zero.
; The variable describes x + 3, not the constant 2.
; CHECK-LABEL: @dead_chain(
; CHECK: dbg.value(metadata i64 %x,
; CHECK-SAME: !DIExpression(DW_OP_plus_uconst, 1, DW_OP_plus_uconst, 2, DW_OP_stack_value)
; CHECK: ret void
define void @dead_chain(i64 %x) !dbg !4 {
  %a = add i64 %x, 1, !dbg !7
  %b = add i64 %a, 2, !dbg !7
  call void @llvm.dbg.value(metadata i64 %b, metadata !6, metadata !DIExpression()), !dbg !7
  ret void, !dbg !7
}

declare void @llvm.dbg.value(metadata, metadata, metadata)

!llvm.dbg.cu = !{!0}
!llvm.module.flags = !{!3}
!0 = distinct !DICompileUnit(language: DW_LANG_C99, file: !1, producer: "test", isOptimized: true, runtimeVersion: 0, emissionKind: FullDebug)
!1 = !DIFile(filename: "test.c", directory: "/")
!2 = !{}
!3 = !{i32 2, !"Debug Info Version", i32 3}
!4 = distinct !DISubprogram(name: "dead_chain", scope: !1, file: !1, line: 1, type: !5, scopeLine: 1, spFlags: DISPFlagDefinition, unit: !0)
!5 = !DISubroutineType(types: !2)
!6 = !DILocalVariable(name: "b", scope: !4, file: !1, line: 1, type: !8)
!7 = !DILocation(line: 1, column: 1, scope: !4)
!8 = !DIBasicType(name: "long", size: 64, encoding: DW_ATE_signed)
