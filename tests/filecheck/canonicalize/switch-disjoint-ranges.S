#
# This file is distributed under the MIT License. See LICENSE.md for details.
#

# RUN: llvm-mc -triple=x86_64-pc-linux-gnu -filetype=obj %s -o %t.o
# RUN: ld.lld -e _start %t.o -o %t
# RUN: %root/bin/revng quick artifact emit-tagless-c-as-single-file %t | FileCheck %s --implicit-check-not='switch (' --implicit-check-not='case '

# The compact guard accepts 10..14 or 20..24. Zero-extend the checked low
# 32 bits before indexing eight-byte code stubs. Entries outside those ranges
# are data, so filling the hole would introduce bogus jump targets.
# Recover one switch on the original selector, with exactly these ten cases.
# This is the x86-64 counterpart of the ARM CollectCFG disjoint-ranges test.

# CHECK-LABEL: disjoint_ranges(
# CHECK: switch ((generic32_t) argument_0) {
# CHECK: case 10U:
# CHECK-NEXT: {{.*}} = 110;
# CHECK: case 11U:
# CHECK-NEXT: {{.*}} = 111;
# CHECK: case 12U:
# CHECK-NEXT: {{.*}} = 112;
# CHECK: case 13U:
# CHECK-NEXT: {{.*}} = 113;
# CHECK: case 14U:
# CHECK-NEXT: {{.*}} = 114;
# CHECK: case 20U:
# CHECK-NEXT: {{.*}} = 120;
# CHECK: case 21U:
# CHECK-NEXT: {{.*}} = 121;
# CHECK: case 22U:
# CHECK-NEXT: {{.*}} = 122;
# CHECK: case 23U:
# CHECK-NEXT: {{.*}} = 123;
# CHECK: case 24U:
# CHECK-NEXT: {{.*}} = 124;
# CHECK: default:
# CHECK: return
# CHECK-LABEL: _start(

    .intel_syntax noprefix
    .text

    .globl disjoint_ranges
    .type disjoint_ranges, @function
disjoint_ranges:
    lea edx, [rdi - 10]
    lea ecx, [rdi - 20]
    cmp edx, 4
    cmova edx, ecx       /* (x - 10) > 4 ? x - 20 : x - 10, like ARM cmphi */
    cmp edx, 4
    ja .Lout             /* neither 10..14 nor 20..24 */
    mov eax, edi         /* zero-extended index */
    lea rdx, [rip + .Lrows]
    lea rax, [rdx + rax*8]
    jmp rax
.Lout:
    mov rax, -1
    ret
    .p2align 3
.Lrows:
    .quad 0, 0, 0, 0, 0, 0, 0, 0, 0, 0     /* x = 0..9: data */
    mov eax, 110         /* x = 10 */
    ret
    .p2align 3, 0xcc
    mov eax, 111
    ret
    .p2align 3, 0xcc
    mov eax, 112
    ret
    .p2align 3, 0xcc
    mov eax, 113
    ret
    .p2align 3, 0xcc
    mov eax, 114         /* x = 14 */
    ret
    .p2align 3, 0xcc
    .quad 0, 0, 0, 0, 0                    /* x = 15..19: data */
    mov eax, 120         /* x = 20 */
    ret
    .p2align 3, 0xcc
    mov eax, 121
    ret
    .p2align 3, 0xcc
    mov eax, 122
    ret
    .p2align 3, 0xcc
    mov eax, 123
    ret
    .p2align 3, 0xcc
    mov eax, 124         /* x = 24 */
    ret
    .p2align 3, 0xcc
    .quad 0                                /* x = 25: data */
    .size disjoint_ranges, .-disjoint_ranges

/* Entry point of the freestanding binary: a trap, not a test driver. */
    .globl _start
    .type _start, @function
_start:
    ud2
    .size _start, .-_start

    .section .note.GNU-stack,"",@progbits
