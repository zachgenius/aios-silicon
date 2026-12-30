# args = four token IDs. Enumerate distinct role assignments.
# Keep the first maximum. Numeric code = 4*first + second.
.limits 4 768 0 1 2
score r0 0 0
score r4 1 0
li r8 0
li r9 4
li r10 1
outer:
li r11 0
inner:
eq r12 r8 r11
jz r12 evaluate
jump next
evaluate:
get r13 r8
add r14 r9 r11
get r14 r14
fadd r15 r13 r14
jz r16 win
fgt r12 r15 r17
jz r12 next
win:
mov r16 r10
mov r17 r15
mul r18 r8 r9
add r18 r18 r11
next:
add r11 r11 r10
eq r12 r11 r9
jz r12 inner
add r8 r8 r10
eq r12 r8 r9
jz r12 outer
emit r18
halt
