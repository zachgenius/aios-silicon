# args = four token IDs. Score affordable prompts and return each winner.
# Value 4 is an explicit abstention outside the four candidate indices.
.limits 4 128 0 2 2
li r8 4
li r9 1
fits r10 0
jz r10 skip0
score r0 0 0
li r11 0
add r12 r11 r9
# r12 is the loop index. r11 tracks the best.
scan0:
get r13 r12
get r14 r11
fgt r15 r13 r14
jz r15 keep0
mov r11 r12
keep0:
add r12 r12 r9
eq r15 r12 r8
jz r15 scan0
emit r11
jump second
skip0:
emit r8
second:
fits r10 1
jz r10 skip1
score r0 1 0
li r11 0
li r12 1
scan1:
get r13 r12
get r14 r11
fgt r15 r13 r14
jz r15 keep1
mov r11 r12
keep1:
add r12 r12 r9
eq r15 r12 r8
jz r15 scan1
emit r11
halt
skip1:
emit r8
halt
