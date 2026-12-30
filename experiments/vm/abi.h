// Shared layout for the ARM64 and Metal interpreters. All fields are 32-bit.
enum Opcode : unsigned {
#define OP(name,a,b,c) op_##name,
#include "ops.inc"
#undef OP
    op_count
};
enum Status : unsigned {
    Running, Done, Fuel, Stack, Output, Bounds, ProgramCounter, CallOrder, Allowance, Numeric
};
struct Instruction { unsigned op,a,b,c; };
struct Image {
    unsigned magic,version,length,inputs,steps,depth,outputs,prompts;
    Instruction code[256];
};
struct Frame { unsigned pc,reg[32]; };
// Runtime dispatch ABI, separate from the serialized bytecode.
struct ReplayLimits { unsigned phase,prefix,score; };
struct State {
    // Two (location,length) ranges per prompt, trunk first then scored step.
    unsigned ranges[8],args[32],lens[2],budget;
    unsigned pc,steps,status,depth,peak,backs,count,mask,forwards;
    unsigned nextSlot,waiting,reg[32],out[64],scores[8];
    Frame stack[8];
};
