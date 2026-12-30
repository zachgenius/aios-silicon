#pragma once
#if defined(AIOS_XL_REQUEST)
constexpr unsigned maxPrompt=8192;
#elif defined(AIOS_LONG_REQUEST)
constexpr unsigned maxPrompt=2048;
#else
constexpr unsigned maxPrompt=512;
#endif
constexpr unsigned maxOutput=64;
struct Request {
    unsigned n,limit,eos,count,status;
    unsigned ids[maxPrompt],output[maxOutput];
};
static_assert(sizeof(Request)==(5+maxPrompt+maxOutput)*4);
