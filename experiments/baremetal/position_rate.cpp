// A Linux compute-only comparison for the 16-lane FP32 projection kernels.
// No model, loads of matrix operands, reductions or inference in the FMA loop.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include "team.hpp"
extern "C" [[noreturn]] void team_timeout(){std::abort();}

constexpr unsigned trips=1<<20, repeat=8, chains=16, width=16, workers=4;
static_assert(trips*repeat <= (1u<<24));
alignas(64) static float sums[workers][chains*width];

__attribute__((target("avx512f"),noinline))
static void work(const void*,unsigned id,unsigned){
    unsigned n=trips;
    float one=1;
    // All chains start at zero and add exactly one per operation.
    asm volatile(
        "vbroadcastss %[one], %%zmm16\n\t"
        ".irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15\n\t"
        "vxorps %%zmm\\i, %%zmm\\i, %%zmm\\i\n\t"
        ".endr\n\t"
        ".p2align 6\n1:\n\t"
        ".rept %c[unroll]\n\t"
        ".irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15\n\t"
        "vfmadd231ps %%zmm16, %%zmm16, %%zmm\\i\n\t"
        ".endr\n\t.endr\n\t"
        "dec %[n]\n\tjnz 1b\n\t"
        ".irp i,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15\n\t"
        "vmovaps %%zmm\\i, 64*\\i(%[dst])\n\t"
        ".endr"
        : [n] "+&r"(n)
        : [dst] "r"(sums[id]), [one] "m"(one), [unroll] "i"(repeat)
        : "memory","cc","zmm0","zmm1","zmm2","zmm3","zmm4","zmm5","zmm6","zmm7",
          "zmm8","zmm9","zmm10","zmm11","zmm12","zmm13","zmm14","zmm15","zmm16");
}

int main(){
    if(!__builtin_cpu_supports("avx512f"))return 1;
    team::team_init(workers);
    std::thread threads[workers-1];
    for(unsigned i=1;i<workers;i++){
        threads[i-1]=std::thread(team::team_worker,i);
        team::team_ready(i);
    }
    constexpr unsigned blocks=12;
    constexpr auto flops=2ull*trips*repeat*chains*width*workers*blocks;
    std::printf("{\"workers\":%u,\"flops\":%llu,\"elapsed_ns\":[",workers,flops);
    for(int sample=-1;sample<9;sample++){
        long long ns=0;
        for(unsigned b=0;b<blocks;b++){
            for(auto& cpu:sums)for(float& value:cpu)value=-1;
            auto begin=std::chrono::steady_clock::now();
            team::dispatch(work,nullptr);
            ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now()-begin).count();
            for(auto& cpu:sums)for(float value:cpu)if(value!=float(trips*repeat))std::abort();
        }
        if(sample>=0)std::printf("%s%lld",sample?",":"",ns);
    }
    team::team_finish();
    for(auto& t:threads)t.join();
    std::puts("],\"verified\":true}");
}
