"""The projection probes are Linux-only and never linked into a guest image."""
from pathlib import Path
import platform
import subprocess
import tempfile
import unittest


SOURCE = r"""
#include <cstdlib>
#include <cstring>
#include <thread>
#include "team.hpp"
#include "x86.hpp"
extern "C" [[noreturn]] void team_timeout(){std::abort();}
constexpr size_t promptStride=192*4;
#define MAX_INPUT 160
#define MAX_OUTPUT 144
#define PROFILE_POSITIONS 0
#include "position_trial.hpp"

int main(int argc,char** argv){
    if(argc!=2)return 2;
    if(!__builtin_cpu_supports("avx512f") || !__builtin_cpu_supports("avx2") ||
       !__builtin_cpu_supports("fma"))return 77;
    constexpr uint n=144,k=160,stride=192;
    unsigned short weights[n*k];
    float x[stride*32],y[stride*32];
    for(uint i=0;i<n*k;i++)weights[i]=((i%5<3)?0x8000:0)|(0x3b00+i*73%1600);
    unsigned workers=unsigned(std::atoi(argv[1]));
    if(workers>=1 && workers<=4){
        team::team_init(workers);
        std::thread threads[3];
        for(uint id=1;id<workers;id++){
            threads[id-1]=std::thread(team::team_worker,id);
            team::team_ready(id);
        }
        for(uint seed:{0u,1u,0u}){
            for(uint i=0;i<stride*32;i++){
                x[i]=float(int((i*31+seed*53)%367)-182)/57;
                y[i]=-123456.f;
            }
            position_trial<n,k,false>(x,weights,y);
            for(uint i=0;i<stride*32;i++){
                uint r=i%stride;
                float gold=r<n?dot_body<k,false>(x+i-r,weights+r*k):-123456.f;
                if(std::memcmp(&gold,y+i,4))std::abort();
            }
        }
        team::team_finish();
        for(uint id=1;id<workers;id++)threads[id-1].join();
    }
}
"""


@unittest.skipUnless(platform.system()=="Linux" and platform.machine()=="x86_64","Linux x86")
class PositionTest(unittest.TestCase):
    def test_full_tile(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp)/"position"
            for paired in (0,1):
                subprocess.run(["g++","-std=c++20","-O3","-mavx2","-mfma","-mf16c","-pthread",
                                "-ffp-contract=off","-fno-strict-aliasing","-DAIOS_AVX2",
                                f"-DPAIR_POSITIONS={paired}","-I",Path(__file__).resolve().parent,
                                "-x","c++","-","-o",exe],input=SOURCE,text=True,check=True)
                if "avx512f" in Path("/proc/cpuinfo").read_text().split():
                    for workers in (1,3,4):
                        subprocess.run([exe,str(workers)],check=True,timeout=30)


if __name__=="__main__":
    unittest.main()
