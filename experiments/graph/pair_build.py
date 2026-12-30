"""E302. Build two instrumented workers under build/pair. Leave both originals intact."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile

here=Path(__file__).resolve().parent
base=Path("build/pair").resolve()
brew=Path("/opt/homebrew/opt/ggml")
llama=brew.parent/"llama.cpp"
version="1.3.0"
source=base/("ggml-"+version)
plugin=base/"plugins"
lib=base/"libpair.dylib"
metal=source/"src/ggml-metal"
hash_tar="23607509b44d9a6ced6f0ebfbc19505c014a47395e8edd1082b1a9fc61322832"


def run(*args):
    subprocess.run(list(map(str,args)),check=True,timeout=180)


def replace(text,old,new,n=1):
    if text.count(old)!=n:
        raise ValueError(old)
    return text.replace(old,new)


def backend():
    tar=base/"ggml.tar.gz"
    if not tar.exists():
        run("curl","--max-time","90","-fsSL",
            f"https://github.com/ggml-org/ggml/archive/refs/tags/v{version}.tar.gz","-o",tar)
    if hashlib.sha256(tar.read_bytes()).hexdigest()!=hash_tar:
        raise ValueError("ggml release checksum")
    print("ggml",version,hash_tar)
    with tarfile.open(tar) as t:
        t.extractall(base,filter="data")
    file=metal/"ggml-metal-device.m"
    text=replace(file.read_text(),"struct ggml_metal_pipeline {",
                 '#include "pair.h"\nstruct ggml_metal_pipeline {')
    text=replace(text,"id<MTLComputePipelineState> obj;","id<MTLComputePipelineState> obj; char category;")
    text=replace(text,"res.pipeline->obj = obj;",'''res.pipeline->obj = obj;
        res.pipeline->category =
            strstr(name,"kernel_mul_mm_") || strstr(name,"kernel_mul_mv_") ? 'P' :
            strstr(name,"kernel_flash_attn_ext") ? 'A' :
            strstr(name,"kernel_set_rows") || strstr(name,"kernel_cpy_") ? 'C' : 'R';''')
    text=replace(text,"struct ggml_metal_encoder {","struct ggml_metal_encoder { PairPass pass;")
    text=replace(text,"    if (concurrent) {",'''    pair_register(&res->pass,cmd_buf,concurrent);
    if (res->pass.measured) return res;
    if (concurrent) {''')
    text=replace(text,"    [encoder->obj setComputePipelineState:pipeline.pipeline->obj];",'''
    if (encoder->pass.measured) {
        id<MTLComputeCommandEncoder> next = pair_enter(&encoder->pass,encoder->obj,pipeline.pipeline->category);
        if (next != encoder->obj) {
            [encoder->obj release];
            encoder->obj = [next retain];
        }
    }
    [encoder->obj setComputePipelineState:pipeline.pipeline->obj];''')
    file.write_text(text)
    with (metal/"CMakeLists.txt").open("a") as out:
        print(f'\ntarget_link_libraries(ggml-metal PRIVATE "{lib}")',file=out)
        print(f'target_include_directories(ggml-metal PRIVATE "{here}")',file=out)
    run("cmake","-S",source,"-B",base/"cmake","-DCMAKE_BUILD_TYPE=Release",
        "-DGGML_BACKEND_DL=ON","-DGGML_BUILD_EXAMPLES=OFF","-DGGML_BUILD_TESTS=OFF",
        "-DGGML_METAL_EMBED_LIBRARY=ON","-DGGML_NATIVE=OFF","-DGGML_LTO=ON",
        "-DGGML_CCACHE=OFF","-DGGML_ALL_WARNINGS=OFF","-DGGML_OPENMP=OFF")
    run("cmake","--build",base/"cmake","--target","ggml-metal","-j4")
    so=plugin/"libggml-metal.so"
    shutil.copyfile(next((base/"cmake").rglob(so.name)),so)
    run("install_name_tool","-change","@rpath/libggml-base.1.dylib",brew/"lib/libggml-base.1.dylib",so)
    run("codesign","--force","--sign","-",so)
    run("otool","-L",so)
    for f in (brew/"libexec").glob("*.so"):
        if f.name!=so.name and not (plugin/f.name).exists():
            (plugin/f.name).symlink_to(f)


def control():
    text=replace((here/"control.mm").read_text(),"ggml_backend_load_all();",
                 f'ggml_backend_load_all_from_path("{plugin}");')
    text=replace(text,"if(llama_decode(ctx,llama_batch_get_one(tokens.data()+offset,chunk)))",
                 "pair_phase(0,offset);\n            if(llama_decode(ctx,llama_batch_get_one(tokens.data()+offset,chunk)))")
    text=replace(text,"gap.decoding=gap.inspect","pair_phase(i!=0,i?i-1:offset);\n            gap.decoding=gap.inspect")
    text=replace(text,"auto start=Timer::now();\n            auto out=engine.run(prompt,count,first,start);",
                 "pair_begin();\n            auto start=Timer::now();\n            auto out=engine.run(prompt,count,first,start);")
    text=replace(text,"auto total=elapsed(start);","auto total=elapsed(start);\n            pair_end();")
    path=base/"control.cpp"
    path.write_text('#include "pair.h"\n'+text)
    run("xcrun","clang++","-std=c++20","-O3","-DAIOS_GAP","-DAIOS_LONG_CONTROL","-DAIOS_4K",
        "-Wno-deprecated-declarations","-I",here,"-I",llama/"include","-I",brew/"include",path,
        "-L",llama/"lib","-L",brew/"lib","-lllama","-lggml","-lggml-base",lib,"-o",base/"control")


def independent(key="mixed"):
    root=Path(Path("build/isa",key).read_text().strip())
    plan=json.loads((root/"manifest.json").read_text())
    if hashlib.sha256((root/"window").read_bytes()).hexdigest()!=plan["binding"]["worker"]:
        raise ValueError("mixed worker")
    image=base/("image" if key=="mixed" else key)
    image.mkdir(exist_ok=True)
    for p in root.iterdir():
        if p.suffix in (".archive",".metallib",".inc",".bin"):
            dst=image/p.name
            if dst.is_symlink():dst.unlink()
            dst.symlink_to(p.resolve())
    text=(here/"bound.mm").read_text()
    # Classify matrix products by the compiler's dense records. For the
    # remaining vector path require a binary SIMD reduction over constant W.
    products=",".join(str(x["call"]) for x in plan["prefill"]["dense"])
    text=replace(text,"void encode(Encoder e,", "void encode(PairPass& pass,Encoder __strong& e,")
    text=replace(text,"        set(5,error);",f"""
        auto scope=[&](char key){{
            e=pair_enter(&pass,e,key);
            set(5,error);
        }};
        static constexpr unsigned denseCalls[]={{{products}}};
        check(!narrow,"full tiles only");""")
    text=replace(text,"if(a.op==CallGraph){","""if(a.op==CallGraph){
                bool mv=op.count==2 && op.off[1]<weights && op.threads==op.n*32 && op.n>=1024;
                bool mm=block && binary_search(begin(denseCalls),std::end(denseCalls),a.at);
                scope(mm || mv?'P':'R');""")
    text=replace(text,"}else if(a.op==Last){","}else if(a.op==Last){\n                scope('R');")
    text=replace(text,"auto seq=program+a.at;","scope('C');\n                auto seq=program+a.at;")
    text=replace(text,"set(0,data,seq[2].off[0]);","scope('A');\n                [e setBytes:&z length:sizeof(z) atIndex:3];\n                set(0,data,seq[2].off[0]);")
    text=replace(text,"if(select){","if(select){\n            scope('R');")
    text=replace(text,"auto start=batch::Clock::now();","pair_begin();\n        auto start=batch::Clock::now();")
    text=replace(text,"auto e=[cmd computeCommandEncoder];","""PairPass pass{};
            pair_register(&pass,cmd,false);
            Encoder e=pass.measured?nil:[cmd computeCommandEncoder];""",2)
    text=replace(text,'check(e,"prefill encoder");\n            encode(e,',
                 'pair_phase(0,pos);\n            encode(pass,e,')
    text=replace(text,'check(e,"feedback encoder");',"")
    text=replace(text,"for(unsigned j=1;j<limit","pair_phase(1,0);\n        for(unsigned j=1;j<limit")
    text=replace(text,"[e setComputePipelineState:feed];",
                 "pair_phase(1,j-1);\n                e=pair_enter(&pass,e,'R');\n                [e setComputePipelineState:feed];")
    text=replace(text,"encode(e,pos,1,1,true);","encode(pass,e,pos,1,1,true);")
    text=replace(text,"if(getenv(\"AIOS_REPORT_TILES\"))","pair_end();\n        if(getenv(\"AIOS_REPORT_TILES\"))")
    path=base/(image.name+".mm" if key!="mixed" else "bound.mm")
    path.write_text('#import <Metal/Metal.h>\n#include "pair.h"\n'+text)
    run("xcrun","clang++","-std=c++20","-O2","-ffp-contract=off","-fobjc-arc","-Wl,-dead_strip",
        "-framework","Foundation","-framework","Metal","-iquote",image,"-iquote",here,path,lib,
        "-o",image/"window")


if __name__=="__main__":
    plugin.mkdir(parents=True,exist_ok=True)
    run("xcrun","clang++","-std=c++20","-O2","-fobjc-arc","-dynamiclib","-framework","Metal",
        "-framework","Foundation",here/"pair.mm","-install_name",lib,"-o",lib)
    backend()
    control()
    independent()
