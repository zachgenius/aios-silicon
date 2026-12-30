#include "heads.hpp"
int main(int argc,char** argv){
    @autoreleasepool{
        require(argc==2,@"mode");
        auto root=std::filesystem::canonical(argv[0]).parent_path();
        bool place=std::string(argv[1])=="place";
        auto net=std::make_unique<Heads>(root,std::string(argv[1])!="cpu");
        std::ifstream data(root/"states.bin",std::ios::binary);
        std::array<float,1024> state;
        std::array<float,Heads::channels> scores;
        unsigned ids[3],n=0;
        while(data.read((char*)state.data(),sizeof state))@autoreleasepool{
            require(++n<=768,@"row cap");
            net->predict(state.data(),ids,scores.data());
            if(place){
                if(n==3)break;
            }else require(fwrite(scores.data(),sizeof scores,1,stdout)==1,@"scores");
        }
        if(place){require(n==3,@"count");puts("learned heads PASS");}
        else require(n && data.eof() && !data.gcount(),@"states");
    }
}
