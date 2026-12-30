// Native text front end for the pinned Qwen3 byte-BPE tokenizer.
// The machine protocol remains independent of this front end.
static int textMain(int argc,char** argv){
    const char* usage="usage: reasoning [--chat] [--tokens 1..64] [--] PROMPT";
    unsigned count=12;
    bool chat=false;
    int i=1;
    while(i<argc){
        string arg=argv[i];
        if(arg=="--"){i++;break;}
        if(arg=="--help"){puts(usage);return 0;}
        if(arg=="--chat"){chat=true;i++;continue;}
        if(arg=="--tokens"){
            check(++i<argc,usage);
            string value=argv[i++];
            check(value.size()<=2 && !value.empty() && value.find_first_not_of("0123456789")==string::npos,usage);
            count=unsigned(stoul(value));
            check(count && count<=64,usage);
            continue;
        }
        check(!arg.starts_with("--"),usage);
        break;
    }
    check(i+1==argc && *argv[i],usage);
    auto root=filesystem::canonical(argv[0]).parent_path();
    qtext::Tokenizer tok((root/"tokenizer.json").string());
    auto ids=tok.encode(argv[i],chat);
    unsigned n=ids.size();
    check(n && n<=32768 && n+count-1<=capacity,"request bounds");
    for(auto id:ids)check(id<batch::vocab,"token range");
    unsigned need=n+count-1;
    if(hasTail && n%tileRows>=32)need=max(need,(n/tileRows+1)*tileRows);
    Worker worker(need,root/"data.bin",true);
    worker.render=&tok;
    worker.run(ids,count,false,true);
    return 0;
}
