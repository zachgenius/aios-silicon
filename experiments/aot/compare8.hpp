// Independent source-shard reader and ARM64 arithmetic for every checked logit.
void compareImage(const string& dir,qtext::Tokenizer& tok) {
    Image image(dir,true);
    qref::CPU cpu("models/qwen3-8b");
    auto check=[&](const Tokens& prompt,unsigned limit) {
        auto result=image.run(prompt,limit,true);
        cpu.reset();
        for(size_t i=0;i+1<prompt.size();++i) cpu.step(prompt[i],nullptr,nullptr,false);
        double worst=0;
        for(size_t i=0;i<result.size();++i) {
            auto ref=cpu.step(i?result[i-1]:prompt.back());
            auto scores=static_cast<const float*>(image.replay.capture.contents)+V*i;
            double err=0,scale=0;
            for(unsigned j=0;j<V;++j) {
                double a=scores[j],b=ref[j];
                err+=(a-b)*(a-b); scale+=b*b;
            }
            require(scale>0 && isfinite(err),"nonfinite reference");
            unsigned best=max_element(ref.begin(),ref.end())-ref.begin();
            worst=max(worst,sqrt(err/scale));
            cout<<"step "<<i<<" CPU="<<best<<" GPU="<<result[i]<<" relative="<<sqrt(err/scale)<<endl;
            require(best==result[i] && err<1.e-8*scale,"CPU agreement");
        }
        cout<<"prompt="<<prompt.size()<<" output="<<result.size()<<" logits="<<V*result.size()
            <<" worst="<<worst<<" text="<<tok.decode(result)<<endl;
        return result;
    };
    auto a=tok.encode("The capital of France is",false);
    auto first=check(a,6);
    check(tok.encode("2 + 2 =",false),4);
    check(tok.encode("What is 2 + 2? Answer with one digit.",true),6);
    require(first==image.run(a,6),"request isolation");
    for(unsigned id:{151643u,151645u}) image.run({17},64,false,id);
    cout<<"PASS Qwen3-8B source shards vs generated Metal, A/B/A and EOS"<<endl;
}
