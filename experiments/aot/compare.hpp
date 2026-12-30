// The independent ARM64 reader opens original tensors. The E22 control
// records its own schedule and allocates separate activation buffers.
void compareImage(const string& dir,qtext::Tokenizer& tok) {
    Image generated(dir,true);
    Metal previous(dir,Gate::Fixed);
    string path="models/qwen3/model.safetensors";
    verified(path,1503300328,compiled::original);
    qref::CPU cpu(path);
    auto check=[&](const Tokens& prompt,unsigned limit,bool arm) {
        auto result=generated.run(prompt,limit,true);
        auto old=previous.autonomous(prompt,limit,false,true);
        require(old.output==result,"old schedule diverged");
        const auto* capture=static_cast<const float*>(generated.replay.capture.contents);
        double worst=0;
        if (arm) cpu.reset();
        for (size_t i=0;i<result.size();++i) {
            auto actual=capture+V*i;
            require(!memcmp(actual,previous.captured(i),V*4),"logit difference");
            if (arm) {
                if (!i) for(size_t j=0;j+1<prompt.size();++j) cpu.step(prompt[j]);
                auto expected=cpu.step(i?result[i-1]:prompt.back());
                double err=0,scale=0;
                for (unsigned k=0;k<V;++k) {
                    double a=actual[k],b=expected[k];
                    err+=(a-b)*(a-b); scale+=b*b;
                }
                require(scale>0 && err<1e-8*scale,"CPU logit error");
                require(max_element(expected.begin(),expected.end())-expected.begin()==result[i],"CPU choice");
                worst=max(worst,sqrt(err/scale));
            }
        }
        require(all_of(capture+V*result.size(),capture+64*V,[](float f){return isnan(f);}),"past stop");
        cout<<"exact prompt="<<prompt.size()<<" limit="<<limit<<" decisions="<<result.size()
            <<" logits="<<V*result.size()<<" cpu="<<arm<<" worst_relative="<<worst<<endl;
        return result;
    };
    auto a=tok.encode("The capital of France is",false);
    auto answer=check(a,12,true);
    auto chat=check(tok.encode("What is 2 + 2? Answer with one digit.",true),32,true);
    require(eos(chat.back()),"natural EOS");
    check(tok.encode("A windmill turns when",false),7,true);
    check(Tokens(127,17),1,false);
    check(Tokens(64,17),64,false);
    require(check(a,12,false)==answer,"A/B/A");
    for(unsigned id:{151643u,151645u}) generated.run({17},64,false,id);
    cout<<"PASS old schedule, original BF16 CPU, both stops, boundary and request reuse"<<endl;
}
