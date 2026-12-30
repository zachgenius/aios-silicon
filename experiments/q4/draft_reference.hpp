// Diagnostic only. Re-evaluate one block from raw BF16 parameters and
// captured features with scalar double accumulators and a full causal softmax.
// No draft GPU intermediates enter the reference.
template<class Engine>
void validateBlock(DFlash& f,Engine& engine,int anchor,unsigned n) {
    using Row=vector<double>;
    using Rows=vector<Row>;
    auto w=[&](const string& name) {
        return reinterpret_cast<const uint16_t*>(f.file.data+draftTensors.at(name).offset);
    };
    auto value=[](uint16_t raw) {
        float v;
        uint32_t u=uint32_t(raw)*65536;
        memcpy(&v,&u,4);
        return double(v);
    };
    auto project=[&](const Row& x,const string& name) {
        auto key=name+".weight";
        auto t=draftTensors.at(key);
        need(x.size()==t.w,"CPU shape");
        Row result(t.h);
        auto a=w(key);
        for(double& y:result) {
            for(double v:x) y+=v*value(*a++);
        }
        return result;
    };
    auto rms=[&](Row v,const string& name) {
        double scale=sqrt(inner_product(v.begin(),v.end(),v.begin(),0.)/v.size()+1e-6);
        auto weights=w(name+".weight");
        for(auto& z:v) z=z/scale*value(*weights++);
        return v;
    };
    auto compare=[&](string name,const Row& v,int t) {
        auto gpu=f.debug.at(name).ptr()+2048*t;
        double err=0,sum=0;
        for(unsigned j=0;j<v.size();++j) {
            double d=v[j]-gpu[j];
            err+=d*d;sum+=v[j]*v[j];
        }
        if(t<=1) fprintf(stderr,"%s[%d] rel=%.7g first=%.6g/%.6g\n",name.c_str(),t,sqrt(err/sum),v[0],gpu[0]);
    };
    unsigned start=engine.pos;
    Rows ctx,hidden;
    for(unsigned i=0;i<start;++i) {
        auto p=f.taps.at(i*10240).ptr();
        ctx.push_back(rms(project(Row(p,p+10240),"fc"),"hidden_norm"));
    }
    for(unsigned i=0;i<start;++i) compare("ctx",ctx[i],i);
    for(unsigned i=0;i<n;++i) {
        float input[2048];
        engine.embedding("token_embd.weight",i?248077:anchor,input);
        hidden.emplace_back(input,input+2048);
    }
    for(int layer=0;layer<5;++layer) {
        string b="layers."+to_string(layer)+".",a=b+"self_attn.";
        auto rotate=[&](Row x,const string& norm,unsigned pos) {
            for(unsigned j=0;j<x.size();j+=128) {
                Row vec=rms(Row(x.begin()+j,x.begin()+j+128),a+norm);
                for(int k=0;k<64;++k) {
                    double angle=pos/pow(1e7,k/64.);
                    x[j+k]=cos(angle)*vec[k]-sin(angle)*vec[k+64];
                    x[j+k+64]=sin(angle)*vec[k]+cos(angle)*vec[k+64];
                }
            }
            return x;
        };
        Rows keys,values;
        auto append=[&](const Row& x) {
            keys.push_back(rotate(project(x,a+"k_proj"),"k_norm",keys.size()));
            values.push_back(project(x,a+"v_proj"));
        };
        for(auto& x:ctx) append(x);
        for(int side=0;side<2;++side) {
            string op=b+(side?"mlp_conv.":"attention_conv.");
            auto base=w(op+"base_kernel");
            Rows norm,delta,out;
            for(auto& x:hidden) {
                norm.push_back(rms(x,b+(side?"post_attention_layernorm":"input_layernorm")));
                delta.push_back(project(norm.back(),op+"kernel_projection"));
            }
            auto conv=[&](const Rows& rows,unsigned t,int channel) {
                Row dst(2048);
                for(int j=0;j<2048;++j) for(unsigned lag=0;lag<=min(1u,t);++lag) {
                    int k=channel*2+lag;
                    dst[j]+=rows[t-lag][j]*(value(base[k*2048+j])+delta[t][k*128+j/16]);
                }
                return dst;
            };
            for(unsigned t=0;t<n;++t) {
                auto x=conv(norm,t,0);
                if(side) {
                    auto up=project(x,b+"mlp.up_proj"),gate=project(x,b+"mlp.gate_proj");
                    for(int j=0;j<6144;++j) up[j]*=gate[j]/(1+exp(-gate[j]));
                    out.push_back(project(up,b+"mlp.down_proj"));
                } else {
                    compare(b+"pre",x,t);
                    append(x);
                    auto q=rotate(project(x,a+"q_proj"),"q_norm",start+t);
                    compare(b+"q",q,t);
                    Row y(2048);
                    for(int h=0;h<16;++h) {
                        Row scores;
                        for(auto& k:keys) scores.push_back(inner_product(
                            q.begin()+128*h,q.begin()+128*(h+1),k.begin()+128*(h/8),0.)/sqrt(128.));
                        double peak=*max_element(scores.begin(),scores.end()),sum=0;
                        for(auto& s:scores) { s=exp(s-peak); sum+=s; }
                        for(unsigned i=0;i<values.size();++i)
                            for(int j=0;j<128;++j) y[h*128+j]+=scores[i]/sum*values[i][h/8*128+j];
                    }
                    compare(b+"att",y,t);
                    out.push_back(project(y,a+"o_proj"));
                }
            }
            for(unsigned t=0;t<n;++t) {
                auto y=conv(out,t,1);
                for(unsigned j=0;j<2048;++j) hidden[t][j]+=y[j];
                compare(b+(side?"end":"mid"),hidden[t],t);
            }
        }
    }
    double worst=0;
    for(unsigned t=1;t<n;++t) {
        Row x=rms(hidden[t],"norm");
        double err=0,sum=0;
        for(int j=0;j<2048;++j) {
            double d=x[j]-f.norm.ptr()[(t-1)*2048+j];
            err+=d*d;
            sum+=x[j]*x[j];
        }
        need(sum>0 && isfinite(err) && sqrt(err/sum)<0.002,"CPU draft reference");
        worst=max(worst,sqrt(err/sum));
    }
    fprintf(stderr,"CPU five-layer draft reference positions=%u relative_L2=%.8g\n",n-1,worst);
}
