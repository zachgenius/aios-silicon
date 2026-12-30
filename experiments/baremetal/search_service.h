// One bounded search per frame. Rollback replays the selected prefix from
// clean state. Neither the active branch nor a score row survives a request.
#include "search.h"

struct search_state {
    unsigned prompt,goal,nodes,evaluations,rollbacks,path[PLAN_DEPTH];
};
enum verdict { NO_WITNESS, FOUND, LIMITED, STOPPED, INVALID };

// infer has already checked finiteness. Compare IEEE-754 values using general
// registers in the firmware code. Equal scores keep declaration order.
static unsigned rank_key(unsigned bits){
    if(!(bits<<1))bits=0;
    return bits>>31 ? ~bits : bits^0x80000000u;
}

static enum verdict visit(struct search_state *s,unsigned depth,unsigned char *arena){
    if(depth==PLAN_DEPTH)return verified(s->path,s->goal)?FOUND:NO_WITNESS;
    if(s->nodes==PLAN_LIMIT)return LIMITED;
    unsigned *r=(unsigned*)request;
    r[0]=s->prompt+depth;r[1]=1;r[2]=~0u;r[3]=r[4]=0;
    for(unsigned i=0;i<depth;i++)r[5+s->prompt+i]=plan_tokens[s->path[i]];
    clear_state(arena);
    s->evaluations++;
    infer(request,arena);
    if(r[4])return r[4]==5?STOPPED:INVALID;
    const unsigned *scores=(const unsigned*)(arena+SCORE_OFFSET);
    unsigned order[PLAN_WIDTH];
    for(unsigned i=0;i<PLAN_WIDTH;i++){
        unsigned j=i;
        while(j && rank_key(scores[plan_tokens[order[j-1]]])<rank_key(scores[plan_tokens[i]])){
            order[j]=order[j-1];
            --j;
        }
        order[j]=i;
    }
    for(unsigned i=0;i<PLAN_WIDTH;i++){
        if(s->nodes==PLAN_LIMIT)return LIMITED;
        if(aios_cancel())return STOPPED;
        s->nodes++;
        s->path[depth]=order[i];
        enum verdict result=visit(s,depth+1,arena);
        if(result!=NO_WITNESS)return result;
        s->rollbacks++;
    }
    return NO_WITNESS;
}

static void solve(unsigned char *arena){
    unsigned *r=(unsigned*)request;
    if(r[0]+PLAN_DEPTH-1>PLAN_CONTEXT){say("AIOS REJECT 1\r\n");return;}
    struct search_state s={.prompt=r[0],.goal=r[2]};
    enum verdict result=visit(&s,0,arena);
    if(result==INVALID){say("AIOS REJECT search\r\n");return;}
    say("AIOS SEARCH ");
    say(result==FOUND?"verified":result==LIMITED?"limit":result==STOPPED?"cancelled":"unsat");
    put(' ');number(s.nodes);put(' ');number(s.evaluations);put(' ');number(s.rollbacks);
    if(result==FOUND)for(unsigned i=0;i<PLAN_DEPTH;i++){put(' ');number(plan_tokens[s.path[i]]);}
    say("\r\n");
#ifdef AIOS_GUEST_TEXT
    if(text_request && result==FOUND){
        unsigned ids[PLAN_DEPTH];
        for(unsigned i=0;i<PLAN_DEPTH;i++)ids[i]=plan_tokens[s.path[i]];
        send_text(ids,PLAN_DEPTH);
    }
#endif
}
