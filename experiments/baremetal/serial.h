// Opt-in, finite COM1 validation session. No heap, interrupts or firmware calls.
// Each request is one decimal line: length, output limit, EOS, prompt IDs.
#ifdef AIOS_DIRECT
// While a request runs the host may send one ETX byte. Pipelining is invalid.
int aios_cancel(void){
    if(!(read_port(0x3fd)&1))return 0;
    if(read_port(0x3f8)!=3)fail("unexpected input during inference");
    return 1;
}
#endif
#ifdef AIOS_GUEST_TEXT
extern unsigned guest_encode(unsigned*,unsigned);
extern unsigned guest_decode(const unsigned*,unsigned,unsigned char*);
static int text_request;
static void send_text(const unsigned *ids,unsigned count){
    static const char hex[]="0123456789abcdef";
    unsigned char text[64*256];
    unsigned n=guest_decode(ids,count,text);
    if(!n || n>sizeof text)fail("text decode");
    say("AIOS TEXT ");
    for(unsigned i=0;i<n;i++){put(hex[text[i]>>4]);put(hex[text[i]&15]);}
    say("\r\n");
}
#endif
static int read_request(void){
    unsigned *words=(unsigned*)request;
    UINT64 start=ticks();
    unsigned fields=0,value=0,bad=0,digits=0;
    for(unsigned i=0;i<REQUEST_WORDS;i++)words[i]=0;
    for(unsigned bytes=0;bytes<11*(PROMPT_WORDS+3);bytes++){
        unsigned char status;
        do{
#ifdef AIOS_DIRECT
            if(ticks()-start>(bytes?30000000000ULL:1200000000000ULL))return -1;
#else
            if(ticks()-start>30000000000ULL)return -1;
#endif
            status=read_port(0x3fd);
            if(status&0x1e)return -1;
            __asm__ volatile("pause");
        }while(!(status&1));
        unsigned c=read_port(0x3f8);
#ifdef AIOS_DIRECT
        if(!bytes)start=ticks();
        if(!fields && !digits && c==3)continue; // late cancellation
#endif
        if(c>='0' && c<='9'){
            unsigned next=c-'0';
            if(value>(0xffffffffu-next)/10u || digits==10)bad=1;
            value=value*10+next;
            ++digits;
            continue;
        }
        if(c!=' ' && c!='\n' && c!='\r')bad=1;
        if(digits){
            if(fields>=PROMPT_WORDS+3)bad=1;
            else words[fields<3?fields:fields+2]=value;
            fields++;
            digits=value=0;
        }
        if(c=='\n'){
            if(!bad && fields==1 && words[0]==0)return -1;
#ifdef AIOS_GUEST_TEXT
            // The high bit distinguishes byte lengths from the legacy ID count.
            text_request=(words[0]>>31)!=0;
            if(text_request)words[0]&=0x7fffffffu;
#endif
            if(bad || !words[0] || words[0]>PROMPT_WORDS || fields!=words[0]+3 ||
#ifdef AIOS_SEARCH
               (words[1]!=0 && words[2]!=0xffffffffu && words[2]>=SCORE_BYTES/4))return 0;
#else
               (words[2]!=0xffffffffu && words[2]>=SCORE_BYTES/4))return 0;
#endif
#ifdef AIOS_GUEST_TEXT
            if(text_request){
#ifndef AIOS_SEARCH
                if(!words[1])return 0;
#endif
                if(words[0]>64)return 0;
                unsigned used=guest_encode(words+5,words[0]);
                if(!used)return 0;
                for(unsigned j=used;j<words[0];j++)words[5+j]=0;
                words[0]=used;
            }
#endif
            return 1;
        }
    }
    return -1;
}
#ifdef BATCH_STRIDE
// Each complete group consumes four ordinary request lines. Send one
// aggregate IDS line followed by per-lane counts, status and checksums.
static unsigned records[4][REQUEST_WORDS] __attribute__((aligned(16)));
extern void infer_batch(void*,unsigned char*);
static void session(unsigned char *arena){
    for(unsigned i=0;i<32;i++){
        say("AIOS READY\r\n");
        int status=read_request();
        if(status<0)break;
        unsigned *dst=records[i%4],*src=(unsigned*)request;
        for(unsigned j=0;j<REQUEST_WORDS;j++)dst[j]=status?src[j]:0;
        if(i%4!=3)continue;
        void *start=arena+WEIGHT_BYTES;
        UINTN n=DATA_BYTES-WEIGHT_BYTES;
        __asm__ volatile("rep stosb":"+D"(start),"+c"(n):"a"(0):"memory");
        say("AIOS INFER\r\n");
        infer_batch(records,arena);
        say("AIOS IDS");
        for(unsigned lane=0;lane<4;lane++){
            unsigned *r=records[lane];
            if(r[3]>64 || (!r[4] && !r[3]))fail("count");
            for(unsigned j=0;j<r[3];j++){put(' ');number(r[OUTPUT_START+j]);}
        }
        say("\r\n");
        for(unsigned lane=0;lane<4;lane++){
            say("AIOS LANE ");number(lane);put(' ');number(records[lane][3]);
            put(' ');number(records[lane][4]);say("\r\n");
            if(!records[lane][4])report_row(arena+SCORE_OFFSET+lane*BATCH_STRIDE);
        }
    }
}
#else
static void clear_state(unsigned char *arena){
    void *dst=arena+WEIGHT_BYTES;
    UINTN length=DATA_BYTES-WEIGHT_BYTES;
    __asm__ volatile("rep stosb":"+D"(dst),"+c"(length):"a"(0):"memory");
}
#ifdef AIOS_SEARCH
#include "search_service.h"
#endif
static void session(unsigned char *arena){
    for(unsigned i=0;i<32;i++){
        say("AIOS READY\r\n");
        int status=read_request();
        if(status<0)break;
        if(status==0){say("AIOS REJECT framing\r\n");continue;}
        // Reset every writable slot, including the full KV bank, before inference.
#ifdef AIOS_SEARCH
        if(!((unsigned*)request)[1]){solve(arena);continue;}
#endif
        clear_state(arena);
        say("AIOS INFER\r\n");
#ifdef AIOS_DIRECT
        UINT64 start=ticks();
#endif
        infer(request,arena);
#ifdef AIOS_DIRECT
        UINT64 elapsed=ticks()-start;
        say("AIOS TICKS ");number(elapsed>>32);put(' ');number((UINT32)elapsed);say("\r\n");
        if(((unsigned*)request)[4]==5){say("AIOS CANCELLED\r\n");continue;}
#endif
#if defined(AIOS_CONTEXT_BENCH) && defined(AIOS_DIRECT)
        if(!((unsigned*)request)[4]){
            extern UINT64 prediction_clock(void);
            UINT64 first=prediction_clock()-start;
            say("AIOS FIRST ");number(first>>32);put(' ');number((UINT32)first);say("\r\n");
        }
#endif
        unsigned *r=(unsigned*)request;
        if(r[4]){say("AIOS REJECT ");number(r[4]);say("\r\n");continue;}
        if(!r[3] || r[3]>64)fail("count");
        say("AIOS IDS");
        for(unsigned j=0;j<r[3];j++){put(' ');number(r[OUTPUT_START+j]);}
        say("\r\n");
        report_row(arena+SCORE_OFFSET);
#ifdef AIOS_GUEST_TEXT
        if(text_request)send_text(r+OUTPUT_START,r[3]);
#endif
#ifdef AIOS_VERIFY4
        extern void verify_report(unsigned*);
        unsigned v[5];
        verify_report(v);
        say("AIOS VERIFY");
        for(unsigned j=0;j<5;j++){put(' ');number(v[j]);}
        say("\r\n");
#endif
#ifdef AIOS_DECODE_PROBE
        extern void decode_report(unsigned long long*);
        unsigned long long stats[10];
        decode_report(stats);
        say("AIOS PROFILE");
        for(unsigned j=0;j<10;j++){
            char buf[20];
            unsigned used=0;
            do{buf[used++]='0'+stats[j]%10;stats[j]/=10;}while(stats[j]);
            put(' ');
            while(used)put(buf[--used]);
        }
        say("\r\n");
#endif
    }
}
#endif
