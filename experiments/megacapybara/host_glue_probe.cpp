// Original host-glue slice comparator. Upstream MIT notice is in recovered-v1.38/.
#include "host_glue.hpp"
#include "glue_slices.hpp"
#include <sys/mman.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <vector>
using namespace mc_glue;
namespace {
[[noreturn]] void unsupported(){std::fputs("unsupported original glue path\n",stderr);std::abort();}
void require(bool ok,const char* message){if(!ok){std::fprintf(stderr,"glue check failed: %s\n",message);std::abort();}}
struct Call { Op op;std::vector<Word> args;bool operator==(const Call&)const=default; };
struct Recorder { std::vector<Call> calls;template<class...T>void emit(Op op,T...args){calls.push_back({op,{Word(args)...}});} };
Recorder* active;
int configured_splits=1;
std::vector<Request> requests;
template<std::size_t N>struct Raw {
    std::array<unsigned char,N+128> storage;
    Raw(){storage.fill(0xa7);std::memset(data(),0,N);}
    unsigned char* data(){return storage.data()+64;}
    template<class T>void put(std::size_t off,T v){require(off+sizeof(v)<=N,"object put");std::memcpy(data()+off,&v,sizeof(v));}
    template<class T>T get(std::size_t off){T v;require(off+sizeof(v)<=N,"object get");std::memcpy(&v,data()+off,sizeof(v));return v;}
    void guards()const{for(int j=0;j<64;++j)require(storage[j]==0xa7&&storage[N+64+j]==0xa7,"object guards");}
};
Word word(const void*p){return reinterpret_cast<Word>(p);}
Word tag(unsigned offset){return 0x100000000ull+Word(offset)*0x10000;}
void mock_forward(Word a,int b,bool c,bool d,int e){active->emit(Op::forward,a,b,c,d,e);}
int mock_splits(int a,int b,int c){active->emit(Op::splits,a,b,c);return configured_splits;}
void norm_common(Op op,Word a,Word b,Word c,Word d,int e,Word f,int g,Word h,int i,Word j,bool k,int l){active->emit(op,a,b,c,d,e,f,g,h,i,j,k,l);}
#define NORM(NAME,OP) void NAME(Word a,Word b,Word c,Word d,int e,Word f,int g,Word h,int i,Word j,bool k,int l){norm_common(OP,a,b,c,d,e,f,g,h,i,j,k,l);}
NORM(mock_norm,Op::norm) NORM(mock_norm35,Op::norm35)
void mock_head(Word a,Word b,int c,int d,int e){active->emit(Op::head,a,b,c,d,e);}
void mock_argmax(Word a,Word b,int c,int d,Word e){active->emit(Op::argmax,a,b,c,d,e);}
void mock_argmax35(Word a,Word b,int c,int d,Word e){active->emit(Op::argmax35,a,b,c,d,e);}
int mock_copy(Word a,Word b,Word c,int d,Word e){active->emit(Op::copy,a,b,c,d,e);return 0;}
void mock_topk(Word a,Word b,Word c,int d,Word e,Word f,Word g,Word h,int i,Word j,int k,Word l){active->emit(Op::topk,a,b,c,d,e,f,g,h,i,j,k,l);}
void mock_pairs(Word a,Word b,Word c,Word d,Word e,Word f,Word g,Word h,Word i,int j){active->emit(Op::pairs,a,b,c,d,e,f,g,h,i,j);}
void mock_check(int error,const char*){require(error==0,"backend error");}
int mock_event(Word a,Word b){active->emit(Op::event,a,b);return 0;}
int mock_wait(Word a,Word b,unsigned c){active->emit(Op::wait,a,b,c);return 0;}
void mock_context(Word a,int b,int c,int d,bool e,int f){active->emit(Op::context,a,b,c,d,e,f);}
void mock_propose(Word self,const Request* req,int n){
    const unsigned char bypass=*(reinterpret_cast<unsigned char*>(self)+0x38);
    active->emit(Op::propose,self,word(req),n,bypass);
    requests.assign(req,req+n);
}
Word mock_stream(Word self){Word stream;std::memcpy(&stream,reinterpret_cast<void*>(self+0xa28),8);return stream;}
void* new_bytes(std::size_t n){if(n>(1u<<20))unsupported();return ::operator new(n);}
void delete_sized(void*p,std::size_t){::operator delete(p);}
void mock_commit_state(Word self,Word counts){
    require(*(reinterpret_cast<unsigned char*>(self)+0x165)==0,"pending forest cleared before state commit");
    active->emit(Op::commit_state,self,counts);
}
void mock_compact(Word a,int b,int c,int d,Word e,Word f,Word g,int h){active->emit(Op::compact,a,b,c,d,e,f,g,h);}
void mock_compact35(Word a,int b,int c,int d,Word e,Word f,Word g,int h){active->emit(Op::compact35,a,b,c,d,e,f,g,h);}
void mock_history_rows(Word a,int b,Word c,int d,Word e,Word f,Word g){active->emit(Op::history_rows,a,b,c,d,e,f,g);}
void mock_history_one(Word a,int b,int c){active->emit(Op::history_one,a,b,c);}

class Original {
    static constexpr std::size_t size=0x2b85000;
    unsigned char* base;
public:
    Original(){
        base=static_cast<unsigned char*>(mmap(nullptr,size,PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0));require(base!=MAP_FAILED,"mapping");
        struct Hook {Word at;void*fn;};
        const Hook hooks[]={
            {0x2194e0,reinterpret_cast<void*>(&mock_forward)},{0x42def0,reinterpret_cast<void*>(&mock_splits)},
            {0x406510,reinterpret_cast<void*>(&mock_norm)},{0x3705f0,reinterpret_cast<void*>(&mock_norm35)},
            {0x21bbb0,reinterpret_cast<void*>(&mock_head)},{0x404f50,reinterpret_cast<void*>(&mock_argmax)},
            {0x36f030,reinterpret_cast<void*>(&mock_argmax35)},{0x504810,reinterpret_cast<void*>(&mock_copy)},
            {0x4086c0,reinterpret_cast<void*>(&mock_topk)},{0x458dd0,reinterpret_cast<void*>(&mock_pairs)},
            {0x2363d0,reinterpret_cast<void*>(&mock_check)},{0x507200,reinterpret_cast<void*>(&mock_event)},
            {0x507620,reinterpret_cast<void*>(&mock_wait)},{0x236780,reinterpret_cast<void*>(&mock_context)},
            {0x2edd0,reinterpret_cast<void*>(&unsupported)},
            {0x2e2d0,reinterpret_cast<void*>(static_cast<double(*)(double)>(&std::exp))},
            {0x2ec80,reinterpret_cast<void*>(&std::memmove)},
            {0x51a750,reinterpret_cast<void*>(&new_bytes)},{0x518ac0,reinterpret_cast<void*>(&delete_sized)},
            {0x2f2c0,reinterpret_cast<void*>(&std::memcpy)},
            {0x21b800,reinterpret_cast<void*>(&mock_check)},
            {0x402b20,reinterpret_cast<void*>(&mock_compact)},{0x36cc10,reinterpret_cast<void*>(&mock_compact35)}};
        std::map<Word,bool> pages;
        auto add=[&](Word at,Word n,bool executable=true){for(auto p=at&~Word(4095);p<at+n;p+=4096){
            require(!pages.count(p)||pages[p]==executable,"code/data page conflict");pages[p]=executable;}};
        for(auto&s:mc_glue_original::slices)add(s.address,s.size,s.executable);
        for(auto&h:hooks)add(h.at,12);
        for(auto at:mc_glue_original::trap_addresses)add(at,12);
        for(auto [p,_]:pages){require(!mprotect(base+p,4096,PROT_READ|PROT_WRITE),"write map");std::memset(base+p,0xcc,4096);}
        auto hook=[&](Word at,void*fn){const unsigned char stub[]={0x48,0xb8,0,0,0,0,0,0,0,0,0xff,0xe0};std::memcpy(base+at,stub,12);std::memcpy(base+at+2,&fn,8);};
        for(auto at:mc_glue_original::trap_addresses)hook(at,reinterpret_cast<void*>(&unsupported));
        for(auto&h:hooks)hook(h.at,h.fn);
        for(auto&s:mc_glue_original::slices)std::memcpy(base+s.address,s.bytes,s.size);
        for(auto [p,code]:pages)require(!mprotect(base+p,4096,PROT_READ|(code?PROT_EXEC:0)),"final map protection");
        unchanged();
    }
    ~Original(){munmap(base,size);}
    template<class F>F at(Word offset)const{return reinterpret_cast<F>(base+offset);}
    Word address(Word offset)const{return word(base+offset);}
    void unchanged()const{for(auto&s:mc_glue_original::slices)require(!std::memcmp(base+s.address,s.bytes,s.size),"original instructions unchanged");}
};

void compare(const Recorder&a,const Recorder&b){
    if(a.calls!=b.calls){
        std::fprintf(stderr,"trace mismatch: original %zu reconstructed %zu\n",a.calls.size(),b.calls.size());
        const auto n=std::min(a.calls.size(),b.calls.size());
        for(std::size_t i=0;i<n;++i)if(a.calls[i]!=b.calls[i]){
            std::fprintf(stderr,"at %zu op %d/%d\n",i,int(a.calls[i].op),int(b.calls[i].op));
            for(auto w:a.calls[i].args)std::fprintf(stderr,"%zx ",w);
            std::fputc('\n',stderr);
            for(auto w:b.calls[i].args)std::fprintf(stderr,"%zx ",w);
            std::fputc('\n',stderr);break;
        }
        unsupported();
    }
}
struct Fixture {
    Raw<0xc00> decoder;Raw<0x340> drafter;Raw<0x300> decoder_vtable;Raw<0x100> draft_vtable;
    std::array<int,5> taps{};std::array<unsigned char,256*360> staging{};
    Fixture(Original& o,bool fast=true){
        decoder.put(0,word(decoder_vtable.data()));drafter.put(0,word(draft_vtable.data()));
        decoder_vtable.put(0x170,fast?o.address(mc_glue_original::stream_address):word(reinterpret_cast<void*>(&mock_stream)));
        draft_vtable.put(0x58,word(reinterpret_cast<void*>(&mock_propose)));
        draft_vtable.put(0x38,word(reinterpret_cast<void*>(&mock_history_rows)));
        draft_vtable.put(0x28,word(reinterpret_cast<void*>(&mock_history_one)));
        decoder_vtable.put(0x188,word(reinterpret_cast<void*>(&mock_commit_state)));
        drafter.put(0x18,word(decoder.data()));decoder.put(0xa28,tag(1));drafter.put(0x20,tag(2));
        drafter.put(0x260,tag(3));drafter.put(0x268,tag(4));drafter.put(0x270,tag(5));
        decoder.put(0x7f8,tag(6));decoder.put(0x800,word(taps.data()));decoder.put(0x808,word(taps.data()+5));
        drafter.put(0x1f0,tag(7));drafter.put(0x1f8,word(staging.data()));
    }
    DraftBuffers buffers(){return {word(drafter.data()),decoder.get<Word>(0xa28),drafter.get<Word>(0x20),drafter.get<Word>(0x270),
        drafter.get<Word>(0x260),drafter.get<Word>(0x268),tag(20),tag(21),tag(22),tag(23),tag(24),tag(25),tag(26),tag(27),tag(28),tag(29),tag(30)};}
    void guards(){decoder.guards();drafter.guards();decoder_vtable.guards();draft_vtable.guards();}
};

int verification_tests(Original&o){
    int cases=0;
    for(int hidden:{2048,5120})for(int splits:{1,4})for(bool candidates:{false,true})for(bool tree:{false,true})for(int rows:{1,8,16,120})for(int stride:{0,8,-8,-16}){
        Raw<0xc00> raw;VerifyBuffers v{};v.self=word(raw.data());
        auto ptr=[&](std::size_t off,Word&field){field=tag(off);raw.put(off,field);};
        ptr(0xa28,v.stream);ptr(0x920,v.residual);ptr(0x940,v.norm_weight);ptr(0x950,v.quant);ptr(0x958,v.quant_scale);ptr(0x948,v.logits);
        ptr(0x830,v.argmax_device);ptr(0x838,v.argmax_host);ptr(0x570,v.tree_prefix_device);ptr(0x578,v.tree_prefix_host);
        ptr(0x558,v.tree_pair_device);ptr(0x580,v.tree_pair_host);ptr(0x560,v.tree_ids_device);ptr(0x588,v.tree_ids_host);
        ptr(0xa58,v.penalty_host);ptr(0xa60,v.penalty_device);ptr(0xa68,v.seen);ptr(0x898,v.max_score);
        ptr(0x880,v.scores_device);ptr(0x888,v.ids_device);ptr(0x890,v.candidates_host);ptr(0xa38,v.row_map);
        v.hidden=hidden;v.vocabulary=248320;v.weight_rows=5120;v.weight_cols=248320;v.split_limit=4096;v.norm_mode=2;v.capacity=120;v.seen_stride=0x123400;
        raw.put(0x24,hidden);raw.put(0x2c,v.vocabulary);raw.put(0x8c8,v.weight_rows);raw.put(0x8c4,v.weight_cols);
        raw.put(0xa8,v.split_limit);raw.put(0x974,v.norm_mode);raw.put(0xa4,v.capacity);raw.put(0xd8,v.seen_stride);raw.put(0x568,int(tree));
        const auto before=raw.storage;Recorder original,edited;active=&original;configured_splits=splits;
        o.at<void(*)(void*,int,int,bool,int)>(mc_glue_original::enqueue_verify_address)(raw.data(),3,stride,candidates,rows);
        enqueue_verify(edited,v,3,stride,candidates,rows,tree,splits);compare(original,edited);
        require(raw.storage==before,"verification object immutable");raw.guards();++cases;
    }
    return cases;
}

int tree_tests(Original&o){
    int cases=0;
    for(bool fast:{false,true})for(int sequences:{1,3,15}){
        Fixture f(o,fast);auto d=f.buffers();
        for(auto [off,value]:std::initializer_list<std::pair<Word,Word>>{{0x180,d.scores},{0x1c8,d.ids},{0x170,d.features},{0xc8,d.previous_book},
            {0xd0,d.candidate_book},{0x60,d.token_map},{0x1e0,d.table},{0x258,d.lattice},{0x230,d.host_lattice},{0x228,d.host_ids},{0x250,d.device_ids}})f.drafter.put(off,value);
        std::array<Request,15> req{};for(int i=0;i<sequences;++i){req[i].slot=i;req[i].anchor=100+i;}
        Recorder original,edited;active=&original;const auto before=f.drafter.storage;
        o.at<void(*)(void*,const Request*,int)>(mc_glue_original::tree_scores_address)(f.drafter.data(),req.data(),sequences);
        require(requests.size()==std::size_t(sequences),"proposal count");require(!std::memcmp(requests.data(),req.data(),sequences*sizeof(Request)),"proposal carrier");
        tree_scores(edited,d,word(req.data()),sequences);compare(original,edited);
        require(f.drafter.storage==before,"tree flag restored");f.guards();++cases;
    }
    return cases;
}

int context_tests(Original&o){
    int cases=0;
    for(bool fast:{false,true})for(int rows:{65,120,512})for(unsigned counter:{0u,255u,256u,0xffffffffu}){
        Fixture f(o,fast);f.drafter.put(0x200,counter);
        Recorder original,edited;active=&original;
        o.at<void(*)(void*,int,int,int,int)>(mc_glue_original::context_update_address)(f.drafter.data(),rows,3,0,7);
        auto expected_counter=counter;
        ContextUpdate plan{word(f.drafter.data()),tag(1),tag(2),tag(3),tag(5),tag(7),word(f.staging.data()),&expected_counter};
        context_update_direct(edited,plan,rows,3,0,7);compare(original,edited);
        require(f.drafter.get<unsigned>(0x200)==expected_counter,"staging counter wrap");f.guards();++cases;
    }
    return cases;
}

int snapshot_tests(Original&o){
    int cases=0;
    for(bool fast:{false,true})for(bool restore:{false,true})for(int slot:{0,2,14})for(int count:{0,1,4}){
        Fixture f(o,fast);std::array<Raw<0x100>,4> layers;std::vector<LayerContext> views;
        for(int i=0;i<count;++i){layers[i].put(0xf0,tag(100+i*2));layers[i].put(0xf8,tag(101+i*2));views.push_back({tag(100+i*2),tag(101+i*2)});}
        // Raw includes guards; native layer stride must be exactly256, so stage compact carriers.
        std::array<unsigned char,4*256> packed{};
        for(int i=0;i<count;++i)std::memcpy(packed.data()+i*256,layers[i].data(),256);
        f.drafter.put(0xd8,word(packed.data()));f.drafter.put(0xe0,word(packed.data()+count*256));f.drafter.put(0x30,slot);
        Recorder original,edited;active=&original;const auto before=f.drafter.storage;
        auto address=restore?mc_glue_original::restore_context_address:mc_glue_original::save_context_address;
        o.at<void(*)(void*,Word)>(address)(f.drafter.data(),tag(500));
        snapshot_context(edited,f.buffers(),views,slot,tag(500),restore);compare(original,edited);
        require(f.drafter.storage==before,"snapshot object unchanged");f.guards();++cases;
    }
    return cases;
}

int request_tests(Original&o){
    int cases=0;
    for(int slot:{0,14})for(int anchor:{0,248319})for(int position:{0,131071})for(float divisor:{0.f,.7f,1.3f}){
        Fixture f(o);f.drafter.put(0x30,slot);Recorder record;active=&record;
        constexpr std::uint64_t key=0xf3a29e8bd17c6054ull;
        o.at<void(*)(void*,int,int,float,std::uint64_t,float)>(mc_glue_original::propose_async_address)(f.drafter.data(),anchor,position,divisor,key,.95f);
        const Request expected{slot,anchor,position,divisor,.95f,0,key,0};
        require(requests.size()==1&&!std::memcmp(requests.data(),&expected,sizeof(expected)),"request ABI exactly recovered");f.guards();++cases;
    }
    return cases;
}
int children_tests(Original&o){
    struct Capture {Word unused;const float**lattice;double*factor;std::vector<ForestKids>*kids;std::vector<Frontier>*heap;};
    std::mt19937 rng(381167);int cases=0;
    for(int family=0;family<4;++family)for(double factor:{0.,.3,1.,1.7})for(double reach:{0.,.125,1.})for(bool reserve:{false,true}){
        std::array<float,7*16*16> lattice{};
        for(auto&v:lattice)v=family==0?0.f:family==1?-100.f:float(int(rng()%129)-64)/16;
        if(family==1)for(int r=0;r<7*16;++r)lattice[r*16+5]=100.f;
        if(family==3)for(int r=0;r<7*16;++r)for(int c=0;c<16;++c)lattice[r*16+c]=float(c/3);
        const float*data=lattice.data();std::vector<ForestKids> original(16),edited(16);
        std::vector<Frontier> a,b;if(reserve){a.reserve(16);b.reserve(16);}
        Capture capture{0,&data,&factor,&original,&a};
        for(int node=0;node<8;++node){
            const int depth=node%7,previous=node%16;
            o.at<void(*)(const Capture*,int,int,int,double)>(mc_glue_original::make_children_address)(&capture,node,depth,previous,reach);
            make_children(std::span<const float,16>(data+(depth*16+previous)*16,16),factor,reach,node,depth,edited[node],b);
            require(original[node].order==edited[node].order,"native child order");
            require(original[node].mass==edited[node].mass,"native child probability and reach mass");
            require(original[node].depth==edited[node].depth,"native child depth");
            require(a.size()==b.size()&&!std::memcmp(a.data(),b.data(),a.size()*sizeof(Frontier)),"native frontier heap");
            ++cases;
        }
    }
    return cases;
}
int commit_tests(Original&o){
    int cases=0;
    // Exact native CSWTCH.1314 contents at0x650bc0, multiplied by32.
    constexpr int row_bytes[]={512,128,192,192,256};
    for(int hidden:{2048,5120})for(int format:{0,1,2,3,4,5})for(int sequences:{1,3,15})for(bool taps:{false,true})for(int shape:{0,1,2})for(unsigned counter:{0u,3u,4u,0xffffffffu}){
        Fixture f(o);Raw<0xc88> table;std::array<int,960> staging;staging.fill(-771);
        std::array<int,15> accepted{},offsets{};std::array<std::array<int,16>,15> paths;
        std::array<const int*,15> pointers{};
        for(int s=0;s<sequences;++s){
            const int count=shape==0?1:3+s%3;accepted[s]=count;offsets[s]=s*8;paths[s].fill(-778);paths[s][0]=0;
            for(int j=1;j<count;++j)paths[s][j]=j+(shape==2);
            pointers[s]=paths[s].data();f.decoder.put(0x110+s*4,8);f.decoder.put(0x168+s*64,-1);
            for(int node=1;node<8;++node)f.decoder.put(0x168+s*64+node*4,shape==2&&node<=2?0:node-1);
            table.put(0xa68+s*4,offsets[s]);
        }
        f.decoder.put(0x530,counter);f.decoder.put(0x528,word(staging.data()));
        f.decoder.put(0x108,sequences);f.decoder.put(0x165,(unsigned char)1);f.decoder.put(0xe8,word(table.data()));
        f.decoder.put(0x24,hidden);f.decoder.put(0x7f8,taps?tag(900):Word(0));
        f.decoder.put(0xa38,tag(910));f.decoder.put(0x550,4);f.decoder.put(0x34,2);f.decoder.put(0xa0,8192);f.decoder.put(0xc8,Word(0x100000));
        f.decoder.put(0x998,format);f.decoder.put(0x99c,4);
        f.decoder.put(0x988,tag(920));f.decoder.put(0x990,tag(921));
        f.decoder.put(0x9a8,tag(922));f.decoder.put(0x9b0,tag(923));f.decoder.put(0x9b8,tag(924));f.decoder.put(0x9c0,tag(925));
        Recorder original,edited;active=&original;std::function<void()> callback=[](){active->emit(Op::history);};
        o.at<void(*)(void*,const int*const*,const int*,const std::function<void()>&)>(mc_glue_original::commit_forest_address)(f.decoder.data(),pointers.data(),accepted.data(),callback);
        auto actual_staging=staging;const auto actual_counter=f.decoder.get<unsigned>(0x530);
        staging.fill(-771);unsigned pending_counter=counter;unsigned char pending=1;
        ForestCommit plan{word(f.decoder.data()),tag(910),tag(1),taps?tag(900):Word(0),Word(5*hidden*4),Word(0x100000),8,8192,hidden==2048,&pending_counter,staging,&pending};
        std::vector<KvPlane> planes;
        if(format==0)planes={{tag(920),512},{tag(921),512}};
        else planes={{tag(922),format<5?row_bytes[format]:192},{tag(923),8},{tag(924),row_bytes[4]},{tag(925),8}};
        commit_forest(edited,plan,std::span<const int*const>(pointers.data(),sequences),std::span<const int>(accepted.data(),sequences),std::span<const int>(offsets.data(),sequences),planes);
        compare(original,edited);require(staging==actual_staging&&pending_counter==actual_counter&&!pending,"selected path carrier and pending flag");
        f.guards();table.guards();++cases;
    }
    return cases;
}
int history_tests(Original&o){
    int cases=0;
    for(int sequences:{1,3,15})for(int longest:{1,8,16}){
        Fixture f(o);Raw<0x4200> engine;engine.put(0x4128,word(f.drafter.data()));
        Word offsets=tag(601),slots=tag(602),positions=tag(603),histories=tag(604);
        std::array<Word,7> capture{word(engine.data()),word(&sequences),word(&offsets),word(&longest),word(&slots),word(&positions),word(&histories)};
        Word any=word(capture.data());Recorder original,edited;active=&original;
        o.at<void(*)(const Word*)>(mc_glue_original::history_rows_address)(&any);
        commit_history_rows(edited,word(f.drafter.data()),sequences,offsets,longest,slots,positions,histories);compare(original,edited);
        f.guards();engine.guards();++cases;
    }
    for(int count:{1,8,16})for(int pos:{0,131071}){
        Fixture f(o);Raw<0x4200> engine;Raw<0xc00> conversation;engine.put(0x4128,word(f.drafter.data()));conversation.put(0xb9c,pos);
        std::array<Word,3> capture{word(engine.data()),word(&count),word(conversation.data())};Word any=word(capture.data());
        Recorder original,edited;active=&original;o.at<void(*)(const Word*)>(mc_glue_original::history_one_address)(&any);
        commit_history_one(edited,word(f.drafter.data()),count,pos);compare(original,edited);f.guards();engine.guards();conversation.guards();++cases;
    }
    return cases;
}
} // namespace
int main(){
    Original original;
    const int verify=verification_tests(original),tree=tree_tests(original),context=context_tests(original),snapshot=snapshot_tests(original),request=request_tests(original),children=children_tests(original),commit=commit_tests(original),history=history_tests(original);
    original.unchanged();std::ifstream maps("/proc/self/maps");std::string text((std::istreambuf_iterator<char>(maps)),{});
    for(auto name:{"libcuda.so","libamdhip64.so","libnvcuda.so"})require(text.find(name)==std::string::npos,"GPU runtime not loaded");
    std::printf("{\"passed\":true,\"verification_traces\":%d,\"tree_score_traces\":%d,\"context_update_traces\":%d,\"snapshot_traces\":%d,\"request_carriers\":%d,\"forest_child_rows\":%d,\"forest_commit_traces\":%d,\"history_commit_callbacks\":%d,\"original_bytes_unchanged\":true,\"backend_execution\":\"recording only\"}\n",verify,tree,context,snapshot,request,children,commit,history);
}
