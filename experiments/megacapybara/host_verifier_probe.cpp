// MegaCapybara 1.38 CPU slice comparator; MIT upstream license is in recovered-v1.38/.
// Original verifier bodies are unchanged. Only listed runtime support is substituted.
#include "host_slices.hpp"
#include <sys/mman.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <new>
#include <random>
#include <stdexcept>
#include <vector>

#if !defined(__linux__) || !defined(__x86_64__)
#error This bounded original-byte comparator requires Linux x86-64 SysV.
#endif

namespace {
void require(bool ok, const char* message) { if (!ok) throw std::runtime_error(message); }
[[noreturn]] void unsupported() { std::fputs("unsupported original-host path\n", stderr); std::abort(); }
void* new_bytes(std::size_t n) { if (n > (1u<<24)) unsupported(); return ::operator new(n); }
void delete_sized(void* p, std::size_t) { ::operator delete(p); }

class Original {
    static constexpr std::size_t size = 0x648000;
    unsigned char* base;
public:
    Original() {
        base = static_cast<unsigned char*>(mmap(nullptr, size, PROT_NONE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0));
        require(base != MAP_FAILED, "mmap");
        std::map<std::size_t,bool> pages;
        auto add = [&](std::size_t at, std::size_t n, bool code) {
            require(at+n <= size, "slice range");
            for (auto p=at&~std::size_t(4095); p<at+n; p+=4096) {
                if (pages.count(p)) require(pages[p]==code, "code/data page conflict");
                pages[p]=code;
            }
        };
        struct Support {std::size_t address; void* function;};
        const Support support[] = {
            {0x2e1c0,reinterpret_cast<void*>(&std::memset)},
            {0x2e2d0,reinterpret_cast<void*>(static_cast<double(*)(double)>(&std::exp))},
            {0x2ec80,reinterpret_cast<void*>(&std::memmove)},
            {0x2f2c0,reinterpret_cast<void*>(&std::memcpy)},
            {0x2edd0,reinterpret_cast<void*>(&unsupported)},
            {0x518ac0,reinterpret_cast<void*>(&delete_sized)},
            {0x51a750,reinterpret_cast<void*>(&new_bytes)},
            {0x8f0e7,reinterpret_cast<void*>(&unsupported)},
            {0x5942f0,reinterpret_cast<void*>(&unsupported)},
            {0x5948b0,reinterpret_cast<void*>(&unsupported)},
            {0x594870,reinterpret_cast<void*>(&unsupported)}};
        for (const auto& s: mc_host::slices) add(s.address,s.size,s.executable);
        for (const auto& s: support) add(s.address,12,true);
        for (const auto& [p,code]: pages) {
            require(!mprotect(base+p,4096,PROT_READ|PROT_WRITE), "writable slice page");
            std::memset(base+p,code?0xcc:0,4096);
        }
        for (const auto& s: mc_host::slices) std::memcpy(base+s.address,s.bytes,s.size);
        for (const auto& s: support) {
            // movabs rax, local_runtime_function; jmp rax. No verifier instruction changes.
            const unsigned char stub[] = {0x48,0xb8,0,0,0,0,0,0,0,0,0xff,0xe0};
            std::memcpy(base+s.address,stub,sizeof(stub));
            std::memcpy(base+s.address+2,&s.function,8);
        }
        for (const auto& [p,code]: pages)
            require(!mprotect(base+p,4096,PROT_READ|(code?PROT_EXEC:0)), "final slice protection");
        unchanged();
    }
    ~Original() { munmap(base,size); }
    Original(const Original&)=delete;
    template<class F> F at(std::size_t address) const { return reinterpret_cast<F>(base+address); }
    void unchanged() const {
        for (const auto& s: mc_host::slices)
            require(!std::memcmp(base+s.address,s.bytes,s.size), "original slice bytes changed");
    }
};

// Audited x86-64 object view for these methods only, NOT a recovered engine class.
// The constructor copies 40 parameter bytes and initializes exactly these regions.
struct Params {
    float temperature=1, top_p=1;
    int top_k=0;
    float min_p=0;
    std::uint64_t opaque_10=0, seed=1, opaque_20=0;
};
struct Wire {
    Params params;
    std::mt19937_64 rng;
    std::vector<double> scratch;
    std::vector<std::vector<double>> blocks;
};
static_assert(sizeof(Params)==40 && offsetof(Params,seed)==0x18);
static_assert(sizeof(std::mt19937_64)==2504);
static_assert(offsetof(Wire,rng)==0x28 && offsetof(Wire,scratch)==0x9f0);
static_assert(offsetof(Wire,blocks)==0xa08 && sizeof(Wire)==0xa20);
static_assert(sizeof(std::vector<double>)==24);
struct Guarded {
    std::array<std::uint64_t,8> before;
    Wire wire;
    std::array<std::uint64_t,8> after;
    Guarded() { before.fill(0x92de3c761b4af805); after=before; }
    void check() const {
        for (auto v:before) require(v==0x92de3c761b4af805,"object underflow");
        require(after==before,"object overflow");
    }
};
using Constructor=void(*)(Wire*,const Params*);
using Distribution=int(*)(Wire*,const float*,int,std::vector<double>*);
using Draw=int(*)(Wire*,const float*,const int*,int);
using Speculative=int(*)(Wire*,const float*,const int*,int,int,const float*,const int*,int);
using Block=int(*)(Wire*,const float*const*,const int*const*,const int*,int,const int*,const float*,const int*,int,int*);
using Rrs=int(*)(Wire*,const float*,const int*,int,const int*,int,const double*,const int*,int,int*,int);

double uniform_word(std::uint64_t word) {
    const double value = word>>63 ? double((word>>1)|(word&1))*2.0 : double(word);
    const double u=value*0x1p-64;
    return u>=1 ? 0x1.fffffffffffffp-1 : u;
}
struct Random {
    std::mt19937_64 state;
    int draws=0;
    explicit Random(std::uint64_t seed):state(seed) {}
    double operator()() { ++draws; return uniform_word(state()); }
};

// Independent source reconstruction of the observed valid, ordered target domain.
std::vector<double> weights(const std::vector<float>& logits, const Params& p) {
    int n=int(logits.size());
    if (p.top_k>0) n=std::min(n,p.top_k);
    const double first=double(float(logits[0]/p.temperature));
    std::vector<double> prob(n);
    double sum=0;
    for(int i=0;i<n;++i) { prob[i]=std::exp(double(float(logits[i]/p.temperature))-first); sum+=prob[i]; }
    for(auto& v:prob) v/=sum;
    int keep=n;
    if(p.top_p<1) {
        sum=0;keep=0;
        do { sum+=prob[keep++]; } while(keep<n && sum<double(p.top_p));
    }
    if(p.min_p>0) {
        const double cut=prob[0]*double(p.min_p);
        int i=0;while(i<keep && prob[i]>=cut) ++i;
        keep=std::max(1,i);
    }
    prob.resize(keep);
    return prob;
}
std::vector<double> distribution(const std::vector<float>& logits,const Params& p) {
    if(p.temperature<=0) return {1.0};
    auto prob=weights(logits,p);
    double sum=0;for(auto v:prob) sum+=v;
    for(auto& v:prob) v/=sum;
    return prob;
}
int draw(const std::vector<float>& logits,const std::vector<int>& ids,const Params& p,Random& random) {
    if(p.temperature<=0) return ids[0];
    auto prob=weights(logits,p);
    double sum=0;for(auto v:prob) sum+=v;
    double cut=random()*sum;
    for(std::size_t j=0;j<prob.size();++j) { cut-=prob[j]; if(cut<=0) return ids[j]; }
    return ids[prob.size()-1];
}
double lookup(const std::vector<int>& ids,const std::vector<double>& p,int token) {
    for(std::size_t j=0;j<p.size();++j) if(ids[j]==token) return p[j];
    return 0;
}
double qlookup(const std::vector<int>& ids,const std::vector<float>& q,int token) {
    for(std::size_t j=0;j<q.size();++j) if(ids[j]==token) return double(q[j]);
    return 0;
}
struct Fixture {
    std::vector<std::vector<float>> logits, q;
    std::vector<std::vector<int>> ids, qi;
    std::vector<int> path;
};
struct Decision {int accepted, bonus;};
int speculative_reference(const Fixture& f,const Params& p,Random& random) {
    auto prob=distribution(f.logits[0],p);
    const double q=qlookup(f.qi[0],f.q[0],f.path[0]);
    const double px=lookup(f.ids[0],prob,f.path[0]);
    if(q>0 && px>random()*q) return f.path[0];
    double sum=0;
    for(std::size_t j=0;j<prob.size();++j) {
        prob[j]=std::max(0.0,prob[j]-qlookup(f.qi[0],f.q[0],f.ids[0][j]));
        sum+=prob[j];
    }
    if(!(sum>0)) return draw(f.logits[0],f.ids[0],p,random);
    double cut=random()*sum;int last=f.ids[0][0];
    for(std::size_t j=0;j<prob.size();++j) if(prob[j]>0) {
        last=f.ids[0][j];cut-=prob[j];if(cut<=0) break;
    }
    return last;
}
Decision block_reference(const Fixture& f,const Params& p,Random& random) {
    const int steps=int(f.path.size());
    std::vector<std::vector<double>> prob;
    for(const auto& logits:f.logits) prob.push_back(distribution(logits,p));
    std::vector<double> a(steps+1);a[0]=1;
    int selected=0;
    for(int i=1;i<=steps;++i) {
        const double q=qlookup(f.qi[i-1],f.q[i-1],f.path[i-1]);
        if(!(q>0)) break;
        a[i]=std::min(1.0,(a[i-1]*lookup(f.ids[i-1],prob[i-1],f.path[i-1]))/q);
        if(!(a[i]>0)) break;
        double rho=a[i];
        if(i<steps) {
            double mass=0;
            for(std::size_t j=0;j<prob[i].size();++j)
                mass+=std::max(0.0,a[i]*prob[i][j]-qlookup(f.qi[i],f.q[i],f.ids[i][j]));
            const double denominator=(mass+1.0)-a[i];
            rho=denominator>0 ? mass/denominator : 0;
        }
        if(rho>random()) selected=i;
    }
    if(selected==steps) return {selected,draw(f.logits[steps],f.ids[steps],p,random)};
    std::vector<double> residual;
    double sum=0;
    for(std::size_t j=0;j<prob[selected].size();++j) {
        const double mass=std::max(0.0,a[selected]*prob[selected][j]-
                                  qlookup(f.qi[selected],f.q[selected],f.ids[selected][j]));
        residual.push_back(mass);sum+=mass;
    }
    if(!(sum>0)) return {selected,draw(f.logits[selected],f.ids[selected],p,random)};
    double cut=random()*sum;int bonus=-1;
    for(std::size_t j=0;j<residual.size();++j) if(residual[j]>0) {
        bonus=f.ids[selected][j];cut-=residual[j];if(cut<=0) break;
    }
    return {selected,bonus};
}

struct RrsDecision {int index, bonus;std::vector<double> remaining;};
RrsDecision rrs_reference(const std::vector<float>& logits,const std::vector<int>& ids,
                          const std::vector<int>& children,std::vector<double> q,
                          const std::vector<int>& qi,int forced,const Params& p,Random& random) {
    auto target=distribution(logits,p);
    if(forced>=0) {
        const double mass=lookup(ids,target,forced);
        if(mass>0) {
            if(mass>random())return {-2,-991,target};
            for(std::size_t j=0;j<target.size();++j)if(ids[j]==forced)target[j]=0;
            for(auto& v:target)v/=(1.0-mass);
        }
    }
    for(std::size_t i=0;i<children.size();++i) {
        const int child=children[i];const double px=lookup(ids,target,child);
        const double qx=lookup(qi,q,child);
        if(qx>0 && px>random()*qx)return {int(i),-991,target};
        std::vector<double> residual(target.size());double sum=0;
        for(std::size_t j=0;j<target.size();++j) {
            residual[j]=std::max(0.0,target[j]-lookup(qi,q,ids[j]));sum+=residual[j];
        }
        if(!(sum>0))break;
        for(std::size_t j=0;j<target.size();++j)target[j]=residual[j]/sum;
        double qsum=0;
        for(std::size_t j=0;j<q.size();++j) {
            if(qi[j]==child)q[j]=0;
            qsum+=q[j];
        }
        if(!(qsum>0))break;
        for(auto& v:q)v/=qsum;
    }
    double cut=random();int bonus=ids[0];
    for(std::size_t j=0;j<target.size();++j) {
        cut-=target[j];
        if(cut<=0&&target[j]>0){bonus=ids[j];return {-1,bonus,target};}
    }
    for(std::size_t j=target.size();j>0;--j)if(target[j-1]>0){bonus=ids[j-1];break;}
    return {-1,bonus,target};
}

Fixture fixture(int steps,int kind,int width,std::mt19937_64& gen) {
    Fixture f;
    for(int i=0;i<=steps;++i) {
        std::vector<float> logits(width);
        std::vector<int> ids(width);
        for(int j=0;j<width;++j) { ids[j]=j;logits[j]=float(int(gen()%1000))/127.0f; }
        std::sort(logits.begin(),logits.end(),std::greater<float>());
        if(kind==0) for(auto& v:logits) v=0;
        if(kind==1) { for(auto& v:logits) v=-INFINITY;logits[0]=0; }
        if(kind==2) for(auto& token:ids) token+=width;
        if(kind==5) std::reverse(ids.begin(),ids.end());
        f.logits.push_back(logits);f.ids.push_back(ids);
        if(i==steps) continue;
        std::vector<float> q(width);std::vector<int> qi(width);
        float sum=0;
        for(int j=0;j<width;++j) { qi[j]=j;q[j]=kind==3 ? float(1+gen()%31) : 1.0f;sum+=q[j]; }
        for(auto& v:q) v/=sum;
        if(kind==4) { for(auto& v:q) v=0;q[0]=1; }
        if(kind==6) for(auto& token:qi) token+=width;
        if(kind==7 && width>1) { q[0]=0;float total=0;for(auto v:q) total+=v;for(auto& v:q) v/=total; }
        f.q.push_back(q);f.qi.push_back(qi);
        f.path.push_back(kind==1||kind==4||kind==6||kind==7?0:int(gen()%width));
    }
    return f;
}

[[maybe_unused]] int run() {
    Original original;
    const auto ctor=original.at<Constructor>(mc_host::constructor_address);
    const auto dist=original.at<Distribution>(mc_host::distribution_address);
    const auto block=original.at<Block>(mc_host::block_verify_address);
    const auto speculative=original.at<Speculative>(mc_host::speculative_address);
    const auto rrs=original.at<Rrs>(mc_host::rrs_address);
    const auto old_draw=original.at<Draw>(mc_host::sample_top_address);
    std::size_t constructor_checks=0,distribution_checks=0,draw_checks=0,block_checks=0;
    std::size_t compared_rng_states=0,multi_token=0,speculative_checks=0;
    std::array<std::size_t,9> accepted_hist{};
    std::mt19937_64 fixtures(0x4d43313338);
    for(std::uint64_t seed: {1ULL,42ULL,0x8000000000000001ULL,0xffffffffffffffffULL}) {
        Guarded g;Params p;p.seed=seed;ctor(&g.wire,&p);
        std::mt19937_64 expected(seed);
        require(g.wire.rng==expected,"constructor MT state");
        require(!std::memcmp(&g.wire.params,&p,sizeof(p)),"constructor params");
        g.check();++constructor_checks;
    }
    for(int iteration=0;iteration<3000;++iteration) {
        Params p;p.seed=1+fixtures();
        p.temperature=std::array<float,5>{0,0.7f,1,1.3f,2}[iteration%5];
        p.top_p=std::array<float,4>{1,0.95f,0.5f,0.05f}[(iteration/5)%4];
        p.top_k=std::array<int,4>{0,1,7,16}[(iteration/20)%4];
        p.min_p=std::array<float,3>{0,0.1f,0.6f}[(iteration/80)%3];
        auto f=fixture(1,iteration%6,16,fixtures);
        Guarded g;ctor(&g.wire,&p);
        std::vector<double> actual;
        const int count=dist(&g.wire,f.logits[0].data(),16,&actual);
        const auto expected=distribution(f.logits[0],p);
        require(count==int(expected.size()) && actual.size()==expected.size(),"distribution count");
        for(std::size_t j=0;j<expected.size();++j)
            require(actual[j]==expected[j],"distribution probability");
        g.check();++distribution_checks;
        Random random(p.seed);
        const int token=old_draw(&g.wire,f.logits[0].data(),f.ids[0].data(),16);
        require(token==draw(f.logits[0],f.ids[0],p,random),"ordinary draw");
        if(!(g.wire.rng==random.state)) {
            std::fprintf(stderr,"ordinary RNG iteration=%d temp=%g p=%g k=%d minp=%g draws=%d\n",
                         iteration,p.temperature,p.top_p,p.top_k,p.min_p,random.draws);
            return 1;
        }
        g.check();++draw_checks;++compared_rng_states;
        // Continue the same stream after ordinary draw, rather than resetting a
        // seed for every verifier call. This also checks branch-dependent draws.
        const int verified=speculative(&g.wire,f.logits[0].data(),f.ids[0].data(),16,
                                      f.path[0],f.q[0].data(),f.qi[0].data(),16);
        require(verified==speculative_reference(f,p,random),"single-position verifier token");
        require(g.wire.rng==random.state,"single-position verifier RNG consumption");
        g.check();++speculative_checks;++compared_rng_states;
    }
    // Reuse original object storage across changing row/plane sizes to exercise
    // nested-vector growth/shrink and MT refresh beyond one 312-word window.
    Guarded g;Params p;p.seed=619;ctor(&g.wire,&p);Random random(p.seed);
    constexpr int block_cases=9*8*4*4*4*3*3;
    for(int iteration=0;iteration<block_cases;++iteration) {
        const int steps=iteration%9,kind=(iteration/9)%8;
        const int width=std::array<int,4>{1,4,16,64}[(iteration/72)%4];
        p.temperature=std::array<float,4>{0.7f,1,1.3f,2}[(iteration/288)%4];
        p.top_p=std::array<float,4>{1,0.95f,0.5f,0.05f}[(iteration/1152)%4];
        p.top_k=std::array<int,3>{0,7,20}[(iteration/4608)%3];
        p.min_p=std::array<float,3>{0,0.1f,0.6f}[(iteration/13824)%3];
        g.wire.params=p;
        auto f=fixture(steps,kind,width,fixtures);
        const auto original_fixture=f;
        std::vector<const float*> logits;
        std::vector<const int*> ids;
        std::vector<int> counts(steps+1,width),qi;
        std::vector<float> q;
        for(int i=0;i<=steps;++i) { logits.push_back(f.logits[i].data());ids.push_back(f.ids[i].data()); }
        for(int i=0;i<steps;++i) {
            q.insert(q.end(),f.q[i].begin(),f.q[i].end());
            qi.insert(qi.end(),f.qi[i].begin(),f.qi[i].end());
        }
        int bonus=-991;
        const int accepted=block(&g.wire,logits.data(),ids.data(),counts.data(),steps,
                                 f.path.data(),q.data(),qi.data(),width,&bonus);
        const auto expected=block_reference(f,p,random);
        if(accepted!=expected.accepted || bonus!=expected.bonus || !(g.wire.rng==random.state)) {
            std::fprintf(stderr,"block mismatch iteration=%d steps=%d width=%d actual=%d/%d expected=%d/%d rng=%d\n",
                         iteration,steps,width,accepted,bonus,expected.accepted,expected.bonus,
                         int(g.wire.rng==random.state));
            return 1;
        }
        require(f.ids==original_fixture.ids && f.qi==original_fixture.qi && f.path==original_fixture.path &&
                f.logits==original_fixture.logits && f.q==original_fixture.q,"input mutation");
        // Fixture selections are diagnostic, not serving-yield or speed evidence.
        if(accepted>1) ++multi_token;
        require(accepted>=0 && accepted<=steps,"block return bounds");
        ++accepted_hist[accepted];g.check();++block_checks;++compared_rng_states;
    }
    // Completed two-token draws from a known autoregressive law. When the first
    // block commits only a bonus, finish the second token using its actual prefix.
    // This evaluates emitted tokens, not a length-biased pool of accepted rows.
    const auto target = [](int prefix) {
        if(prefix<0) return std::pair{std::vector<float>{float(std::log(.8)),float(std::log(.2))},std::vector<int>{1,0}};
        if(prefix==0) return std::pair{std::vector<float>{float(std::log(.7)),float(std::log(.3))},std::vector<int>{0,1}};
        return std::pair{std::vector<float>{float(std::log(.9)),float(std::log(.1))},std::vector<int>{1,0}};
    };
    std::array<std::size_t,4> completed{};
    constexpr int law_cases=100000;
    p=Params{};p.seed=77123;g.wire.params=p;g.wire.rng.seed(p.seed);random=Random(p.seed);
    for(int iteration=0;iteration<law_cases;++iteration) {
        Fixture f;
        f.path={int(fixtures()%2),int(fixtures()%2)};
        for(int i=0;i<3;++i) {
            const auto row=target(i==0?-1:f.path[i-1]);
            f.logits.push_back(row.first);f.ids.push_back(row.second);
        }
        f.q={{.5f,.5f},{.5f,.5f}};f.qi={{0,1},{0,1}};
        const float* logits[]={f.logits[0].data(),f.logits[1].data(),f.logits[2].data()};
        const int* ids[]={f.ids[0].data(),f.ids[1].data(),f.ids[2].data()};
        const int counts[]={2,2,2}, qi[]={0,1,0,1};const float q[]={.5f,.5f,.5f,.5f};
        int bonus=-1;
        const int accepted=block(&g.wire,logits,ids,counts,2,f.path.data(),q,qi,2,&bonus);
        const auto expected=block_reference(f,p,random);
        require(accepted==expected.accepted && bonus==expected.bonus && g.wire.rng==random.state,
                "completed-law original/reference parity");
        const int first=accepted>0?f.path[0]:bonus;
        int second=accepted>1?f.path[1]:bonus;
        if(accepted==0) {
            const auto row=target(first);
            second=old_draw(&g.wire,row.first.data(),row.second.data(),2);
            require(second==draw(row.first,row.second,p,random) && g.wire.rng==random.state,
                    "completed-law continuation parity");
        }
        require(first>=0 && first<2 && second>=0 && second<2,"completed-law token range");
        ++completed[2*first+second];++compared_rng_states;
    }
    const auto first_row=target(-1);const auto first_p=distribution(first_row.first,p);
    double max_z=0;
    for(int first=0;first<2;++first) for(int second=0;second<2;++second) {
        const auto row=target(first);const auto prob=distribution(row.first,p);
        const double want=lookup(first_row.second,first_p,first)*lookup(row.second,prob,second);
        const double z=std::abs(double(completed[2*first+second])/law_cases-want)/
                       std::sqrt(want*(1-want)/law_cases);
        max_z=std::max(max_z,z);require(z<7,"completed two-token law");
    }
    std::size_t rrs_checks=0;std::array<std::size_t,3> rrs_hist{};
    p=Params{};p.seed=823991;g.wire.params=p;g.wire.rng.seed(p.seed);random=Random(p.seed);
    for(int iteration=0;iteration<20000;++iteration) {
        const int width=std::array<int,3>{4,16,64}[iteration%3];
        auto f=fixture(1,(iteration/3)%8,width,fixtures);
        std::vector<double> q(width);for(int j=0;j<width;++j)q[j]=f.q[0][j];
        std::vector<int> children=f.qi[0];std::shuffle(children.begin(),children.end(),fixtures);
        children.resize((iteration/24)%std::min(width+1,9));
        const int forced=(iteration/216)%3==0?f.ids[0][iteration%width]:-1;
        p.temperature=std::array<float,4>{0.7f,1,1.3f,2}[(iteration/648)%4];
        p.top_p=std::array<float,3>{1,0.95f,0.5f}[(iteration/2592)%3];
        p.min_p=std::array<float,2>{0,0.1f}[(iteration/7776)%2];
        g.wire.params=p;int bonus=-991;
        const auto q_before=q;
        const int index=rrs(&g.wire,f.logits[0].data(),f.ids[0].data(),width,
                            children.data(),int(children.size()),q.data(),f.qi[0].data(),width,&bonus,forced);
        const auto expected=rrs_reference(f.logits[0],f.ids[0],children,q,f.qi[0],forced,p,random);
        if(index!=expected.index||bonus!=expected.bonus||!(g.wire.rng==random.state)||g.wire.scratch!=expected.remaining) {
            std::fprintf(stderr,"RRS mismatch iteration=%d width=%d forced=%d actual=%d/%d expected=%d/%d rng=%d probabilities=%d\n",
                         iteration,width,forced,index,bonus,expected.index,expected.bonus,
                         int(g.wire.rng==random.state),int(g.wire.scratch==expected.remaining));
            return 1;
        }
        require(q==q_before,"RRS proposal mutation");g.check();++rrs_checks;++compared_rng_states;
        ++rrs_hist[index==-2?0:index<0?2:1];
    }
    constexpr int rrs_law_cases=100000;
    std::array<std::size_t,16> rrs_pairs{};
    const auto forest_target=[](int prefix) {
        std::vector<float> logits(4);std::vector<int> ids(4);
        const int shift=prefix<0?0:prefix;
        for(int j=0;j<4;++j){ids[j]=(3-j+shift)%4;logits[j]=float(std::log(double(4-j)/10));}
        return std::pair{logits,ids};
    };
    p=Params{};p.seed=194285;g.wire.params=p;g.wire.rng.seed(p.seed);random=Random(p.seed);
    for(int iteration=0;iteration<rrs_law_cases;++iteration) {
        int prefix=-1,first=-1;
        for(int depth=0;depth<2;++depth) {
            const auto row=forest_target(prefix);
            std::vector<int> qi={0,1,2,3},children=qi;
            const std::vector<double> q(4,.25);
            // Uniform Q: a shuffled prefix is a proposal without replacement.
            std::shuffle(children.begin(),children.end(),fixtures);children.resize(iteration%3);
            const int forced=(iteration/3)%2==0?0:-1;
            int bonus=-991;
            const int index=rrs(&g.wire,row.first.data(),row.second.data(),4,children.data(),
                int(children.size()),q.data(),qi.data(),4,&bonus,forced);
            const auto expected=rrs_reference(row.first,row.second,children,q,qi,forced,p,random);
            require(index==expected.index&&bonus==expected.bonus&&g.wire.rng==random.state,
                    "RRS completed-law original/reference parity");
            prefix=index==-2?forced:index==-1?bonus:children[index];
            require(prefix>=0&&prefix<4,"RRS completed-law token");
            if(depth==0)first=prefix;
            ++compared_rng_states;
        }
        ++rrs_pairs[4*first+prefix];
    }
    double rrs_max_z=0;
    const auto root_row=forest_target(-1);const auto root_p=distribution(root_row.first,p);
    for(int first=0;first<4;++first)for(int second=0;second<4;++second) {
        const auto row=forest_target(first);const auto prob=distribution(row.first,p);
        const double want=lookup(root_row.second,root_p,first)*lookup(row.second,prob,second);
        const double z=std::abs(double(rrs_pairs[4*first+second])/rrs_law_cases-want)/
            std::sqrt(want*(1-want)/rrs_law_cases);
        rrs_max_z=std::max(rrs_max_z,z);require(z<7,"RRS completed autoregressive law");
    }
    g.check();original.unchanged();
    std::printf("{\"passed\":true,\"original_bodies_called\":[\"constructor_nonzero_seed\",\"distribution\",\"draw\",\"sample_top\",\"speculative\",\"block_verify\",\"rrs\",\"mt_refresh\"],"
                "\"constructor_cases\":%zu,\"distribution_cases\":%zu,\"draw_cases\":%zu,\"block_cases\":%zu,"
                "\"speculative_cases\":%zu,\"exact_rng_state_checks\":%zu,\"multi_token_blocks\":%zu,\"accept_histogram\":[",
                constructor_checks,distribution_checks,draw_checks,block_checks,speculative_checks,compared_rng_states,multi_token);
    for(std::size_t i=0;i<accepted_hist.size();++i) std::printf("%s%zu",i?",":"",accepted_hist[i]);
    std::printf("],\"completed_law_cases\":%d,\"completed_pair_counts\":[%zu,%zu,%zu,%zu],\"completed_law_max_z\":%.8g,"
                "\"rrs_cases\":%zu,\"rrs_forced_child_bonus_counts\":[%zu,%zu,%zu],"
                "\"rrs_completed_law_cases\":%d,\"rrs_completed_law_max_z\":%.8g,"
                "\"original_bytes_unchanged\":true,\"cuda_loaded\":false,\"engine_started\":false}\n",
                law_cases,completed[0],completed[1],completed[2],completed[3],max_z,
                rrs_checks,rrs_hist[0],rrs_hist[1],rrs_hist[2],rrs_law_cases,rrs_max_z);
    return 0;
}
}
#ifdef MC_HOST_LIBRARY
namespace {
std::uint64_t temper(std::uint64_t x) {
    x^=(x>>29)&0x5555555555555555ULL;
    x^=(x<<17)&0x71d67fffeda60000ULL;
    x^=(x<<37)&0xfff7eee000000000ULL;
    return x^(x>>43);
}
std::uint64_t undo(std::uint64_t y,int shift,std::uint64_t mask,bool left) {
    auto x=y;
    for(int i=0;i<64;i+=shift)x=y^((left?x<<shift:x>>shift)&mask);
    return x;
}
std::uint64_t untemper(std::uint64_t word) {
    auto x=undo(word,43,~0ULL,false);
    x=undo(x,37,0xfff7eee000000000ULL,true);
    x=undo(x,17,0x71d67fffeda60000ULL,true);
    x=undo(x,29,0x5555555555555555ULL,false);
    require(temper(x)==word,"MT inverse temper");return x;
}
}
// Bounded original RRS comparator with explicit tempered random words. Supplying
// words isolates conditional decisions; it makes no claim about request seeding.
extern "C" int mc_original_rrs(const float* logits,const int* ids,int n,
    const int* children,int child_count,const double* q,const int* qi,int q_count,
    const std::uint64_t* words,int word_count,int forced,int* index,int* bonus,
    int* consumed,double* remaining) {
    if(!logits||!ids||!index||!bonus||!consumed||!remaining||!words||n<1||n>128||
       child_count<0||child_count>16||q_count<0||q_count>16||word_count<child_count+2||word_count>312)
        return -1;
    try {
        static Original original;
        Guarded g;g.wire.params=Params{};
        struct MtView {std::uint64_t state[312],index;};
        static_assert(sizeof(MtView)==sizeof(g.wire.rng));
        MtView mt{};
        for(int i=0;i<word_count;++i)mt.state[i]=untemper(words[i]);
        std::memcpy(&g.wire.rng,&mt,sizeof(mt));
        auto rrs=original.at<Rrs>(mc_host::rrs_address);
        *index=rrs(&g.wire,logits,ids,n,children,child_count,q,qi,q_count,bonus,forced);
        std::memcpy(&mt,&g.wire.rng,sizeof(mt));*consumed=int(mt.index);
        require(*consumed<=word_count,"original RRS consumed an unsupplied word");
        std::copy(g.wire.scratch.begin(),g.wire.scratch.end(),remaining);
        g.check();original.unchanged();return 0;
    } catch(const std::exception&) {return -2;}
}
#else
int main() {
    try { return run(); }
    catch(const std::exception& e) { std::fprintf(stderr,"%s\n",e.what());return 1; }
}
#endif
