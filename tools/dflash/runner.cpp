// Native single-stream benchmark. Build command is in README.md.
#include "httplib.h"
#include <nlohmann/json.hpp>
#include <openssl/evp.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
using J = nlohmann::json;
using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;
static void require(bool ok, const std::string& why) { if (!ok) throw std::runtime_error(why); }
static J load(const fs::path& p) { std::ifstream f(p); J j; f >> j; return j; }
static void save(const fs::path& p, const J& j) {
    std::ofstream f(p); f << j.dump(2) << '\n'; require(bool(f), "cannot write " + p.string());
}
static std::string hash(const std::string& bytes) {
    unsigned char digest[EVP_MAX_MD_SIZE]; unsigned n = 0;
    require(EVP_Digest(bytes.data(), bytes.size(), digest, &n, EVP_sha256(), nullptr) == 1, "SHA256 failed");
    std::string s; for (unsigned i=0;i<n;++i) {s += "0123456789abcdef"[digest[i]>>4];s += "0123456789abcdef"[digest[i]&15];} return s;
}
static double ms(Clock::time_point start) { return std::chrono::duration<double,std::milli>(Clock::now()-start).count(); }
static J post(httplib::Client& c, const char* path, const J& body) {
    auto r=c.Post(path,body.dump(),"application/json");
    require(r && r->status==200, std::string(path)+": "+(r?r->body:"transport failure"));
    return J::parse(r->body);
}
static J metrics(httplib::Client& c) {
    auto r=c.Get("/metrics"); require(r && r->status==200,"metrics unavailable");
    J j=J::object(); std::istringstream in(r->body); std::string line;
    while(std::getline(in,line)) {
        if(line.empty()||line[0]=='#')continue;
        std::istringstream row(line);std::string key;double value;
        if(row>>key>>value)j[key]=value;
    } return j;
}
static J memory(const std::string& dir) {
    J j; for(const char* name:{"mem_info_vram_used","mem_info_vram_total"}) {
        std::ifstream f(fs::path(dir)/name);uint64_t n;
        require(bool(f>>n),"VRAM telemetry unavailable");j[name]=n;
    } return j;
}
int main(int argc,char** argv) try {
    require(argc==3,"usage: sustained-runner MANIFEST.json FRESH_OUTPUT_DIRECTORY");
    J job=load(argv[1]);fs::path out=argv[2];require(!fs::exists(out),"output already exists");fs::create_directories(out);
    save(out/"manifest.json",job);
    httplib::Client client(job.at("base_url").get<std::string>());
    client.set_default_headers({{"Authorization","Bearer local"}});
    client.set_connection_timeout(10);client.set_read_timeout(600);client.set_write_timeout(30);
    J prompts=J::array();
    for(const auto& spec:job.at("prompts")) {
        auto render=[&](int repeats) {
            std::string content=spec.at("task");
            content+="\n\nReference material:\n";
            for(int i=0;i<repeats;++i) content+=spec.at("context").get<std::string>()+"\n";
            content+="\n"+spec.at("instruction").get<std::string>();
            return post(client,"/apply-template",{{"messages",J::array({{{"role","user"},{"content",content}}})},
                {"reasoning_effort",job.value("enable_thinking",true)?"medium":"none"},
                {"chat_template_kwargs",{{"enable_thinking",job.value("enable_thinking",true)}}}}).at("prompt").get<std::string>();
        };
        int lo=0,hi=1;const int target=spec.value("prompt_tokens",job.value("prompt_tokens",2048));
        auto count=[&](int repeats) {
            try {
                auto p=render(repeats);
                return int(post(client,"/tokenize",{{"content",p},{"add_special",true}}).at("tokens").size());
            } catch(const std::exception& e) {
                // A growth probe may exceed admission even though the requested target fits.
                if(std::string(e.what()).find("maximum context length")!=std::string::npos)
                    return std::numeric_limits<int>::max();
                throw;
            }
        };
        // Grow from a small prompt: starting the search at 128 context copies can
        // exceed a deliberately bounded server context before reaching the target.
        while(hi<4096) {
            int n=count(hi);
            if(n>target)break;
            lo=hi;hi*=2;
        }
        while(lo<hi) {int mid=(lo+hi+1)/2;
            int n=count(mid);
            if(n<=target)lo=mid;else hi=mid-1;
        }
        auto p=render(lo);auto tokens=post(client,"/tokenize",{{"content",p},{"add_special",true}}).at("tokens");
        require(tokens.size()>=size_t(target-256)&&tokens.size()<=size_t(target),"prompt outside declared size band");
        prompts.push_back({{"id",spec.at("id")},{"category",spec.at("category")},{"prompt",p},{"prompt_sha256",hash(p)},{"prompt_tokens",tokens.size()}});
    }
    save(out/"prompts.json",prompts);
    J summary={{"samples",J::array()},{"target_tps",150},{"passed",false},
        {"interval_note","Client stream arrival rates; bursts crossing a 512-token boundary are kept intact. First interval includes prefill. Not isolated GPU timings."}};
    const int cap=job.value("output_tokens",4096),repeats=job.value("repeats",5);
    require((cap>0||cap==-1)&&repeats>0&&!prompts.empty(),
            "positive output cap or -1 (natural stop), repetitions and prompts required");
    const bool cached=job.value("cache_prompt",false);
    require(!job.value("require_cache_hit",false)||cached,"cache-hit check needs cache_prompt");
    J profiles=job.value("decode_profiles",J::array({{{"name","default"}}}));
    require(!profiles.empty(),"empty decode profile list");
    J warmups=J::array();
    for(int repeat=0;repeat<repeats;++repeat) for(const auto& p:prompts) for(const auto& mode:job.at("sampling")) {
        // Warm this exact prompt immediately before its profile group. All profiles share one
        // resident model and prefix cache; rotate profile order to reduce systematic drift.
        if(job.value("warmup_tokens",128)>0) {
            J warm={{"prompt",p.at("prompt")},{"n_predict",job.value("warmup_tokens",128)},
                {"cache_prompt",cached},{"ignore_eos",true},{"seed",41},
                {"temperature",mode.at("temperature")},{"top_k",mode.at("top_k")},{"top_p",mode.at("top_p")}};
            auto answer=post(client,"/completion",warm);
            warmups.push_back({{"prompt_id",p.at("id")},{"repeat",repeat},{"sampling",mode.at("name")},
                               {"request",warm},{"response",answer}});
            save(out/"warmups.json",warmups);
        }
        for(size_t pi=0;pi<profiles.size();++pi) {
        const auto& profile=profiles[(pi+repeat)%profiles.size()];
        std::string id=p.at("id").get<std::string>()+"-"+mode.at("name").get<std::string>()+"-"+std::to_string(repeat);
        if(job.contains("decode_profiles")) id=profile.at("name").get<std::string>()+"-"+id;
        require(id.find('/')==std::string::npos&&id.find('\\')==std::string::npos,"unsafe profile/sample name");
        J body={{"prompt",p.at("prompt")},{"n_predict",cap},{"stream",true},{"return_tokens",true},
            {"cache_prompt",cached},{"ignore_eos",job.value("ignore_eos",false)},{"seed",job.value("seed",42)+repeat},{"temperature",mode.at("temperature")},
            {"top_k",mode.at("top_k")},{"top_p",mode.at("top_p")}};
        if(profile.contains("draft_ngram_tokens")) body["draft_ngram_tokens"]=profile.at("draft_ngram_tokens");
        J sample={{"id",id},{"category",p.at("category")},{"sampling",mode.at("name")},{"repeat",repeat},
            {"profile",profile.at("name")},{"prompt_sha256",p.at("prompt_sha256")},{"request",body},{"ok",false}};
        J events=J::array(),tokens=J::array(),intervals=J::array(),final;std::string pending,text;
        double first=-1,last_boundary_ms=0;size_t last_boundary_n=0,next_boundary=512;
        auto start=Clock::now();
        try {
            auto before=metrics(client);sample["memory_before"]=memory(job.at("gpu_sysfs"));start=Clock::now();
            auto response=client.Post("/completion",{},body.dump(),"application/json",[&](const char* data,size_t size) {
                pending.append(data,size);size_t end;
                while((end=pending.find('\n'))!=std::string::npos) {
                    auto line=pending.substr(0,end);pending.erase(0,end+1);
                    if(line.rfind("data: ",0)!=0||line=="data: [DONE]"||line=="data: [DONE]\r")continue;
                    auto e=J::parse(line.substr(6));require(!e.contains("error"),e.dump());
                    if(e.value("stop",false)){final=e;continue;}
                    if(!e.contains("tokens"))continue;
                    auto& t=e.at("tokens");if(t.empty())continue;
                    double now=ms(start);if(first<0)first=now;
                    for(auto& token:t)tokens.push_back(token);
                    text+=e.value("content",std::string());
                    events.push_back({{"at_ms",now},{"tokens",t.size()},{"cumulative_tokens",tokens.size()}});
                    if(tokens.size()>=next_boundary) {
                        intervals.push_back({{"from_token",last_boundary_n},{"to_token",tokens.size()},
                            {"elapsed_ms",now-last_boundary_ms},{"tps",1000.0*(tokens.size()-last_boundary_n)/(now-last_boundary_ms)}});
                        last_boundary_n=tokens.size();last_boundary_ms=now;next_boundary=(tokens.size()/512+1)*512;
                    }
                }return true;
            });
            sample["client_total_ms"]=ms(start);sample["client_ttft_ms"]=first;
            require(response&&response->status==200,"completion HTTP failure");
            require(!final.is_null()&&final.contains("timings"),"missing final timings");
            std::string stop=final.at("stop_type");require(stop=="eos"||stop=="word"||stop=="limit","failed stop: "+stop);
            sample["final"]=final;sample["early_stop"]=cap>0&&final.at("timings").at("predicted_n").get<int>()<cap;
            sample["cache_n"]=final.at("timings").value("cache_n",0);
            if(job.value("require_cache_hit",false))
                require(sample["cache_n"].get<int64_t>()>0,"measured request missed prefix cache");
            sample["generation_tps"]=final.at("timings").at("predicted_per_second");
            const double rate=sample["generation_tps"];
            require(std::isfinite(rate)&&rate>0&&!tokens.empty(),"invalid generation rate or missing native token IDs");
            const auto count=final.at("timings").at("predicted_n").get<size_t>();
            require(tokens.size()==count,"streamed token IDs disagree with final committed count");
            auto after=metrics(client);J delta=J::object();
            for(auto it=after.begin();it!=after.end();++it)if(before.contains(it.key()))delta[it.key()]=it.value().get<double>()-before.at(it.key()).get<double>();
            sample["metrics_delta"]=delta;sample["memory_after"]=memory(job.at("gpu_sysfs"));sample["ok"]=true;
        } catch(const std::exception& e) {sample["error"]=e.what();}
        if(tokens.size()>last_boundary_n) {
            double end=events.back().at("at_ms");
            intervals.push_back({{"from_token",last_boundary_n},{"to_token",tokens.size()},
                {"elapsed_ms",end-last_boundary_ms},{"partial",true},
                {"tps",1000.0*(tokens.size()-last_boundary_n)/(end-last_boundary_ms)}});
        }
        sample["events"]=events;sample["tokens"]=tokens;sample["intervals"]=intervals;sample["output_text"]=text;
        sample["output_sha256"]=hash(text);save(out/(id+".json"),sample);
        J brief={{"id",id},{"ok",sample["ok"]},{"category",p.at("category")},{"sampling",mode.at("name")}};
        for(const char* k:{"generation_tps","early_stop","error"})if(sample.contains(k))brief[k]=sample[k];
        summary["samples"].push_back(brief);save(out/"summary.json",summary);std::cout<<brief.dump()<<std::endl;
        require(sample.at("ok").get<bool>(),"benchmark stopped after failed sample; receipt preserved");
    }
        } // decode profiles
    // Acceptance needs five repeats, sustained outputs and an independent soak/quality gate.
    summary["status"]="measurements complete; acceptance requires soak and completed-answer checks";
    save(out/"summary.json",summary);return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
