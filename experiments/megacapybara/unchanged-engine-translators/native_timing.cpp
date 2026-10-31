// Native process + HTTP timing harness. No Python launch loop or arithmetic.
#include <nlohmann/json.hpp>
#include "httplib.h"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <thread>
#include <csignal>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/wait.h>
#include <unistd.h>
#include <openssl/sha.h>
using J=nlohmann::json;
namespace fs=std::filesystem;
using Clock=std::chrono::steady_clock;
static volatile sig_atomic_t interrupted=0;
static void signal_handler(int) {interrupted=1;}
static J load(const fs::path& p) {std::ifstream f(p);J j;f>>j;return j;}
static void save(const fs::path& p,const J& j) {std::ofstream(p)<<j.dump(2)<<'\n';}
static std::string read(const fs::path& p) {std::ifstream f(p);return {std::istreambuf_iterator<char>(f),{}};}
static double elapsed(Clock::time_point t) {return std::chrono::duration<double>(Clock::now()-t).count();}
static void require(bool yes,const char* message) {if(!yes)throw std::runtime_error(message);}
static std::string sha(const fs::path& path) {
    std::ifstream file(path,std::ios::binary);require(bool(file),"Hash input missing");
    SHA256_CTX ctx;SHA256_Init(&ctx);char buffer[1024*1024];
    while(file){file.read(buffer,sizeof(buffer));SHA256_Update(&ctx,buffer,file.gcount());}
    unsigned char bytes[32];SHA256_Final(bytes,&ctx);const char* hex="0123456789abcdef";std::string result;
    for(auto b:bytes){result+=hex[b>>4];result+=hex[b&15];}return result;
}
static bool owned_listener(pid_t pid,int port) {
    // Reject any listening socket on the port that is not owned by our child.
    std::string inode;bool found=false;
    for(auto& fd:fs::directory_iterator("/proc/"+std::to_string(pid)+"/fd")) {
        std::error_code ec;auto s=fs::read_symlink(fd.path(),ec).string();
        if(s.rfind("socket:[",0)==0) inode+=s.substr(8,s.size()-9)+" ";
    }
    std::istringstream tcp(read("/proc/net/tcp"));std::string line;std::getline(tcp,line);
    while(std::getline(tcp,line)) {
        std::istringstream row(line);std::string ix,local,remote,state,tx,tr,retr,uid,timeout,ino;
        row>>ix>>local>>remote>>state>>tx>>tr>>retr>>uid>>timeout>>ino;
        if(state=="0A" && std::stoi(local.substr(local.find(':')+1),nullptr,16)==port) {
            require(inode.find(ino+" ")!=std::string::npos,"Foreign listener on requested port");found=true;
        }
    }
    return found;
}
int main(int argc,char** argv) {
    if(argc<2||argc>3){std::cerr<<"usage: native_timing MANIFEST.json [FRESH_OUTPUT_DIRECTORY]\n";return 2;}
    auto job=load(argv[1]);if(argc==3)job["out"]=fs::absolute(argv[2]).string();
    fs::path out=job.at("out").get<std::string>();
    // An output override must relocate diagnostic destinations too.
    job["environment"]["MC_TENSOR_SENTINEL"]=(fs::absolute(out)/"observer-enabled").string();
    job["environment"]["MC_TENSOR_OUTPUT_DIR"]=(fs::absolute(out)/"tensor").string();
    job["environment"]["ZLUDA_LOG_DIR"]=(fs::absolute(out)/"zluda-log").string();
    require(!fs::exists(out),"Output directory already exists");fs::create_directories(out);
    auto start=Clock::now();J result={{"passed",false},{"manifest",job},{"requests",J::array()}};
    pid_t child=-1;int lock=-1;bool reaped=false;
    std::signal(SIGINT,signal_handler);std::signal(SIGTERM,signal_handler);
    auto stop=[&] {
        if(child>0&&!reaped) {
            kill(-child,SIGTERM);
            for(int i=0;i<100;++i) {
                int status;auto r=waitpid(child,&status,WNOHANG);
                if(r==child){result["child_wait_status"]=status;reaped=true;break;}
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            if(!reaped){kill(-child,SIGKILL);int status;waitpid(child,&status,0);result["forced_kill"]=true;reaped=true;}
        }
    };
    auto verify=[&] {
        require(sha(job.at("engine").get<std::string>())==job.at("prepared").at("engine_sha256").get<std::string>(),"Original engine hash changed");
        require(sha(job.at("settings").get<std::string>())==job.at("prepared").at("settings_sha256").get<std::string>(),"Original settings hash changed");
        for(auto& [p,h]:job.at("source_hashes").items())require(sha(p)==h.get<std::string>(),"Pinned native artifact changed");
    };
    try {
        verify();
        lock=open("/tmp/radiance-gpu-experiments.lock",O_CREAT|O_RDWR|O_CLOEXEC,0600);
        require(lock>=0&&!flock(lock,LOCK_EX|LOCK_NB),"GPU lock occupied");
        int port=job.at("port");
        require(!owned_listener(getpid(),port),"Port occupied");
        auto executable=out/"megacapybara";
        fs::copy_file(job.at("engine").get<std::string>(),executable);
        fs::copy_file(job.at("settings").get<std::string>(),out/"settings.json");
        require(sha(executable)==job.at("prepared").at("engine_sha256").get<std::string>(),"Isolated engine hash mismatch");
        auto command=job.at("command").get<std::vector<std::string>>();command[0]=fs::absolute(executable).string();
        std::vector<char*> args;for(auto& s:command)args.push_back(s.data());args.push_back(nullptr);
        std::ofstream(out/"stdout.log").close();std::ofstream(out/"stderr.log").close();
        auto abspath=fs::absolute(out);child=fork();require(child>=0,"fork failed");
        if(!child) {
            if(setpgid(0,0)||chdir(abspath.c_str()))_exit(126);
            int o=open("stdout.log",O_CREAT|O_WRONLY,0600),e=open("stderr.log",O_CREAT|O_WRONLY,0600);
            if(o<0||e<0)_exit(126);
            dup2(o,1);dup2(e,2);close(o);close(e);
            std::vector<std::string> stale;
            for(char** p=environ;*p;++p) {
                std::string key(*p);key=key.substr(0,key.find('='));
                if(key.rfind("MC_",0)==0||key.rfind("MEGACAPYBARA_",0)==0||key.rfind("LD_",0)==0)stale.push_back(key);
            }
            for(auto& key:stale)unsetenv(key.c_str());
            for(auto& [k,v]:job.at("environment").items())setenv(k.c_str(),v.get<std::string>().c_str(),1);
            for(auto& k:job.value("unset_environment",std::vector<std::string>{}))unsetenv(k.c_str());
            execv(args[0],args.data());_exit(127);
        }
        setpgid(child,child);result["pid"]=child;save(out/"receipt.json",result);
        httplib::Client client("127.0.0.1",port);client.set_connection_timeout(1);client.set_read_timeout(900);client.set_write_timeout(5);
        auto healthy=[&] {
            require(!interrupted,"Interrupted");
            int status;if(waitpid(child,&status,WNOHANG)==child){reaped=true;result["child_wait_status"]=status;throw std::runtime_error("Child exited");}
            require(fs::file_size(out/"stderr.log")+fs::file_size(out/"stdout.log")<256ull*1024*1024,"Diagnostic log size limit");
            auto log=read(out/"stderr.log")+read(out/"stdout.log");
            for(auto s:{"[MC_LAUNCH_ERROR]","rejected=unsupported_contract","GPU step failed","non-finite logits","nonfinite=1"})
                require(log.find(s)==std::string::npos,"Runtime correctness failure in log");
            std::istringstream mem(read("/proc/meminfo"));std::string k;long long n;while(mem>>k>>n){std::string unit;std::getline(mem,unit);if(k=="MemAvailable:")require(n>4*1024*1024,"Host RAM floor");}
        };
        J models;
        while(true) {
            healthy();require(elapsed(start)<job.value("startup_timeout",1800),"Startup timeout");
            if(owned_listener(child,port)) {
                auto r=client.Get("/v1/models");if(r&&r->status==200){models=J::parse(r->body);break;}
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }
        result["startup_seconds"]=elapsed(start);save(out/"models.json",models);
        save(out/"loaded-native-libraries.json",{{"maps",read("/proc/"+std::to_string(child)+"/maps")}});
        std::cout<<"Ready after "<<result["startup_seconds"]<<" seconds: "<<out<<std::endl;
        for(auto fixture:job.at("fixtures")) {
            auto name=fixture.at("name").get<std::string>();auto body=fixture.at("body");
            body["model"]=models.at("data").at(0).at("id");save(out/(name+"-request.json"),body);
            healthy();require(owned_listener(child,port),"Child listener missing");
            auto b=client.Get("/stats");require(b&&b->status==200,"Stats failed");save(out/(name+"-stats-before.json"),J::parse(b->body));
            auto t=Clock::now();auto response=client.Post("/v1/chat/completions",body.dump(),"application/json");double seconds=elapsed(t);
            require(response&&response->status==200,"HTTP generation failed");auto r=J::parse(response->body);save(out/(name+"-response.json"),r);
            auto choice=r.at("choices").at(0);auto content=choice.at("message").value("content",std::string());
            require(choice.at("finish_reason")==fixture.value("finish_reason",std::string("stop")),"Unexpected finish reason");
            if(name=="hello")require(content=="HELLO","HELLO mismatch");
            if(name=="json")require(J::parse(content)==J{{"answer",42}},"JSON42 mismatch");
            auto s=client.Get("/stats");require(s&&s->status==200,"Stats failed");auto stats=J::parse(s->body);save(out/(name+"-stats-after.json"),stats);
            result["requests"].push_back({{"name",name},{"seconds",seconds},{"usage",r.at("usage")},{"stats",stats}});
            healthy();save(out/"receipt.json",result);std::cout<<name<<": "<<seconds<<" seconds"<<std::endl;
        }
        healthy();stop();result["passed"]=!result.value("forced_kill",false);
    } catch(const std::exception& e) {result["error"]=e.what();std::cerr<<e.what()<<std::endl;stop();}
    result["elapsed_seconds"]=elapsed(start);
    // Include late teardown errors in the verdict.
    auto logs=read(out/"stdout.log")+read(out/"stderr.log");
    for(auto s:{"[MC_LAUNCH_ERROR]","rejected=unsupported_contract","GPU step failed","non-finite logits"})
        if(logs.find(s)!=std::string::npos){result["passed"]=false;result["late_error"]=s;}
    try {
        verify();result["pinned_artifacts_unchanged"]=true;
        require(sha(out/"megacapybara")==job.at("prepared").at("engine_sha256").get<std::string>(),"Isolated engine changed");
    }catch(const std::exception& e){result["passed"]=false;result["hash_error"]=e.what();}
    save(out/"receipt.json",result);if(lock>=0)close(lock);return result["passed"].get<bool>()?0:1;
}
