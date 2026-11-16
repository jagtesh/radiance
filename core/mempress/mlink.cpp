/* mlink.cpp -- the control socket's reader and requests; see mlink.h. */
#include "mempress/mlink.h"

#include "manager_protocol.h"
#include "rad_internal.h"

#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <thread>

namespace rad::mp {

struct ManagerLink::Impl {
    int fd = RAD_MANAGER_FD_CONTROL;
    pid_t parent = 0;
    std::mutex mu;
    std::condition_variable cv;
    bool dead = false;
    uint64_t next_id = 1;
    struct Answer {
        bool done = false;
        std::vector<int> fds;
        int64_t chunk_bytes = 0;
    };
    std::map<uint64_t, Answer> pending;
    std::map<std::string, std::string> keyed;   /* request(): key -> its answer line, "" while waiting */
    std::vector<std::function<int64_t(const std::string&)>> reclaim;
    /* PRESSURE: the last level the manager said for each tier, and who wants to hear it. */
    std::map<std::string, std::string> pressure;
    std::function<void(const std::string&, const std::string&)> on_pressure;
    std::mutex send_mu;

    bool send_line(const std::string& l) {
        std::lock_guard<std::mutex> lk(send_mu);
        size_t off = 0;
        while (off < l.size()) {
            const ssize_t n = ::send(fd, l.data() + off, l.size() - off, MSG_NOSIGNAL);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return false;
            off += (size_t)n;
        }
        return true;
    }

    void die() {
        std::lock_guard<std::mutex> lk(mu);
        dead = true;
        cv.notify_all();
    }

    void run() {
        std::string buf;
        std::deque<int> fds;   /* descriptors arrive with the line that names them, in order */
        for (;;) {
            char data[512];
            alignas(struct cmsghdr) char ctl[CMSG_SPACE(sizeof(int) * RAD_MANAGER_MAX_CHUNKS)];
            struct iovec iov { data, sizeof data };
            struct msghdr m {};
            m.msg_iov = &iov;
            m.msg_iovlen = 1;
            m.msg_control = ctl;
            m.msg_controllen = sizeof ctl;
            const ssize_t n = ::recvmsg(fd, &m, MSG_CMSG_CLOEXEC);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) {
                for (int f : fds) ::close(f);
                die();
                return;
            }
            for (struct cmsghdr* c = CMSG_FIRSTHDR(&m); c; c = CMSG_NXTHDR(&m, c))
                if (c->cmsg_level == SOL_SOCKET && c->cmsg_type == SCM_RIGHTS) {
                    const size_t k = (c->cmsg_len - CMSG_LEN(0)) / sizeof(int);
                    const int* got = (const int*)CMSG_DATA(c);
                    for (size_t q = 0; q < k; ++q) fds.push_back(got[q]);
                }
            buf.append(data, (size_t)n);
            for (size_t nl; (nl = buf.find('\n')) != std::string::npos;) {
                const std::string line = buf.substr(0, nl);
                buf.erase(0, nl + 1);
                char word[16] = {};
                unsigned long long id = 0;
                long long a = 0, b = 0;
                char purpose[32] = {};
                if (std::sscanf(line.c_str(), "%15s %llu %lld %lld", word, &id, &a, &b) == 4 &&
                    !std::strcmp(word, RAD_MANAGER_ALIVE)) {
                    std::vector<int> mine;
                    for (long long k = 0; k < a && !fds.empty(); ++k) {
                        mine.push_back(fds.front());
                        fds.pop_front();
                    }
                    std::unique_lock<std::mutex> lk(mu);
                    auto it = pending.find(id);
                    if (it == pending.end() || (long long)mine.size() != a) {
                        lk.unlock();
                        for (int f : mine) ::close(f);   /* the asker gave up, or a torn answer */
                        continue;
                    }
                    it->second.fds = std::move(mine);
                    it->second.chunk_bytes = b;
                    it->second.done = true;
                    cv.notify_all();
                } else if (std::sscanf(line.c_str(), "%15s %llu %31s", word, &id, purpose) == 3 &&
                           !std::strcmp(word, RAD_MANAGER_RECLAIM)) {
                    std::vector<std::function<int64_t(const std::string&)>> fs;
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        fs = reclaim;
                    }
                    int64_t freed = 0;
                    for (const auto& f : fs) freed += f(purpose);
                    (void)send_line(fmt("%s %llu %lld\n", RAD_MANAGER_RECLAIMED, id, (long long)freed));
                } else if (char tier[32] = {}, level[32] = {};
                           std::sscanf(line.c_str(), "%15s %31s %31s", word, tier, level) == 3 &&
                           !std::strcmp(word, RAD_MANAGER_PRESSURE)) {
                    std::function<void(const std::string&, const std::string&)> f;
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        pressure[tier] = level;
                        f = on_pressure;
                    }
                    if (f) f(tier, level);
                } else if (std::sscanf(line.c_str(), "%15s", word) == 1 &&
                           (!std::strcmp(word, RAD_MANAGER_GRANT) || !std::strcmp(word, RAD_MANAGER_REFUSE))) {
                    const size_t a1 = line.find(' ');
                    const size_t a2 = a1 == std::string::npos ? std::string::npos : line.find(' ', a1 + 1);
                    const std::string key = a1 == std::string::npos ? "" : line.substr(a1 + 1, a2 == std::string::npos ? std::string::npos : a2 - a1 - 1);
                    std::lock_guard<std::mutex> lk(mu);
                    auto it = keyed.find(key);
                    if (it != keyed.end()) {
                        it->second = line;
                        cv.notify_all();
                    }
                } else {
                    RAD_WARN("manager link: a line this build does not read: '%s'", line.c_str());
                }
            }
        }
    }
};

ManagerLink* ManagerLink::get() {
    static std::once_flag once;
    static ManagerLink* link = nullptr;
    std::call_once(once, [] {
        struct stat st {};
        if (::fstat(RAD_MANAGER_FD_CONTROL, &st) != 0 || !S_ISSOCK(st.st_mode)) return;
        auto* impl = new Impl();
        impl->parent = ::getppid();
        link = new ManagerLink(impl);
        std::thread([impl] { impl->run(); }).detach();
    });
    return link;
}

bool ManagerLink::alive() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return !impl_->dead && ::getppid() == impl_->parent;
}

std::string ManagerLink::request(const std::string& line, const std::string& key, int64_t timeout_ms) {
    if (!alive()) return "";
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->keyed[key] = "";
    }
    std::string got;
    if (impl_->send_line(line)) {
        std::unique_lock<std::mutex> lk(impl_->mu);
        impl_->cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&] { return impl_->dead || !impl_->keyed[key].empty(); });
        got = impl_->keyed[key];
    }
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->keyed.erase(key);
    return got;
}

bool ManagerLink::send(const std::string& line) {
    return alive() && impl_->send_line(line);
}

void ManagerLink::on_pressure(std::function<void(const std::string& tier, const std::string& level)> f) {
    std::map<std::string, std::string> said;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->on_pressure = f;
        said = impl_->pressure;
    }
    /* What the manager said before anyone listened (it speaks first, at the handshake). */
    if (f) for (const auto& kv : said) f(kv.first, kv.second);
}

void ManagerLink::on_reclaim(std::function<int64_t(const std::string&)> f) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->reclaim.push_back(std::move(f));
}

bool ManagerLink::give(const char* purpose, int fd) {
    if (!alive() || fd < 0) return false;
    const std::string line = fmt("%s %s 1\n", RAD_MANAGER_GIVE, purpose);
    char ctl[CMSG_SPACE(sizeof(int))] = {};
    struct iovec iov { (void*)line.data(), line.size() };
    struct msghdr m {};
    m.msg_iov = &iov;
    m.msg_iovlen = 1;
    m.msg_control = ctl;
    m.msg_controllen = sizeof ctl;
    struct cmsghdr* c = CMSG_FIRSTHDR(&m);
    c->cmsg_level = SOL_SOCKET;
    c->cmsg_type = SCM_RIGHTS;
    c->cmsg_len = CMSG_LEN(sizeof(int));
    std::memcpy(CMSG_DATA(c), &fd, sizeof(int));
    std::lock_guard<std::mutex> lk(impl_->send_mu);
    return ::sendmsg(impl_->fd, &m, MSG_NOSIGNAL) == (ssize_t)line.size();
}

std::shared_ptr<ChunkList> ManagerLink::ask(const char* purpose, int64_t bytes, int timeout_ms) {
    if (!alive()) return nullptr;
    uint64_t id;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        id = impl_->next_id++;
        impl_->pending[id];
    }
    if (!impl_->send_line(fmt("%s %llu %s %lld\n", RAD_MANAGER_ASK, (unsigned long long)id, purpose, (long long)bytes))) {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->pending.erase(id);
        return nullptr;
    }
    std::unique_lock<std::mutex> lk(impl_->mu);
    const bool got = impl_->cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&] {
        return impl_->dead || impl_->pending[id].done;
    });
    Impl::Answer a = std::move(impl_->pending[id]);
    impl_->pending.erase(id);
    lk.unlock();
    if (!got || !a.done || a.fds.empty() || a.chunk_bytes <= 0) {
        for (int f : a.fds) ::close(f);
        return nullptr;
    }
    return std::make_shared<ChunkList>(std::move(a.fds), (uint64_t)a.chunk_bytes);
}

}  /* namespace rad::mp */
