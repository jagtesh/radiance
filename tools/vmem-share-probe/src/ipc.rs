//! Workers and the socket to them. A worker is the C++/HIP binary `vmem_share_probe --worker 3`
//! (tools/vmem_share_probe.hip): it reads one-line commands from fd 3 (a SOCK_SEQPACKET unix
//! socket) and receives dma-buf fds as SCM_RIGHTS on the same socket.

use std::io;
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::process::CommandExt;
use std::process::{Child, Command};

fn cvt(r: libc::c_int) -> io::Result<libc::c_int> {
    if r < 0 { Err(io::Error::last_os_error()) } else { Ok(r) }
}

/// A SOCK_SEQPACKET pair, both ends CLOEXEC.
fn seqpacket_pair() -> io::Result<(OwnedFd, OwnedFd)> {
    let mut sv = [0 as RawFd; 2];
    // SAFETY: sv is a 2-int out array.
    cvt(unsafe { libc::socketpair(libc::AF_UNIX, libc::SOCK_SEQPACKET | libc::SOCK_CLOEXEC, 0, sv.as_mut_ptr()) })?;
    // SAFETY: both fds are new and ours.
    Ok(unsafe { (OwnedFd::from_raw_fd(sv[0]), OwnedFd::from_raw_fd(sv[1])) })
}

/// One message, with fds attached as SCM_RIGHTS. The kernel duplicates the fds into the
/// receiver, so the sender only lends them (`BorrowedFd`) and still owns its copies.
pub fn send(sock: BorrowedFd<'_>, text: &str, fds: &[BorrowedFd<'_>]) -> io::Result<()> {
    let mut iov = libc::iovec { iov_base: text.as_ptr() as *mut _, iov_len: text.len() };
    // SAFETY: zeroed msghdr is a valid empty header.
    let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
    msg.msg_iov = &mut iov;
    msg.msg_iovlen = 1;
    let raw: Vec<RawFd> = fds.iter().map(|f| f.as_raw_fd()).collect();
    let bytes = std::mem::size_of_val(raw.as_slice()) as u32;
    // SAFETY: CMSG_SPACE is a pure size computation.
    let mut cbuf = vec![0u8; unsafe { libc::CMSG_SPACE(bytes.max(4)) } as usize];
    if !raw.is_empty() {
        msg.msg_control = cbuf.as_mut_ptr() as *mut _;
        msg.msg_controllen = unsafe { libc::CMSG_SPACE(bytes) } as _;
        // SAFETY: the control buffer is sized for one cmsg carrying `raw`.
        unsafe {
            let c = libc::CMSG_FIRSTHDR(&msg);
            (*c).cmsg_level = libc::SOL_SOCKET;
            (*c).cmsg_type = libc::SCM_RIGHTS;
            (*c).cmsg_len = libc::CMSG_LEN(bytes) as _;
            std::ptr::copy_nonoverlapping(raw.as_ptr() as *const u8, libc::CMSG_DATA(c), bytes as usize);
        }
    }
    // SAFETY: msg points at live buffers.
    let n = unsafe { libc::sendmsg(sock.as_raw_fd(), &msg, 0) };
    if n < 0 { Err(io::Error::last_os_error()) } else { Ok(()) }
}

/// One message (no fds expected from workers).
pub fn recv(sock: BorrowedFd<'_>) -> io::Result<String> {
    let mut buf = [0u8; 4096];
    // SAFETY: buf is writable for its length.
    let n = unsafe { libc::recv(sock.as_raw_fd(), buf.as_mut_ptr() as *mut _, buf.len(), 0) };
    if n < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(String::from_utf8_lossy(&buf[..n as usize]).into_owned())
}

pub struct Worker {
    pub child: Child,
    sock: OwnedFd,
}
impl Worker {
    /// fork+exec the worker binary with its socket end as fd 3.
    pub fn spawn(exe: &str) -> io::Result<Worker> {
        let (mine, theirs) = seqpacket_pair()?;
        let t = theirs.as_raw_fd();
        let mut cmd = Command::new(exe);
        cmd.arg("--worker").arg("3");
        // SAFETY: only async-signal-safe calls between fork and exec. dup2 clears CLOEXEC on 3.
        unsafe {
            cmd.pre_exec(move || {
                if t == 3 {
                    let fl = libc::fcntl(3, libc::F_GETFD);
                    cvt(libc::fcntl(3, libc::F_SETFD, fl & !libc::FD_CLOEXEC))?;
                } else {
                    cvt(libc::dup2(t, 3))?;
                }
                Ok(())
            });
        }
        let child = cmd.spawn()?;
        drop(theirs);
        let w = Worker { child, sock: mine };
        let r = recv(w.sock.as_fd())?;
        if r != "ready" {
            return Err(io::Error::other(format!("worker did not start: {r:?}")));
        }
        Ok(w)
    }
    pub fn pid(&self) -> i32 {
        self.child.id() as i32
    }
    /// A command and its one-line reply; a reply not starting with "ok" is reported.
    pub fn cmd(&self, line: &str) -> String {
        send(self.sock.as_fd(), line, &[]).expect("send to worker");
        let r = recv(self.sock.as_fd()).expect("recv from worker");
        if !r.starts_with("ok") {
            println!("  [w{}] {line} -> FAILED: {r:?}", self.pid());
        }
        r
    }
    /// `import <count> <bytes>`, then the fds in batches of 200 (SCM_MAX_FD is 253).
    pub fn import(&self, fds: &[BorrowedFd<'_>], each: usize) -> String {
        send(self.sock.as_fd(), &format!("import {} {}", fds.len(), each), &[]).expect("send");
        for chunk in fds.chunks(200) {
            send(self.sock.as_fd(), "fds", chunk).expect("send fds");
        }
        let r = recv(self.sock.as_fd()).expect("recv");
        if !r.starts_with("ok") {
            println!("  [w{}] import -> FAILED: {r:?}", self.pid());
        }
        r
    }
    pub fn send_fd(&self, line: &str, fd: BorrowedFd<'_>) -> String {
        send(self.sock.as_fd(), line, &[fd]).expect("send");
        recv(self.sock.as_fd()).expect("recv")
    }
    /// Exit normally (or SIGKILL); returns the exit code, or -signal.
    pub fn reap(mut self, kill9: bool) -> i32 {
        if kill9 {
            let _ = self.child.kill();
        } else {
            let _ = send(self.sock.as_fd(), "exit", &[]);
            let _ = recv(self.sock.as_fd());
        }
        let st = self.child.wait().expect("wait");
        use std::os::unix::process::ExitStatusExt;
        st.code().unwrap_or_else(|| -st.signal().unwrap_or(0))
    }
}
impl Drop for Worker {
    fn drop(&mut self) {
        // A worker never outlives its handle in M's code paths (no zombie, no stray GPU process).
        if let Ok(None) = self.child.try_wait() {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}
