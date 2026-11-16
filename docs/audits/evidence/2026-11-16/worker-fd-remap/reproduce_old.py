import os,resource,fcntl,errno,json
pid=os.fork()
if pid==0:
 resource.setrlimit(resource.RLIMIT_NOFILE,(1024,resource.getrlimit(resource.RLIMIT_NOFILE)[1]))
 originals=[os.memfd_create('old-remap-repro',os.MFD_CLOEXEC) for _ in range(36)]
 staged=[]
 try:
  for fd in originals:staged.append(fcntl.fcntl(fd,fcntl.F_DUPFD_CLOEXEC,1000))
 except OSError as e:
  result={'soft_limit':1024,'requested_descriptors':36,'staged':len(staged),'errno':e.errno,'expected_EMFILE':e.errno==errno.EMFILE and len(staged)==24}
  os.write(1,(json.dumps(result)+'\n').encode());os._exit(0 if result['expected_EMFILE'] else 1)
 os._exit(1)
_,status=os.waitpid(pid,0)
assert os.waitstatus_to_exitcode(status)==0
