/* Optional native HIP hot path. Enable only with a separately pinned library
 * preloaded in the base namespace; the audit namespace must not load ROCm twice.
 * The ZLUDA AMD backend uses identical explicit CUstream/hipStream handles.
 */
typedef int (*mc_native_gemv_t)(int,int,void**,void*);
static mc_native_gemv_t mc_native_run;
static pthread_mutex_t mc_native_lock=PTHREAD_MUTEX_INITIALIZER;
static _Atomic unsigned long long mc_native_calls;
static _Atomic unsigned mc_native_seen_shapes;
static int mc_native_try(CUfunction f,const CUlaunchConfig *cfg,void **params,void **extra,CUresult *rc) {
    const char *path=getenv("MC_NATIVE_GEMV_LIBRARY");
    if(!path)return 0;
    char name[512];if(!function_name(f,name))return 0;
    const char *p=strstr(name,"14mx_gemv_kernelILNS0_8MxFormatE");
    if(!p)return 0;
    p+=strlen("14mx_gemv_kernelILNS0_8MxFormatE");
    int fmt=p[0]-'0';
    if(fmt<1||fmt>4||strncmp(p+1,"ELi",3)||(p[4]!='1'&&p[4]!='2')||strncmp(p+5,"EE",2))return 0;
    *rc=CUDA_ERROR_INVALID_VALUE;
    if(!cfg||!params||extra||cfg->numAttrs||cfg->blockDimX!=256||cfg->blockDimY!=1||cfg->blockDimZ!=1||cfg->sharedMemBytes||cfg->gridDimY!=1||cfg->gridDimZ!=1)
        goto reject;
    if(!mc_payload_function_ready(f,"05db10575a2782345ce3051e2e66d217cb0fad5400a6331f8e4ce36a264f03a5","6499a8d840d888b14248f4c750e662f1fc94aaf9a845d1e77ff46de46f2682b1"))goto reject;
    for(int i=0;i<11;++i)if(!params[i])goto reject;
    int M,N,K,split;memcpy(&M,params[5],4);memcpy(&N,params[6],4);memcpy(&K,params[7],4);memcpy(&split,params[8],4);
    if(M<1||M>8*(p[4]-'0')||N<16||K<256||split<256||K%split||cfg->gridDimX!=(unsigned)(((N+127)/128)*(K/split)))goto reject;
    pthread_mutex_lock(&mc_native_lock);
    if(!mc_native_run&&path[0]=='/') {
        void *h=dlmopen(LM_ID_BASE,path,RTLD_NOW|RTLD_NOLOAD);
        if(h)mc_native_run=(mc_native_gemv_t)dlsym(h,"mc_native_gemv");
    }
    mc_native_gemv_t run=mc_native_run;
    pthread_mutex_unlock(&mc_native_lock);
    if(!run)goto reject;
    const char *policy=getenv("MC_NATIVE_GEMV_POLICY");
    if(policy&&strcmp(policy,"fp16")&&strcmp(policy,"fp8")&&strcmp(policy,"fp8-dot4"))goto reject;
    int mode=policy&&!strcmp(policy,"fp8-dot4")?3:policy&&!strcmp(policy,"fp8")?2:0;
    int real_rc=run(fmt,mode,params,(void*)cfg->hStream);
    // hipError_t and CUresult share success and common errors, but not every
    // numeric value. Preserve the exact HIP error in the log; fail the CUDA call.
    *rc=real_rc?CUDA_ERROR_LAUNCH_FAILED:CUDA_SUCCESS;
    unsigned long long call=atomic_fetch_add(&mc_native_calls,1)+1;
    unsigned bit=1u<<((fmt-1)*4+(M==1?0:M<=2?1:M<=8?2:3));
    unsigned first=!(atomic_fetch_or(&mc_native_seen_shapes,bit)&bit);
    if(call<=8||first||real_rc)fprintf(stderr,"[MC_NATIVE_GEMV] call=%llu fmt=%d policy=%s M=%d N=%d K=%d split=%d hip_rc=%d\n",call,fmt,mode==3?"fp8-dot4":mode==2?"fp8":"fp16",M,N,K,split,real_rc);
    return 1;
reject:
    fprintf(stderr,"[MC_NATIVE_GEMV] rejected=unsupported_contract symbol=%s\n",name);return 1;
}
