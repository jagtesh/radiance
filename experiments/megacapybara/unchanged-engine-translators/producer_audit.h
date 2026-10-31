/* Generic (non-m35) recovered producer ABIs only. Extents are grounded in
 * full012 PTX: add_norm_quant has fixed width5120 and rows=param4;
 * silu_mul_quant count=param3; embedding width=param3, inspect first row.
 * Mutable residual snapshots are explicitly POST-kernel, not original input. */
static size_t bad_f32(const uint32_t *data,size_t count) {
    size_t bad=0;for(size_t i=0;i<count;++i)bad+=(data[i]&0x7f800000u)==0x7f800000u;return bad;
}
static int inspect_producer(const char *name,CUstream stream,void **params) {
    int norm=strstr(name,"21add_norm_quant_kernel")!=NULL;
    int silu=strstr(name,"21silu_mul_quant_kernel")!=NULL;
    int embed=strstr(name,"12embed_kernel")!=NULL;
    if ((!norm && !silu && !embed) || strstr(name,"7kernels3m35"))return 0;
    const char *sentinel=getenv("MC_TENSOR_SENTINEL");
    if (!sentinel || atomic_load(&stopped) || access(sentinel,F_OK))return 1;
    CUdeviceptr input,addition=0,quant=0,scales=0;int rows=1,mode=0,value=0;
    size_t count=0,input_count=0;
    if(norm) {
        memcpy(&rows,params[4],4);if(rows<1 || rows>16)return 1;
        count=(size_t)rows*5120;input_count=count;
        memcpy(&input,params[0],8);memcpy(&addition,params[1],8);
        memcpy(&quant,params[2],8);memcpy(&scales,params[3],8);memcpy(&mode,params[10],4);
    } else if(silu) {
        memcpy(&value,params[3],4);if(value<32 || value>1048576 || value%32)return 1;
        count=(size_t)value;input_count=2*count;
        memcpy(&input,params[0],8);memcpy(&quant,params[1],8);memcpy(&scales,params[2],8);memcpy(&mode,params[5],4);
    } else {
        memcpy(&value,params[3],4);if(value<1 || value>65536)return 1;
        input_count=(size_t)value;memcpy(&input,params[2],8);
    }
    CUresult (CUDAAPI *sync)(CUstream)=base_symbol("cuStreamSynchronize");
    CUresult (CUDAAPI *copy)(void*,CUdeviceptr,size_t)=base_symbol("cuMemcpyDtoH_v2");
    if(!sync || !copy)return 1;
    unsigned long long scan=atomic_fetch_add(&scans,1)+1;CUresult rc=sync(stream);
    uint32_t *floats=malloc(input_count*4);unsigned char *q=count?malloc(count):NULL,*s=count?malloc(count/32):NULL;
    if(!floats || (count && (!q || !s))){free(floats);free(q);free(s);return 1;}
    if(!rc)rc=copy(floats,input,input_count*4);
    size_t fbad=rc?0:bad_f32(floats,input_count),qbad=0,sbad=0,abad=0;
    if(!rc && quant && (mode==0 || mode==3)) {
        rc=copy(q,quant,count);if(!rc)for(size_t i=0;i<count;++i)qbad+=(q[i]&127)==127;
    }
    if(!rc && scales) {rc=copy(s,scales,count/32);if(!rc)for(size_t i=0;i<count/32;++i)sbad+=s[i]==255;}
    if(!rc && addition) {rc=copy(floats,addition,input_count*4);if(!rc)abad=bad_f32(floats,input_count);}
    free(floats);free(q);free(s);
    if(scan<=8 || fbad || qbad || sbad || abad || rc)
        fprintf(stderr,"[MC_PRODUCER] scan=%llu symbol=%s rows=%d count=%zu mode=%d post_f32_nonfinite=%zu addition_nonfinite=%zu quant_nan=%zu scale_nan=%zu addition_null=%d real_rc=%d\n",scan,name,rows,count,mode,fbad,abad,qbad,sbad,!addition,rc);
    if(fbad || qbad || sbad || abad || rc) {
        atomic_store(&stopped,1);atomic_fetch_add(&nonfinite,fbad+qbad+sbad+abad);
        const char *directory=getenv("MC_TENSOR_OUTPUT_DIR");
        if(directory && !rc) {
            dump_device(directory,scan,"producer-post-f32",input,input_count*4,copy);
            if(addition)dump_device(directory,scan,"producer-addition-f32",addition,input_count*4,copy);
            if(quant)dump_device(directory,scan,"producer-quant",quant,count,copy);
            if(scales)dump_device(directory,scan,"producer-scales",scales,count/32,copy);
            char path[4096];snprintf(path,sizeof(path),"%s/scan-%llu-capture-complete",directory,scan);
            FILE *done=fopen(path,"w");if(done){fputs("complete\n",done);fclose(done);}
        }
    }
    return 1;
}
