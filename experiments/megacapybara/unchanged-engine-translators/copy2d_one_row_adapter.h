/* Explicit device/device pitched-copy fallback. A genuine rejected 2D operation
 * becomes genuine row copies on the same stream; no data or return value
 * is fabricated. Other layouts and errors retain the original result. */
typedef CUresult (CUDAAPI *copy2d_async_t)(const CUDA_MEMCPY2D*,CUstream);
typedef CUresult (CUDAAPI *copydtod_async_t)(CUdeviceptr,CUdeviceptr,size_t,CUstream);
static copy2d_async_t real_copy2d,real_copy2d_ptsz;
static _Atomic unsigned long long copy2d_fallbacks;
static int mc_copy2d_address(CUdeviceptr base,size_t pitch,size_t x,size_t y,size_t width,CUdeviceptr *out){
    if(!base || !width || x>pitch || width>pitch-x || (y && pitch>UINT64_MAX/y))return 0;
    uint64_t offset=(uint64_t)y*pitch;if(offset>UINT64_MAX-x)return 0;offset+=x;
    if(base>UINT64_MAX-offset || base+offset>UINT64_MAX-width)return 0;
    *out=base+offset;return 1;
}
static CUresult mc_copy2d_common(copy2d_async_t original,const CUDA_MEMCPY2D *copy,CUstream stream,int ptsz){
    CUresult rc=original(copy,stream);
    const char *enabled=getenv("MC_COPY2D_ONE_ROW"),*rows_enabled=getenv("MC_COPY2D_ROWS");
    int multi=rows_enabled&&!strcmp(rows_enabled,"1");
    if(rc!=CUDA_ERROR_NOT_SUPPORTED || !copy || !copy->Height || copy->Height>4096 ||
       (!multi&&(!enabled||strcmp(enabled,"1")||copy->Height!=1)) ||
       copy->srcMemoryType!=CU_MEMORYTYPE_DEVICE || copy->dstMemoryType!=CU_MEMORYTYPE_DEVICE ||
       copy->srcArray || copy->dstArray)return rc;
    /* Validate every extent before submitting any copy, including last-row
     * address arithmetic. Leave unsupported oversized work to the original. */
    if(copy->WidthInBytes>256u*1024u*1024u/copy->Height ||
       copy->srcY>SIZE_MAX-(copy->Height-1)||copy->dstY>SIZE_MAX-(copy->Height-1))return rc;
    CUdeviceptr src,dst,last;
    if(!mc_copy2d_address(copy->srcDevice,copy->srcPitch,copy->srcXInBytes,copy->srcY,copy->WidthInBytes,&src) ||
       !mc_copy2d_address(copy->dstDevice,copy->dstPitch,copy->dstXInBytes,copy->dstY,copy->WidthInBytes,&dst) ||
       !mc_copy2d_address(copy->srcDevice,copy->srcPitch,copy->srcXInBytes,copy->srcY+copy->Height-1,copy->WidthInBytes,&last) ||
       !mc_copy2d_address(copy->dstDevice,copy->dstPitch,copy->dstXInBytes,copy->dstY+copy->Height-1,copy->WidthInBytes,&last))return rc;
    copydtod_async_t actual=(copydtod_async_t)base_symbol(ptsz?"cuMemcpyDtoDAsync_v2_ptsz":"cuMemcpyDtoDAsync_v2");
    if(!actual)return rc;
    CUresult result=CUDA_SUCCESS;size_t row;
    for(row=0;row<copy->Height;++row){
        result=actual(dst+row*copy->dstPitch,src+row*copy->srcPitch,copy->WidthInBytes,stream);
        if(result)break;
    }
    unsigned long long n=atomic_fetch_add(&copy2d_fallbacks,1)+1;
    if(n<=4 || result)fprintf(stderr,"[MC_COPY2D_ROWS] original_rc=%d actual_1d_rc=%d width=%zu height=%zu completed_rows=%zu src_pitch=%zu dst_pitch=%zu stream=%p ptsz=%d\n",rc,result,copy->WidthInBytes,copy->Height,row,copy->srcPitch,copy->dstPitch,(void*)stream,ptsz);
    return result;
}
static CUresult CUDAAPI mc_copy2d(const CUDA_MEMCPY2D *copy,CUstream stream){return mc_copy2d_common(real_copy2d,copy,stream,0);}
static CUresult CUDAAPI mc_copy2d_ptsz(const CUDA_MEMCPY2D *copy,CUstream stream){return mc_copy2d_common(real_copy2d_ptsz,copy,stream,1);}
