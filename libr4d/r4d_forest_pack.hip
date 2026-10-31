// Native selected-path compaction. Source node indices are monotonically
// increasing and never precede their destination: each element can pack in
// place without overwriting a later source. Prefix cache bytes are untouched.
#include <hip/hip_runtime.h>
#include "r4d.h"
#include "r4d_common.h"
#include "r4d_args.h"
#include "r4d_forest_path.h"

template<class T>
__global__ void forest_kv_pack(T* kv, long block_stride, long head_stride,
    int block_size, int width, const int* slots, const int* cu,
    const int* parent, const int* selected) {
    const int seq=blockIdx.x, head=blockIdx.y, base=cu[seq], count=cu[seq+1]-base;
    int path[16]; const int keep=r4d_forest_path(parent+base,count,selected[seq],path,8);
    if(keep<0)return;
    bool moves=false;
    for(int j=0;j<keep;++j)moves |= path[j]!=j;
    if(!moves)return;
    for(int j=0;j<count;++j)if(slots[base+j]<0)return;
    for(int col=threadIdx.x;col<width;col+=blockDim.x)
        for(int j=0;j<keep;++j) if(path[j]!=j) {
            const int src=slots[base+path[j]],dst=slots[base+j];
            kv[(long)(dst/block_size)*block_stride+(long)head*head_stride+(dst%block_size)*width+col]=
                kv[(long)(src/block_size)*block_stride+(long)head*head_stride+(src%block_size)*width+col];
        }
}

__global__ void forest_rows_pack(unsigned short* rows, long pitch, int width,
    const int* cu,const int* parent,const int* selected) {
    const int seq=blockIdx.x,base=cu[seq];
    int path[16];const int keep=r4d_forest_path(parent+base,cu[seq+1]-base,selected[seq],path,8);
    if(keep<0)return;
    bool moves=false;
    for(int j=0;j<keep;++j)moves |= path[j]!=j;
    if(!moves)return;
    for(int col=threadIdx.x;col<width;col+=blockDim.x)
        for(int j=0;j<keep;++j) if(path[j]!=j)
            rows[(long)(base+j)*pitch+col]=rows[(long)(base+path[j])*pitch+col];
}

static bool meta(const RadTensor* cu,const RadTensor* parent,const RadTensor* selected) {
    return cu && parent && selected && cu->dtype==RAD_I32 && parent->dtype==RAD_I32 &&
        selected->dtype==RAD_I32 && cu->rank==1 && parent->rank==1 && selected->rank==1 &&
        cu->shape[0]>1 && selected->shape[0]==cu->shape[0]-1 &&
        r4d_contig(cu) && r4d_contig(parent) && r4d_contig(selected);
}
extern "C" int r4d_rad_forest_kv_pack(const RadArgs* a,RadStream s) {
    const RadTensor *kv=r4d_opt(a,0), *slots=r4d_opt(a,1), *cu=r4d_opt(a,2),
                    *parent=r4d_opt(a,3), *pick=r4d_opt(a,4);
    if(!kv || !slots || !meta(cu,parent,pick))return R4D_NO(RAD_E_INVAL);
    if(kv->rank!=4 || kv->shape[1]<1 || kv->shape[2]!=16 || kv->shape[3]!=512 ||
       kv->stride[3]!=1 || kv->stride[2]!=512 || slots->dtype!=RAD_I32 ||
       slots->rank!=1 || slots->shape[0]!=parent->shape[0] || !r4d_contig(slots))
        return R4D_NO(RAD_E_SHAPE);
    const dim3 grid(cu->shape[0]-1,kv->shape[1]);
#define PACK(T) hipLaunchKernelGGL((forest_kv_pack<T>),grid,dim3(256),0,(hipStream_t)s, \
    (T*)kv->data,(long)kv->stride[0],(long)kv->stride[1],16,512, \
    (const int*)slots->data,(const int*)cu->data,(const int*)parent->data,(const int*)pick->data)
    if(kv->dtype==RAD_BF16) { PACK(unsigned short); }
    else if(kv->dtype==RAD_F8E4M3) { PACK(unsigned char); }
    else return R4D_NO(RAD_E_DTYPE);
#undef PACK
    return hipGetLastError()==hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
extern "C" int r4d_rad_forest_rows_pack(const RadArgs* a,RadStream s) {
    const RadTensor *rows=r4d_opt(a,0), *cu=r4d_opt(a,1), *parent=r4d_opt(a,2), *pick=r4d_opt(a,3);
    if(!rows || !meta(cu,parent,pick))return R4D_NO(RAD_E_INVAL);
    if(rows->dtype!=RAD_BF16)return R4D_NO(RAD_E_DTYPE);
    if(rows->rank!=2 || rows->shape[0]!=parent->shape[0] || rows->stride[1]!=1 ||
       rows->shape[1]<1 || rows->stride[0]<rows->shape[1])return R4D_NO(RAD_E_SHAPE);
    hipLaunchKernelGGL(forest_rows_pack,dim3(cu->shape[0]-1),dim3(256),0,(hipStream_t)s,
        (unsigned short*)rows->data,(long)rows->stride[0],(int)rows->shape[1],
        (const int*)cu->data,(const int*)parent->data,(const int*)pick->data);
    return hipGetLastError()==hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
