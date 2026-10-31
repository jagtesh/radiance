/* Official matchingCUDA13.0 runtime pitched featuretap/capture data oracle. */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
extern int cudaSetDevice(int);extern int cudaGetLastError(void);
extern int cudaMalloc(void**,size_t);extern int cudaFree(void*);
extern int cudaMemcpy(void*,const void*,size_t,int);
extern int cudaStreamCreateWithFlags(void**,unsigned);extern int cudaStreamSynchronize(void*);extern int cudaStreamDestroy(void*);
extern int cudaMemcpy2DAsync(void*,size_t,const void*,size_t,size_t,size_t,int,void*);
extern int cudaStreamBeginCapture(void*,int);extern int cudaStreamEndCapture(void*,void**);
extern int cudaGraphInstantiateWithFlags(void**,void*,unsigned long long);extern int cudaGraphLaunch(void*,void*);extern int cudaGraphExecDestroy(void*);extern int cudaGraphDestroy(void*);
#define CHECK(c) do{int rc=(c);if(rc){fprintf(stderr,"%s rc%d last%d\n",#c,rc,cudaGetLastError());abort();}}while(0)
int main(void){
 CHECK(cudaSetDevice(0));CHECK(cudaGetLastError());size_t n=102400*24;
 unsigned char *src=NULL,*dst=NULL,*input=malloc(n),*initial=malloc(n),*expected=malloc(n),*actual=malloc(n);assert(input&&initial&&expected&&actual);
 for(size_t i=0;i<n;++i){input[i]=(unsigned char)(i*17+(i>>8)*31+(i>>15)*7+3);initial[i]=0xa5;}
 CHECK(cudaMalloc((void**)&src,n));CHECK(cudaMalloc((void**)&dst,n));CHECK(cudaMemcpy(src,input,n,1));void *stream=NULL;CHECK(cudaStreamCreateWithFlags(&stream,1));unsigned tested=0;
 for(unsigned capture=0;capture<2;++capture)for(unsigned h=2;h<=16;h+=14){
  CHECK(cudaMemcpy(dst,initial,n,1));memcpy(expected,initial,n);size_t offset=4*20480;
  for(unsigned row=0;row<h;++row)memcpy(expected+(row+3)*102400+offset,input+(row+1)*20480,20480);
  CHECK(cudaGetLastError());if(capture)CHECK(cudaStreamBeginCapture(stream,1));
  CHECK(cudaMemcpy2DAsync(dst+3*102400+offset,102400,src+20480,20480,20480,h,3,stream));CHECK(cudaGetLastError());
  if(capture){void *graph=NULL,*exec=NULL;CHECK(cudaStreamEndCapture(stream,&graph));CHECK(cudaGraphInstantiateWithFlags(&exec,graph,0));CHECK(cudaGraphLaunch(exec,stream));CHECK(cudaStreamSynchronize(stream));CHECK(cudaGraphExecDestroy(exec));CHECK(cudaGraphDestroy(graph));}
  else CHECK(cudaStreamSynchronize(stream));
  CHECK(cudaGetLastError());CHECK(cudaMemcpy(actual,dst,n,2));assert(!memcmp(actual,expected,n));CHECK(cudaMemcpy(actual,src,n,2));assert(!memcmp(actual,input,n));++tested;
 }
 CHECK(cudaFree(src));CHECK(cudaFree(dst));CHECK(cudaStreamDestroy(stream));printf("matchingCUDA13.0runtime pitched copies PASS %u direct/captured cases; lastError0, nativewidth20480/pitches20480,102400/tap4, heights2/16, allrowgaps/inputs exact\n",tested);
}
