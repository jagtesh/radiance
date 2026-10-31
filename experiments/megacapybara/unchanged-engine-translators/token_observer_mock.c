#include <unistd.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
__attribute__((noinline)) void mock_progress(void){asm volatile("":::"memory");}
__attribute__((noinline)) void mock_unused1(void){asm volatile("":::"memory");}
__attribute__((noinline)) void mock_unused2(void){asm volatile("":::"memory");}
__attribute__((noinline)) void mock_route(void){asm volatile("":::"memory");}
__attribute__((noinline)) void mock_handle(void* engine,void*conv,int token){asm volatile("":::"memory");}
int main(int argc,char**argv){unsigned char conv[0xb9c]={0};*(uint64_t*)conv=123;for(int i=0;i<100;++i){mock_progress();if(!access(argv[1],F_OK))break;usleep(100000);}for(int i=0;i<10;++i){*(int*)(conv+0xb98)=i+1;mock_handle((void*)1,conv,100+i);}puts("MOCK_HANDLES_DONE");}
