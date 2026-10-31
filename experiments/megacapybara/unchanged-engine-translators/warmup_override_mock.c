#include <stdint.h>
#include <stdio.h>
#include <string.h>
uint8_t conv[0xba0],engine[0x4200];uint64_t settings_context=4096;int lengths[2];uint64_t job;
__attribute__((naked,noinline)) void local_lengths(const int* settings,int* lengths){
 __asm__("push %rbp;push %r12;mov (%rdi),%eax;"
 ".global warmup_override_site;warmup_override_site:"
 "mov %eax,%ebp;lea -400(%rax),%r12d;sub $200,%ebp;cmp $4599,%r12d;jle 1f;mov $4600,%r12d;mov $4800,%ebp;1:"
 "mov %r12d,(%rsi);mov %ebp,4(%rsi);pop %r12;pop %rbp;ret");
}
__attribute__((noinline)) void placeholder1(void){__asm__ volatile("");}
__attribute__((noinline)) void placeholder2(void){__asm__ volatile("");}
__attribute__((noinline)) void placeholder3(void){__asm__ volatile("");}
__attribute__((noinline)) void forget(void* e){__asm__ volatile(""::"r"(e):"memory");}
__attribute__((noinline)) void handle(void* e,void* c,int token){__asm__ volatile(""::"r"(e),"r"(c),"r"(token):"memory");}
int main(void){
 int engine_context=4096;memcpy(engine+0x100,&engine_context,4);uint64_t ptr=(uint64_t)&job;memcpy(conv,&ptr,8);local_lengths((int*)&settings_context,lengths);forget(engine);__asm__ volatile(".global warmup_after_forget_site;warmup_after_forget_site:");
 for(int n=1;n<=3;n++){memcpy(conv+0xb98,&n,4);handle(engine,conv,99+n);}
 memcpy(&engine_context,engine+0x100,4);printf("{\"settings_context\":%d,\"engine_context\":%d,\"lengths\":[%d,%d]}\n",(int)settings_context,engine_context,lengths[0],lengths[1]);return 0;
}
