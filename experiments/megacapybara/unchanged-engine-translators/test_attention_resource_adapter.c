#include <cuda.h>
#include <assert.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static char selected[512];static int ready=1;
static int function_name(CUfunction f,char name[512]){(void)f;strcpy(name,selected);return 1;}
static int mc_payload_function_ready(CUfunction f,const char*a,const char*b){(void)f;(void)a;(void)b;return ready;}
#include "attention_resource_adapter.h"
int main(void){strcpy(selected,mc_attn_name);unsigned n=67584;assert(mc_attn_shared(NULL,&n)==-1&&n==67584);
 setenv("MC_ATTN_COMPACT_LDS","1",1);assert(mc_attn_shared(NULL,&n)==1&&n==65536);
 n=65536;assert(mc_attn_shared(NULL,&n)==-1&&n==65536);
 ready=0;n=67584;assert(mc_attn_shared(NULL,&n)==0&&n==67584);ready=1;
 strcpy(selected,"other_attention");assert(mc_attn_shared(NULL,&n)==0&&n==67584);
 puts("attention resource CPU contract passed: hash+name+optin+size selection, unrelated requests unchanged");}
