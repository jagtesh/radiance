/* Installed CPython3.14 header offsets for the official remote-exec protocol. */
#define Py_BUILD_CORE
#include <Python.h>
#include <stddef.h>
#include <stdio.h>
#include "internal/pycore_debug_offsets.h"
int main(void){
 printf("{\"size\":%zu",sizeof(_Py_DebugOffsets));
 #define FIELD(label,member) printf(",\"%s\":%zu",label,offsetof(_Py_DebugOffsets,member))
 FIELD("runtime_interpreters_head",runtime_state.interpreters_head);
 FIELD("interpreter_threads_main",interpreter_state.threads_main);
 FIELD("interpreter_threads_head",interpreter_state.threads_head);
 FIELD("thread_native_id",thread_state.native_thread_id);
 FIELD("thread_next",thread_state.next);
 FIELD("debug_remote_enabled",debugger_support.remote_debugging_enabled);
 FIELD("thread_remote_support",debugger_support.remote_debugger_support);
 FIELD("support_script_path",debugger_support.debugger_script_path);
 FIELD("support_script_path_size",debugger_support.debugger_script_path_size);
 FIELD("support_pending_call",debugger_support.debugger_pending_call);
 FIELD("thread_eval_breaker",debugger_support.eval_breaker);
 printf(",\"please_stop_bit\":32}\n");
}
