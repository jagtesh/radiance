// Bindings to ROCr's HSA headers (hsa.h, hsa_ext_amd.h), generated at build time with bindgen.
use std::{env, path::PathBuf};

fn main() {
    let rocm = env::var("ROCM_PATH").unwrap_or_else(|_| "/opt/rocm/core-10.0".into());
    let inc = format!("{rocm}/include");
    let lib = format!("{rocm}/lib");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=ROCM_PATH");
    println!("cargo:rustc-link-search=native={lib}");
    println!("cargo:rustc-link-lib=dylib=hsa-runtime64");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{lib}");

    // ROCm's libclang does not find its own resource headers (stddef.h): point at them.
    let llvm_lib = env::var("LIBCLANG_PATH").unwrap_or_else(|_| format!("{rocm}/lib/llvm/lib"));
    let resource = std::fs::read_dir(format!("{llvm_lib}/clang"))
        .ok()
        .and_then(|d| d.flatten().map(|e| e.path().join("include")).find(|p| p.join("stddef.h").exists()));

    let mut b = bindgen::Builder::default();
    if let Some(r) = resource {
        b = b.clang_arg(format!("-isystem{}", r.display()));
    }
    let b = b
        .header_contents("wrap.h", "#include <hsa/hsa.h>\n#include <hsa/hsa_ext_amd.h>\n")
        .clang_arg(format!("-I{inc}"))
        // Only what M uses: the runtime, agent/pool lookup, vmem handles and their export, and the
        // ordinary allocation the unmap-flush workaround needs.
        .allowlist_function("hsa_init|hsa_shut_down|hsa_status_string|hsa_iterate_agents|hsa_agent_get_info")
        .allowlist_function("hsa_amd_agent_iterate_memory_pools|hsa_amd_memory_pool_get_info")
        .allowlist_function("hsa_amd_memory_pool_allocate|hsa_amd_memory_pool_free|hsa_amd_agents_allow_access")
        .allowlist_function("hsa_amd_vmem_handle_create|hsa_amd_vmem_handle_release|hsa_amd_vmem_export_shareable_handle")
        .allowlist_function("hsa_amd_portable_export_dmabuf|hsa_amd_portable_close_dmabuf")
        // Enums read through hsa_*_get_info's void* out-parameter, which bindgen cannot see.
        .allowlist_type("hsa_device_type_t|hsa_amd_segment_t|hsa_amd_memory_pool_global_flag_t")
        // C enums as Rust newtype structs with associated consts: an unknown value from the
        // runtime is not undefined behaviour (it would be with rustified enums).
        .default_enum_style(bindgen::EnumVariation::NewType { is_bitfield: false, is_global: false })
        .derive_debug(true)
        .layout_tests(false)
        .generate()
        .expect("bindgen on the HSA headers");
    let out = PathBuf::from(env::var("OUT_DIR").unwrap()).join("hsa_sys.rs");
    b.write_to_file(out).expect("write bindings");
}
