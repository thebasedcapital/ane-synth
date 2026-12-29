fn main() {
    #[cfg(target_os = "macos")]
    {
        println!("cargo:rerun-if-changed=objc/bench_coreml.m");
        cc::Build::new()
            .file("objc/bench_coreml.m")
            .flag("-fobjc-arc")
            .flag("-O3")
            .compile("bench_coreml_objc");

        println!("cargo:rustc-link-lib=framework=CoreML");
        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rustc-link-lib=framework=Accelerate");
    }
}
