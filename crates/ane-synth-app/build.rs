fn main() {
    cc::Build::new()
        .file("objc/bench_coreml.m")
        .flag("-fobjc-arc")
        .flag("-framework")
        .flag("Foundation")
        .flag("-framework")
        .flag("CoreML")
        .compile("bench_coreml");

    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=framework=CoreML");
    println!("cargo:rustc-link-lib=framework=Accelerate");
}
