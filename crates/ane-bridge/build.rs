fn main() {
    cc::Build::new()
        .file("objc/bridge.m")
        .flag("-fobjc-arc")
        .flag("-fmodules")
        .include("/usr/include")
        .compile("ane_bridge_objc");

    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=framework=IOSurface");
    println!("cargo:rustc-link-lib=framework=CoreML");
    println!("cargo:rustc-link-lib=dylib=objc");
    println!("cargo:rustc-link-lib=dylib=dl");
}
