fn main() {
    #[cfg(target_os = "macos")]
    {
        println!("cargo:rerun-if-changed=objc/bridge.m");
        cc::Build::new()
            .file("objc/bridge.m")
            .flag("-fobjc-arc")
            .flag("-fmodules")
            .flag("-O3")
            .include("/usr/include")
            .compile("ane_bridge_objc");

        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rustc-link-lib=framework=IOSurface");
        println!("cargo:rustc-link-lib=framework=CoreML");
        println!("cargo:rustc-link-lib=dylib=objc");
        println!("cargo:rustc-link-lib=dylib=dl");
    }
}
