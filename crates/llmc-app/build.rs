//! Bettet unter Windows das App-Icon (den Raben) und die Versionsangaben in
//! `llmcraft.exe` ein: Taskleiste, Startmenü, Explorer und Alt-Tab zeigen es.

fn main() {
    println!("cargo:rerun-if-changed=../../assets/app-icon/llmcraft.ico");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    #[cfg(windows)]
    {
        let mut res = winresource::WindowsResource::new();
        res.set_icon("../../assets/app-icon/llmcraft.ico");
        res.set("ProductName", "LLM Craft");
        res.set("FileDescription", "LLM Craft");
        if let Err(e) = res.compile() {
            println!("cargo:warning=App-Icon nicht eingebettet: {e}");
        }
    }
}
