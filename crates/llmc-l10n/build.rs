//! Embeds the translation catalogs: the ones in `locales/` of this crate, merged
//! with a craft-i18n checkout when `CRAFT_I18N_DIR` names one.

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=locales");
    if let Err(e) = craft_i18n_build::Catalogs::new("llmcraft").app_dir("locales").write("craft_i18n.rs") {
        println!("cargo::error={e}");
    }
}
