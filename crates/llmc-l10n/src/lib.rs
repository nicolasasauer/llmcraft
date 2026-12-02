//! LLM Craft's interface text.
//!
//! Text is written in English in the code and looked up here; English is the
//! key. Translations come from catalogs (`locales/<code>/llmcraft.tsv` in this
//! crate, and the suite's craft-i18n checkout when the build has one). A text
//! without a translation shows in English.
//!
//! ```
//! use llmc_l10n::{f, t};
//! let label = t("Models");
//! let line = f("{n} of {total}", &[("n", "3"), ("total", "7")]);
//! # let _ = (label, line);
//! ```

use craft_i18n::{I18n, Lang};
use std::sync::{LazyLock, PoisonError, RwLock};

include!(concat!(env!("OUT_DIR"), "/craft_i18n.rs"));

static I18N: LazyLock<I18n> = LazyLock::new(|| {
    let (i18n, problems) = I18n::new(CRAFT_I18N, CRAFT_I18N_OFFERED);
    for p in &problems {
        log::warn!("translation catalog: {p}");
    }
    i18n
});

static CURRENT: RwLock<Option<Lang>> = RwLock::new(None);

fn current() -> Lang {
    let set = *CURRENT.read().unwrap_or_else(PoisonError::into_inner);
    set.unwrap_or_else(|| I18N.system_lang())
}

/// Sets the interface language: `auto` follows the system, otherwise a code
/// such as `de` or `en`. Returns `false` for a code no catalog is offered for;
/// the language then stays as it was.
pub fn set_language(code: &str) -> bool {
    let lang = match code.trim() {
        "" | "auto" => None,
        "en" => Some(Lang::EN),
        other => match I18N.from_code(other) {
            Some(l) => Some(l),
            None => return false,
        },
    };
    *CURRENT.write().unwrap_or_else(PoisonError::into_inner) = lang;
    true
}

/// The code of the language in use, e.g. `de`.
pub fn language() -> String {
    I18N.code(current()).to_string()
}

/// The languages on offer, as (code, name in that language), English first.
pub fn languages() -> Vec<(String, String)> {
    I18N.languages().into_iter().map(|l| (I18N.code(l).to_string(), I18N.name(l).to_string())).collect()
}

/// `source` in the interface language, or `source` itself.
pub fn t(source: &'static str) -> &'static str {
    I18N.t(current(), source)
}

/// `source` with a disambiguating context, for a word that needs two translations.
pub fn tc(context: &str, source: &'static str) -> &'static str {
    I18N.tc(current(), context, source)
}

/// The translation of `template` with its `{name}` placeholders filled, for the
/// interface: a value in another writing direction cannot reorder the sentence.
pub fn f(template: &'static str, args: &[(&str, &str)]) -> String {
    craft_i18n::fmt(t(template), args)
}

/// Like [`f`], for text that leaves the interface (a terminal, a log, a file):
/// without the invisible direction marks.
pub fn fp(template: &'static str, args: &[(&str, &str)]) -> String {
    craft_i18n::fmt_plain(t(template), args)
}

/// What is wrong with the embedded catalogs, one line each. Empty when all is well.
pub fn catalog_problems() -> Vec<String> {
    I18N.check_all()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A row with a typo (a lost placeholder, a missing tab) is skipped at run time and the text
    /// then shows in English; this is where that gets noticed.
    #[test]
    fn the_catalogs_have_no_bad_rows() {
        assert_eq!(catalog_problems(), Vec::<String>::new());
    }

    #[test]
    fn german_is_offered_and_an_unknown_language_is_refused() {
        assert!(languages().iter().any(|(code, _)| code == "de"));
        assert!(!set_language("xx-not-a-language"));
    }
}
