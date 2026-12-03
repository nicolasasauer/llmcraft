//! HTML schlicht in Text umwandeln.
//!
//! Kein vollständiger Parser: Tags fallen weg, Blockelemente werden zu
//! Zeilenumbrüchen, der Inhalt von `script`, `style`, `noscript`, `template`,
//! `svg`, `iframe` und `head` (bis auf den Titel) verschwindet ganz. Häufige
//! Entitäten werden aufgelöst. Das reicht, um einem Modell den Text einer Seite
//! zu geben.

/// Elemente, deren Inhalt nie Text der Seite ist.
const SKIP: &[&str] = &["script", "style", "noscript", "template", "svg", "iframe", "object", "canvas"];

/// Elemente, die eine neue Zeile beginnen.
const BLOCK: &[&str] = &[
    "p", "div", "br", "li", "ul", "ol", "tr", "table", "section", "article", "header", "footer", "nav", "aside",
    "main", "h1", "h2", "h3", "h4", "h5", "h6", "pre", "blockquote", "hr", "dt", "dd", "dl", "figure", "figcaption",
    "form", "title",
];

/// Titel aus `<title>`, falls vorhanden.
pub fn title(html: &str) -> Option<String> {
    let lower = html.to_ascii_lowercase();
    let start = lower.find("<title")?;
    let open_end = start + lower[start..].find('>')? + 1;
    let close = open_end + lower[open_end..].find("</title")?;
    let t = collapse(&decode_entities(&html[open_end..close]));
    (!t.is_empty()).then_some(t)
}

/// Text der Seite ohne Tags, Skripte und Stile.
pub fn to_text(html: &str) -> String {
    let mut out = String::with_capacity(html.len() / 2);
    let lower = html.to_ascii_lowercase();
    let bytes = html.as_bytes();
    let mut i = 0;
    let mut text_start = 0;
    while i < bytes.len() {
        if bytes[i] != b'<' {
            i += 1;
            continue;
        }
        out.push_str(&html[text_start..i]);
        // Kommentar
        if lower[i..].starts_with("<!--") {
            i = lower[i + 4..].find("-->").map(|p| i + 4 + p + 3).unwrap_or(bytes.len());
            text_start = i;
            continue;
        }
        let Some(rel_end) = tag_end(&html[i..]) else {
            // Unvollständiges Tag am Ende: Rest verwerfen.
            text_start = bytes.len();
            break;
        };
        let end = i + rel_end + 1;
        let name = tag_name(&lower[i + 1..end - 1]);
        let closing = lower[i + 1..].starts_with('/');
        if !closing && SKIP.contains(&name.as_str()) {
            // Bis zum schließenden Tag überspringen.
            let close = format!("</{name}");
            i = lower[end..]
                .find(&close)
                .and_then(|p| tag_end(&html[end + p..]).map(|q| end + p + q + 1))
                .unwrap_or(bytes.len());
        } else if !closing && name == "head" {
            // Kopf überspringen; der Titel kommt getrennt über `title()`.
            i = lower[end..].find("</head").map(|p| end + p).unwrap_or(end);
        } else {
            if BLOCK.contains(&name.as_str()) {
                out.push('\n');
            } else if name == "td" || name == "th" {
                out.push('\t');
            }
            i = end;
        }
        text_start = i;
    }
    if text_start < bytes.len() {
        out.push_str(&html[text_start..]);
    }
    tidy(&decode_entities(&out))
}

/// Ende eines Tags (Index von `>`), mit Rücksicht auf Anführungszeichen.
fn tag_end(s: &str) -> Option<usize> {
    let mut quote: Option<u8> = None;
    for (k, &b) in s.as_bytes().iter().enumerate().skip(1) {
        match quote {
            Some(q) if b == q => quote = None,
            Some(_) => {}
            None if b == b'"' || b == b'\'' => quote = Some(b),
            None if b == b'>' => return Some(k),
            None => {}
        }
    }
    None
}

fn tag_name(inner: &str) -> String {
    inner
        .trim_start_matches(['/', '!', '?'])
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '-')
        .collect()
}

fn decode_entities(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(pos) = rest.find('&') {
        out.push_str(&rest[..pos]);
        rest = &rest[pos..];
        // Bytes statt Zeichen zählen: Ein Schnitt mitten in UTF-8 wäre ein Fehler.
        let semi = rest.as_bytes().iter().take(12).position(|&b| b == b';');
        let decoded = semi.and_then(|e| entity(&rest[1..e]).map(|c| (c, e + 1)));
        match decoded {
            Some((c, len)) => {
                out.push(c);
                rest = &rest[len..];
            }
            None => {
                out.push('&');
                rest = &rest[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

fn entity(name: &str) -> Option<char> {
    if let Some(num) = name.strip_prefix('#') {
        let code = match num.strip_prefix(['x', 'X']) {
            Some(hex) => u32::from_str_radix(hex, 16).ok()?,
            None => num.parse().ok()?,
        };
        return char::from_u32(code).filter(|c| *c != '\0');
    }
    Some(match name {
        "amp" => '&',
        "lt" => '<',
        "gt" => '>',
        "quot" => '"',
        "apos" => '\'',
        "nbsp" => ' ',
        "shy" => '\u{AD}',
        "ndash" => '–',
        "mdash" => '—',
        "hellip" => '…',
        "laquo" => '«',
        "raquo" => '»',
        "bdquo" => '„',
        "ldquo" => '“',
        "rdquo" => '”',
        "lsquo" => '‘',
        "rsquo" => '’',
        "sbquo" => '‚',
        "copy" => '©',
        "reg" => '®',
        "euro" => '€',
        "auml" => 'ä',
        "ouml" => 'ö',
        "uuml" => 'ü',
        "Auml" => 'Ä',
        "Ouml" => 'Ö',
        "Uuml" => 'Ü',
        "szlig" => 'ß',
        _ => return None,
    })
}

fn collapse(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Leerraum je Zeile zusammenfassen, leere Zeilen weglassen.
fn tidy(s: &str) -> String {
    s.lines().map(collapse).filter(|l| !l.is_empty()).collect::<Vec<_>>().join("
")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drops_scripts_styles_and_tags() {
        let html = r#"<!doctype html><html><head><title>Hallo &amp; Welt</title><style>body{color:red}</style>
            <script>alert("<p>nein</p>")</script></head>
            <body><h1>Überschrift</h1><p>Erster&nbsp;Absatz mit <a href="/x?a=1&b=2">Link</a>.</p>
            <!-- Kommentar <p>auch nicht</p> -->
            <script type="text/javascript">var x = "</div>";</script>
            <noscript>Bitte JS</noscript><div>Zweiter<br>Teil &#252;ber &#x263A;</div></body></html>"#;
        let text = to_text(html);
        assert_eq!(text, "Überschrift\nErster Absatz mit Link.\nZweiter\nTeil über ☺");
        assert_eq!(title(html).as_deref(), Some("Hallo & Welt"));
    }

    #[test]
    fn quotes_in_attributes_do_not_end_tags() {
        assert_eq!(to_text(r#"<p title="a > b">Text</p>"#), "Text");
    }

    #[test]
    fn unknown_entities_and_broken_tags_survive() {
        assert_eq!(to_text("A &foo; B & C <b"), "A &foo; B & C");
        assert_eq!(to_text("Ä &Über &#xZZ; ü"), "Ä &Über &#xZZ; ü");
        assert_eq!(to_text("<SCRIPT>x</SCRIPT>sichtbar"), "sichtbar");
    }
}
