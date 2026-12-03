//! Antworten der Modelle sind meist Markdown. Dieses Modul liest den Teil
//! davon, der in Chat-Antworten ständig vorkommt (Überschriften, Absätze,
//! Listen, Code-Blöcke, fett, kursiv, `Code`), und zeigt ihn mit den
//! Textbausteinen von Craft. Alles andere bleibt als Text stehen, wie es kam;
//! Tabellen erscheinen in fester Schrittweite, damit ihre Spalten lesbar bleiben.
//!
//! Der Text darf mitten im Satz enden: Während eine Antwort einläuft, ist ein
//! Code-Block oder eine Auszeichnung oft noch offen.

use craft::theme::TypeRole;
use craft::ui::contract::{Gap, Pad, Props as _, Show as _, ShowContainer as _};
use craft::ui::display::{Shade, Text};
use craft::behavior::ColumnWidth;
use craft::ui::layout::GridFit;
use craft::ui::layout_components::{Grid, Stack};
use craft::ui::style::{Span, SurfaceKind};
use craft::ui::text::SelectableText;
use egui::Ui;

/// Ein Listenpunkt: sein Zeichen, daneben der Text über die übrige Breite.
const ITEM: [ColumnWidth; 2] = [ColumnWidth::Content, ColumnWidth::fill(1.0)];

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Inline {
    pub text: String,
    pub strong: bool,
    pub italic: bool,
    pub code: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Block {
    /// Überschrift mit ihrer Ebene (1–6).
    Heading(u8, Vec<Inline>),
    Paragraph(Vec<Inline>),
    /// Listenpunkt mit seinem Zeichen („•“ oder „3.“).
    Item(String, Vec<Inline>),
    /// Code-Block oder Tabelle: Zeilen, wie sie kamen.
    Code(String),
}

pub fn parse(src: &str) -> Vec<Block> {
    let mut blocks = Vec::new();
    let mut paragraph: Vec<&str> = Vec::new();
    let mut lines = src.lines().peekable();
    fn flush(paragraph: &mut Vec<&str>, blocks: &mut Vec<Block>) {
        if !paragraph.is_empty() {
            blocks.push(Block::Paragraph(inlines(&paragraph.join(" "))));
            paragraph.clear();
        }
    }
    while let Some(line) = lines.next() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("```") {
            flush(&mut paragraph, &mut blocks);
            let _language = rest;
            let mut code = Vec::new();
            // Ohne schließende Zeile reicht der Block bis zum Ende.
            for l in lines.by_ref() {
                if l.trim().starts_with("```") {
                    break;
                }
                code.push(l);
            }
            blocks.push(Block::Code(code.join("\n")));
        } else if trimmed.is_empty() {
            flush(&mut paragraph, &mut blocks);
        } else if trimmed.starts_with('|') {
            flush(&mut paragraph, &mut blocks);
            let mut table = vec![trimmed];
            while let Some(next) = lines.peek().map(|l| l.trim()).filter(|l| l.starts_with('|')) {
                table.push(next);
                lines.next();
            }
            blocks.push(Block::Code(table.join("\n")));
        } else if let Some((level, text)) = heading(trimmed) {
            flush(&mut paragraph, &mut blocks);
            blocks.push(Block::Heading(level, inlines(text)));
        } else if let Some((marker, text)) = item(trimmed) {
            flush(&mut paragraph, &mut blocks);
            blocks.push(Block::Item(marker, inlines(text)));
        } else {
            paragraph.push(trimmed);
        }
    }
    flush(&mut paragraph, &mut blocks);
    blocks
}

fn heading(line: &str) -> Option<(u8, &str)> {
    let level = line.bytes().take_while(|b| *b == b'#').count();
    let rest = &line[level..];
    ((1..=6).contains(&level) && rest.starts_with(' ')).then(|| (level as u8, rest.trim()))
}

fn item(line: &str) -> Option<(String, &str)> {
    for bullet in ["- ", "* ", "+ "] {
        if let Some(rest) = line.strip_prefix(bullet) {
            return Some(("•".into(), rest.trim()));
        }
    }
    let digits = line.bytes().take_while(u8::is_ascii_digit).count();
    let rest = &line[digits..];
    if (1..=3).contains(&digits) && (rest.starts_with(". ") || rest.starts_with(") ")) {
        return Some((format!("{}.", &line[..digits]), rest[2..].trim()));
    }
    None
}

/// Zerlegt eine Zeile in Stücke gleicher Auszeichnung.
pub fn inlines(src: &str) -> Vec<Inline> {
    let chars: Vec<char> = src.chars().collect();
    let mut out: Vec<Inline> = Vec::new();
    let mut cur = Inline::default();
    let mut i = 0;
    let push = |cur: &mut Inline, out: &mut Vec<Inline>| {
        if !cur.text.is_empty() {
            out.push(cur.clone());
            cur.text.clear();
        }
    };
    while i < chars.len() {
        let c = chars[i];
        let next = chars.get(i + 1).copied();
        if c == '`' {
            push(&mut cur, &mut out);
            cur.code = !cur.code;
            i += 1;
        } else if cur.code {
            cur.text.push(c);
            i += 1;
        } else if c == '*' && next == Some('*') {
            push(&mut cur, &mut out);
            cur.strong = !cur.strong;
            i += 2;
        } else if c == '*' && (cur.italic || next.is_some_and(|n| !n.is_whitespace())) {
            // Ein Stern mit Leerzeichen dahinter ist ein Malzeichen, kein Beginn.
            push(&mut cur, &mut out);
            cur.italic = !cur.italic;
            i += 1;
        } else {
            cur.text.push(c);
            i += 1;
        }
    }
    push(&mut cur, &mut out);
    out
}

fn plain(inlines: &[Inline]) -> String {
    inlines.iter().map(|i| i.text.as_str()).collect()
}

fn spans(inlines: &[Inline]) -> Vec<Span<'_>> {
    inlines
        .iter()
        .map(|i| {
            let mut span = Span::new(i.text.as_str());
            if i.strong {
                span = span.strong();
            }
            if i.italic {
                span = span.italic();
            }
            if i.code {
                span = span.mono();
            }
            span
        })
        .collect()
}

/// Zeigt `src` als formatierten, markierbaren Text.
pub fn show(ui: &mut Ui, salt: impl egui::AsIdSalt, src: &str) {
    let blocks = parse(src);
    Stack::new().fill_width().gap(Gap::Stack).id_salt(salt).show(ui, |ui, _| {
        for (n, block) in blocks.iter().enumerate() {
            match block {
                Block::Heading(level, text) => {
                    let role = if *level <= 2 { TypeRole::Heading } else { TypeRole::BodyStrong };
                    Text::new(plain(text)).role(role).id_salt(n).show(ui);
                }
                Block::Paragraph(text) => {
                    SelectableText::spans("Absatz", spans(text)).multiline().id_salt(n).show(ui);
                }
                Block::Item(marker, text) => {
                    // Als Raster, damit das Zeichen an der ersten Zeile steht, wenn der Punkt umbricht.
                    Grid::new(&ITEM).fit(GridFit::Fixed).fill_width().gap(Gap::Item).id_salt(n).show(ui, |ui, _| {
                        Text::new(marker.clone()).shade(Shade::Muted).show(ui);
                        Stack::new().fill_width().show(ui, |ui, _| {
                            SelectableText::spans("Listenpunkt", spans(text)).multiline().show(ui);
                        });
                    });
                }
                Block::Code(code) => {
                    Stack::new().fill_width().surface(SurfaceKind::Sunken).pad(Pad::Regular).id_salt(n).show(ui, |ui, _| {
                        SelectableText::new("Code", code).multiline().mono().show(ui);
                    });
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texts(inlines: &[Inline]) -> Vec<(&str, bool, bool, bool)> {
        inlines.iter().map(|i| (i.text.as_str(), i.strong, i.italic, i.code)).collect()
    }

    #[test]
    fn inline_marks() {
        assert_eq!(
            texts(&inlines("mit **weniger Bits**, *etwa* `Q4_K_M`.")),
            vec![
                ("mit ", false, false, false),
                ("weniger Bits", true, false, false),
                (", ", false, false, false),
                ("etwa", false, true, false),
                (" ", false, false, false),
                ("Q4_K_M", false, false, true),
                (".", false, false, false),
            ]
        );
        // Ein Malzeichen bleibt stehen, Sterne im Code auch.
        assert_eq!(texts(&inlines("2 * 3 und `a*b`")), vec![("2 * 3 und ", false, false, false), ("a*b", false, false, true)]);
    }

    #[test]
    fn blocks() {
        let src = "# Titel\n\nErste Zeile\nzweite Zeile\n\n- eins\n2. zwei\n\n```rust\nlet a = 1;\n```\n| a | b |\n|---|---|\nEnde";
        let b = parse(src);
        assert_eq!(b.len(), 7);
        assert!(matches!(&b[0], Block::Heading(1, t) if plain(t) == "Titel"));
        assert!(matches!(&b[1], Block::Paragraph(t) if plain(t) == "Erste Zeile zweite Zeile"));
        assert!(matches!(&b[2], Block::Item(m, t) if m == "•" && plain(t) == "eins"));
        assert!(matches!(&b[3], Block::Item(m, t) if m == "2." && plain(t) == "zwei"));
        assert_eq!(b[4], Block::Code("let a = 1;".into()));
        assert_eq!(b[5], Block::Code("| a | b |\n|---|---|".into()));
        assert!(matches!(&b[6], Block::Paragraph(t) if plain(t) == "Ende"));
    }

    #[test]
    fn open_code_block_runs_to_the_end() {
        assert_eq!(parse("Text\n```\nlet a"), vec![Block::Paragraph(inlines("Text")), Block::Code("let a".into())]);
    }
}
