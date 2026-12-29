//! Zero-dependency chunk visualizer for terminal (24-bit ANSI) and standalone HTML.

use std::fmt::Write as _;
use std::path::Path;

use crate::{Chunk, Error, Result};

const PASTEL: &[&str] = &[
    "#FFADAD", "#FFD6A5", "#FDFFB6", "#CAFFBF", "#9BF6FF", "#A0C4FF", "#BDB2FF", "#FFC6FF",
];

const TIKTOKENIZER: &[&str] = &[
    "#bae6fc", "#fde68a", "#bbf7d0", "#fed7aa", "#a5f3fc", "#e5e7eb", "#eee2fd", "#e4f9c0",
    "#fecdd3",
];

const OCEAN_BREEZE: &[&str] = &["#E0FFFF", "#B0E0E6", "#ADD8E6", "#87CEEB", "#4682B4"];

const TIKTOKENIZER_DARK: &[&str] = &[
    "#2A4E66", "#80662A", "#2A6648", "#66422A", "#2A4A66", "#3A3D40", "#55386E", "#3A6640",
    "#66353B",
];

const PASTEL_DARK: &[&str] = &[
    "#5C2E2E", "#5C492E", "#4F5C2E", "#2E5C4F", "#2E3F5C", "#3A3A3A", "#4F2E5C", "#2E5C3F",
];

const MIDNIGHT: &[&str] = &["#00008B", "#483D8B", "#2F4F4F", "#191970"];

const HIPPO_FAVICON_DATA_URI: &str = "data:image/svg+xml;utf8,%3Csvg%20xmlns%3D%22http%3A%2F%2Fwww.w3.org%2F2000%2Fsvg%22%20viewBox%3D%220%200%20100%20100%22%3E%3Ctext%20x%3D%2250%22%20y%3D%2255%22%20font-size%3D%2290%22%20text-anchor%3D%22middle%22%20dominant-baseline%3D%22middle%22%3E%F0%9F%A6%9B%3C%2Ftext%3E%3C%2Fsvg%3E";

/// Visualizes chunks as colored ANSI terminal output or standalone HTML.
#[derive(Debug, Clone)]
pub struct Visualizer {
    colors: Vec<(u8, u8, u8)>,
    dark: bool,
}

impl Default for Visualizer {
    fn default() -> Self {
        Self::new()
    }
}

impl Visualizer {
    /// Create a visualizer with the default `"pastel"` theme.
    pub fn new() -> Self {
        Self::from_theme("pastel").expect("built-in pastel theme is valid")
    }

    /// Create a visualizer from a named theme:
    /// `"pastel"`, `"tiktokenizer"`, `"ocean_breeze"`,
    /// `"pastel_dark"`, `"tiktokenizer_dark"`, or `"midnight"`.
    pub fn from_theme(name: &str) -> Result<Self> {
        let (palette, dark) = match name {
            "pastel" => (PASTEL, false),
            "tiktokenizer" => (TIKTOKENIZER, false),
            "ocean_breeze" => (OCEAN_BREEZE, false),
            "pastel_dark" => (PASTEL_DARK, true),
            "tiktokenizer_dark" => (TIKTOKENIZER_DARK, true),
            "midnight" => (MIDNIGHT, true),
            other => {
                return Err(Error::Config(format!(
                    "unknown visualizer theme '{other}'; expected one of: pastel, tiktokenizer, ocean_breeze, pastel_dark, tiktokenizer_dark, midnight"
                )));
            }
        };
        let colors = palette
            .iter()
            .map(|h| parse_hex(h))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { colors, dark })
    }

    /// Create a visualizer from a custom list of hex colors (e.g. `["#FFADAD", "#A0C4FF"]`).
    pub fn from_colors<S: AsRef<str>>(hex_colors: &[S], dark: bool) -> Result<Self> {
        if hex_colors.is_empty() {
            return Err(Error::Config(
                "visualizer color palette must not be empty".into(),
            ));
        }
        let colors = hex_colors
            .iter()
            .map(|h| parse_hex(h.as_ref()))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { colors, dark })
    }

    /// Render chunks with 24-bit ANSI background colors (darkened on overlaps).
    pub fn render_ansi(&self, chunks: &[Chunk<'_>], full_text: Option<&str>) -> String {
        if chunks.is_empty() {
            return String::new();
        }
        let owned;
        let text = match full_text {
            Some(t) => t,
            None => {
                owned = reconstruct(chunks);
                &owned
            }
        };
        let segments = sweep_segments(text, chunks);
        let fg = if self.dark {
            (255u8, 255u8, 255u8)
        } else {
            (30u8, 30u8, 30u8)
        };
        let mut out = String::with_capacity(text.len() + segments.len() * 32);
        for seg in segments {
            let slice = &text[seg.start..seg.end];
            if slice.is_empty() {
                continue;
            }
            if let Some(primary) = seg.primary {
                let base = self.colors[primary % self.colors.len()];
                let (r, g, b) = if seg.overlap {
                    darken(base, 0.65)
                } else {
                    base
                };
                // Apply color line-by-line so background doesn't bleed across terminal newlines.
                for (idx, line) in slice.split('\n').enumerate() {
                    if idx > 0 {
                        out.push('\n');
                    }
                    if !line.is_empty() {
                        let _ = write!(
                            out,
                            "\x1b[38;2;{};{};{};48;2;{};{};{}m{}\x1b[0m",
                            fg.0, fg.1, fg.2, r, g, b, line
                        );
                    }
                }
            } else {
                out.push_str(slice);
            }
        }
        out
    }

    /// Render chunks as a standalone, self-contained HTML page with hover tooltips.
    pub fn render_html(
        &self,
        chunks: &[Chunk<'_>],
        full_text: Option<&str>,
        title: &str,
    ) -> String {
        let owned;
        let text = match full_text {
            Some(t) => t,
            None => {
                owned = reconstruct(chunks);
                &owned
            }
        };
        let segments = sweep_segments(text, chunks);
        let mut body = String::with_capacity(text.len() + segments.len() * 64);
        for seg in segments {
            let slice = &text[seg.start..seg.end];
            if slice.is_empty() {
                continue;
            }
            if let Some(primary) = seg.primary {
                let base = self.colors[primary % self.colors.len()];
                let rgb = if seg.overlap {
                    darken(base, 0.65)
                } else {
                    base
                };
                let ch = &chunks[primary];
                let overlap_note = if seg.overlap { " (Overlap)" } else { "" };
                let _ = write!(
                    body,
                    "<span style=\"background-color:#{:02x}{:02x}{:02x};\" title=\"Chunk {} | {}..{} | {} tokens{}\">",
                    rgb.0, rgb.1, rgb.2, primary, ch.start, ch.end, ch.token_count, overlap_note
                );
                escape_html(slice, &mut body);
                body.push_str("</span>");
            } else {
                escape_html(slice, &mut body);
            }
        }

        let (body_bg, box_bg, fg, footer_bg, border) = if self.dark {
            ("#121212", "#1E1E1E", "#FFFFFF", "#181818", "#2C2C2C")
        } else {
            ("#F0F2F5", "#FFFFFF", "#333333", "#F0F2F5", "#EEEEEE")
        };

        let mut escaped_title = String::with_capacity(title.len());
        escape_html(title, &mut escaped_title);

        format!(
            "<!DOCTYPE html>\n\
<html lang=\"en\">\n\
<head>\n\
<meta charset=\"UTF-8\">\n\
<meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\">\n\
<title>{escaped_title}</title>\n\
<link rel=\"icon\" type=\"image/svg+xml\" href=\"{HIPPO_FAVICON_DATA_URI}\">\n\
<style>\n\
body{{font-family:-apple-system,BlinkMacSystemFont,\"Segoe UI\",Roboto,Helvetica,Arial,sans-serif;line-height:1.6;margin:0;background:{body_bg};color:{fg};display:flex;flex-direction:column;min-height:100vh}}\n\
.content-box{{max-width:900px;width:calc(100% - 32px);margin:30px auto;padding:28px 24px;background:{box_bg};border-radius:10px;box-shadow:0 2px 12px rgba(0,0,0,.1);box-sizing:border-box}}\n\
.text-display{{white-space:pre-wrap;word-wrap:break-word;font-family:\"SFMono-Regular\",Consolas,\"Liberation Mono\",Menlo,monospace;font-size:.95em}}\n\
.text-display span{{border-radius:3px;padding:.08em 0;cursor:help}}\n\
footer{{text-align:center;margin-top:auto;padding:14px 0;font-size:.82em;color:#888;border-top:1px solid {border};background:{footer_bg}}}\n\
footer a{{color:inherit;text-decoration:none}}footer a:hover{{text-decoration:underline}}\n\
</style>\n\
</head>\n\
<body>\n\
<div class=\"content-box\"><div class=\"text-display\">{body}</div></div>\n\
<footer>Made with 🤎 by <a href=\"https://github.com/feyninc/chonkie\" target=\"_blank\" rel=\"noopener noreferrer\">🦛 Chonkie</a></footer>\n\
</body>\n\
</html>\n"
        )
    }

    /// Save the HTML visualization to `path` (appending `.html` if missing).
    pub fn save_html(
        &self,
        path: impl AsRef<Path>,
        chunks: &[Chunk<'_>],
        full_text: Option<&str>,
        title: &str,
    ) -> std::io::Result<()> {
        let mut p = path.as_ref().to_path_buf();
        if p.extension().and_then(|e| e.to_str()) != Some("html") {
            let mut s = p.into_os_string();
            s.push(".html");
            p = s.into();
        }
        let html = self.render_html(chunks, full_text, title);
        std::fs::write(&p, html)?;
        Ok(())
    }
}

struct Segment {
    start: usize,
    end: usize,
    primary: Option<usize>,
    overlap: bool,
}

fn sweep_segments(text: &str, chunks: &[Chunk<'_>]) -> Vec<Segment> {
    let n = text.len();
    let mut events: Vec<(usize, i8, usize)> = Vec::with_capacity(chunks.len() * 2);
    for (id, c) in chunks.iter().enumerate() {
        let s = c.start.min(n);
        let e = c.end.min(n);
        if s < e && text.is_char_boundary(s) && text.is_char_boundary(e) {
            events.push((s, 1, id));
            events.push((e, -1, id));
        }
    }
    events.sort_unstable();

    let mut active: Vec<usize> = Vec::new();
    let mut out = Vec::new();
    let mut pos = 0usize;

    for (idx, kind, id) in events {
        if idx > pos {
            let primary = active.iter().copied().min();
            out.push(Segment {
                start: pos,
                end: idx,
                primary,
                overlap: active.len() > 1,
            });
            pos = idx;
        }
        if kind == 1 {
            active.push(id);
        } else if let Some(p) = active.iter().position(|&x| x == id) {
            active.swap_remove(p);
        }
    }
    if pos < n {
        let primary = active.iter().copied().min();
        out.push(Segment {
            start: pos,
            end: n,
            primary,
            overlap: active.len() > 1,
        });
    }
    out
}

fn reconstruct(chunks: &[Chunk<'_>]) -> String {
    let mut sorted: Vec<&Chunk<'_>> = chunks.iter().collect();
    sorted.sort_by_key(|c| c.start);
    let mut out = String::new();
    let mut last_end = 0usize;
    for c in sorted {
        if c.start >= last_end {
            out.push_str(c.text);
            last_end = c.end;
        } else if c.end > last_end {
            let skip = last_end - c.start;
            if skip < c.text.len() && c.text.is_char_boundary(skip) {
                out.push_str(&c.text[skip..]);
            }
            last_end = c.end;
        }
    }
    out
}

fn parse_hex(s: &str) -> Result<(u8, u8, u8)> {
    let h = s.strip_prefix('#').unwrap_or(s);
    if h.len() == 6 {
        let r = u8::from_str_radix(&h[0..2], 16)
            .map_err(|_| Error::Config(format!("invalid hex color '{s}'")))?;
        let g = u8::from_str_radix(&h[2..4], 16)
            .map_err(|_| Error::Config(format!("invalid hex color '{s}'")))?;
        let b = u8::from_str_radix(&h[4..6], 16)
            .map_err(|_| Error::Config(format!("invalid hex color '{s}'")))?;
        return Ok((r, g, b));
    }
    if h.len() == 3 {
        let d = |i| {
            u8::from_str_radix(&h[i..i + 1], 16)
                .map(|v| v * 17)
                .map_err(|_| Error::Config(format!("invalid hex color '{s}'")))
        };
        return Ok((d(0)?, d(1)?, d(2)?));
    }
    Err(Error::Config(format!("invalid hex color '{s}'")))
}

fn darken((r, g, b): (u8, u8, u8), factor: f32) -> (u8, u8, u8) {
    (
        ((r as f32) * factor).round() as u8,
        ((g as f32) * factor).round() as u8,
        ((b as f32) * factor).round() as u8,
    )
}

fn escape_html(s: &str, out: &mut String) {
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            c => out.push(c),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Overlap, TokenChunker, Tokenizer};

    #[test]
    fn renders_ansi_and_html_with_overlap() {
        let text = "Hello <world> & friends!\nSecond line here.";
        let mut tc = TokenChunker::new(Tokenizer::characters())
            .chunk_size(14)
            .chunk_overlap(Overlap::Tokens(4));
        let chunks = tc.chunk(text).unwrap();

        let viz = Visualizer::new();
        let ansi = viz.render_ansi(&chunks, Some(text));
        assert!(ansi.contains("\x1b[38;2;"));
        assert!(ansi.contains("Hello <wor"));
        assert!(ansi.contains("ld>"));

        let html = viz.render_html(&chunks, Some(text), "Demo <Title>");
        assert!(html.contains("<title>Demo &lt;Title&gt;</title>"));
        assert!(html.contains("&lt;wor"));
        assert!(html.contains("&gt;"));
        assert!(html.contains("&amp;"));
        assert!(html.contains("(Overlap)"));
        assert!(html.contains("data:image/svg+xml"));

        // Auto-reconstruction when full_text is None matches full_text bit-for-bit
        assert_eq!(viz.render_html(&chunks, None, "Demo <Title>"), html);
    }

    #[test]
    fn custom_colors_and_dark_theme() {
        let text = "abcdef";
        let chunks = vec![Chunk::new(text, 0, 3, 3), Chunk::new(text, 3, 6, 3)];
        let dark = Visualizer::from_theme("pastel_dark").unwrap();
        assert!(
            dark.render_html(&chunks, Some(text), "Dark")
                .contains("#121212")
        );

        let custom = Visualizer::from_colors(&["#f00", "#00ff00"], false).unwrap();
        let html = custom.render_html(&chunks, Some(text), "Custom");
        assert!(html.contains("#ff0000"));
        assert!(html.contains("#00ff00"));

        assert!(Visualizer::from_theme("nope").is_err());
        assert!(Visualizer::from_colors::<&str>(&[], false).is_err());
    }
}
