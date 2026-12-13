//! Apple-inspired dark glass theme + embedded Inter (OFL) fonts.

use eframe::egui::{
    self, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Frame, Margin,
    RichText, Shadow, Stroke, Style, TextStyle, Visuals,
};
use std::sync::Arc;

/// Inter Regular (OFL) — body + tabular numeric labels.
pub static INTER_REGULAR: &[u8] = include_bytes!("../assets/fonts/Inter-Regular.ttf");
/// Inter SemiBold (OFL) — headings + section labels.
pub static INTER_SEMIBOLD: &[u8] = include_bytes!("../assets/fonts/Inter-SemiBold.ttf");

pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(0xF5, 0xF5, 0xF7);
pub const TEXT_SECONDARY: Color32 = Color32::from_rgb(0xA1, 0xA1, 0xA6);
pub const ACCENT: Color32 = Color32::from_rgb(0x0A, 0x84, 0xFF);
pub const AXIS_X: Color32 = Color32::from_rgb(0xFF, 0x45, 0x3A);
pub const AXIS_Y: Color32 = Color32::from_rgb(0x30, 0xD1, 0x58);
pub const AXIS_Z: Color32 = Color32::from_rgb(0x0A, 0x84, 0xFF);

// Premultiplied equivalents of rgba(30,30,32,0.80/0.88) and white hairline.
pub const GLASS_FILL: Color32 = Color32::from_rgba_premultiplied(24, 24, 26, 204);
pub const GLASS_FILL_SOLID: Color32 = Color32::from_rgba_premultiplied(26, 26, 28, 224);
pub const HAIRLINE: Color32 = Color32::from_rgba_premultiplied(28, 28, 28, 28);
pub const RADIUS: f32 = 16.0;

pub const STUDIO_TOP: Color32 = Color32::from_rgb(0x2A, 0x2D, 0x33);
pub const STUDIO_BOTTOM: Color32 = Color32::from_rgb(0x0E, 0x10, 0x13);

pub const FONT_HEADING: f32 = 15.0;
pub const FONT_SECTION: f32 = 11.0;
pub const FONT_BODY: f32 = 13.0;

pub fn apply(ctx: &egui::Context) {
    install_fonts(ctx);
    ctx.set_visuals(apple_visuals());
    ctx.set_style(apple_style(ctx.style().as_ref()));
}

fn install_fonts(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();

    fonts.font_data.insert(
        "Inter".to_owned(),
        Arc::new(FontData::from_static(INTER_REGULAR)),
    );
    fonts.font_data.insert(
        "InterSemiBold".to_owned(),
        Arc::new(FontData::from_static(INTER_SEMIBOLD)),
    );

    // Prefer Inter for proportional + monospace (tabular-looking numeric runways).
    fonts
        .families
        .entry(FontFamily::Proportional)
        .or_default()
        .insert(0, "Inter".to_owned());
    fonts
        .families
        .entry(FontFamily::Monospace)
        .or_default()
        .insert(0, "Inter".to_owned());
    fonts.families.insert(
        FontFamily::Name("InterSemiBold".into()),
        vec!["InterSemiBold".to_owned(), "Inter".to_owned()],
    );

    ctx.set_fonts(fonts);
}

fn apple_visuals() -> Visuals {
    let mut v = Visuals::dark();
    v.window_fill = GLASS_FILL_SOLID;
    v.panel_fill = Color32::TRANSPARENT;
    v.extreme_bg_color = Color32::from_rgb(14, 16, 19);
    v.override_text_color = Some(TEXT_PRIMARY);
    v.widgets.noninteractive.bg_fill = Color32::from_rgba_unmultiplied(255, 255, 255, 10);
    v.widgets.noninteractive.fg_stroke = Stroke::new(1.0, TEXT_SECONDARY);
    v.widgets.inactive.bg_fill = Color32::from_rgba_unmultiplied(255, 255, 255, 14);
    v.widgets.inactive.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    v.widgets.hovered.bg_fill = Color32::from_rgba_unmultiplied(255, 255, 255, 22);
    v.widgets.hovered.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    v.widgets.active.bg_fill = Color32::from_rgba_unmultiplied(10, 132, 255, 60);
    v.widgets.active.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    v.widgets.open.bg_fill = GLASS_FILL_SOLID;
    v.selection.bg_fill = Color32::from_rgba_unmultiplied(10, 132, 255, 90);
    v.selection.stroke = Stroke::new(1.0, ACCENT);
    v.hyperlink_color = ACCENT;
    v.window_corner_radius = CornerRadius::same(RADIUS as u8);
    v.window_shadow = Shadow {
        offset: [0, 8],
        blur: 24,
        spread: 0,
        color: Color32::from_black_alpha(120),
    };
    v.popup_shadow = v.window_shadow;
    v.window_stroke = Stroke::new(1.0, HAIRLINE);
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, HAIRLINE);
    v.widgets.inactive.bg_stroke = Stroke::new(1.0, HAIRLINE);
    v.widgets.hovered.bg_stroke =
        Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 40));
    v.widgets.active.bg_stroke = Stroke::new(1.0, ACCENT);
    v
}

fn apple_style(base: &Style) -> Style {
    let mut style = base.clone();
    style.spacing.item_spacing = egui::vec2(8.0, 6.0);
    style.spacing.button_padding = egui::vec2(12.0, 6.0);
    style.spacing.interact_size.y = 28.0;
    style.visuals = apple_visuals();
    style.text_styles.insert(
        TextStyle::Heading,
        FontId::new(FONT_HEADING, FontFamily::Name("InterSemiBold".into())),
    );
    style.text_styles.insert(
        TextStyle::Body,
        FontId::new(FONT_BODY, FontFamily::Proportional),
    );
    style.text_styles.insert(
        TextStyle::Button,
        FontId::new(FONT_BODY, FontFamily::Proportional),
    );
    style.text_styles.insert(
        TextStyle::Small,
        FontId::new(FONT_SECTION, FontFamily::Proportional),
    );
    style.text_styles.insert(
        TextStyle::Monospace,
        FontId::new(FONT_BODY, FontFamily::Monospace),
    );
    style
}

pub fn heading_font() -> FontId {
    FontId::new(FONT_HEADING, FontFamily::Name("InterSemiBold".into()))
}

pub fn section_font() -> FontId {
    FontId::new(FONT_SECTION, FontFamily::Name("InterSemiBold".into()))
}

pub fn body_font() -> FontId {
    FontId::new(FONT_BODY, FontFamily::Proportional)
}

pub fn numeric_font() -> FontId {
    FontId::new(FONT_BODY, FontFamily::Monospace)
}

pub fn glass_frame() -> Frame {
    Frame::new()
        .fill(GLASS_FILL)
        .stroke(Stroke::new(1.0, HAIRLINE))
        .corner_radius(CornerRadius::same(RADIUS as u8))
        .shadow(Shadow {
            offset: [0, 10],
            blur: 28,
            spread: 0,
            color: Color32::from_black_alpha(110),
        })
        .inner_margin(Margin::same(12))
}

/// Tighter glass for the Inspector so Build + Export fit at 1280×800.
pub fn inspector_frame() -> Frame {
    glass_frame().inner_margin(Margin::symmetric(10, 8))
}

pub fn pill_frame() -> Frame {
    Frame::new()
        .fill(GLASS_FILL)
        .stroke(Stroke::new(1.0, HAIRLINE))
        .corner_radius(CornerRadius::same(22))
        .shadow(Shadow {
            offset: [0, 6],
            blur: 18,
            spread: 0,
            color: Color32::from_black_alpha(100),
        })
        .inner_margin(Margin::symmetric(14, 8))
}

pub fn accent_button(text: &str) -> egui::Button<'static> {
    egui::Button::new(
        RichText::new(text.to_owned())
            .color(TEXT_PRIMARY)
            .font(heading_font()),
    )
    .fill(ACCENT)
    .corner_radius(CornerRadius::same(12))
    .min_size(egui::vec2(0.0, 36.0))
}

pub fn section_label(ui: &mut egui::Ui, text: &str) {
    ui.label(
        egui::RichText::new(text.to_ascii_uppercase())
            .font(section_font())
            .color(TEXT_SECONDARY),
    );
}

pub fn axis_color(axis: usize) -> Color32 {
    match axis % 3 {
        0 => AXIS_X,
        1 => AXIS_Y,
        _ => AXIS_Z,
    }
}

/// Studio radial backdrop (#2A2D33 → #0E1013).
pub fn paint_studio_backdrop(painter: &egui::Painter, rect: egui::Rect) {
    // Vertical gradient approximation via stacked rects + radial vignette.
    let steps = 32;
    for i in 0..steps {
        let t0 = i as f32 / steps as f32;
        let t1 = (i + 1) as f32 / steps as f32;
        let y0 = rect.top() + rect.height() * t0;
        let y1 = rect.top() + rect.height() * t1;
        let c = lerp_color(STUDIO_TOP, STUDIO_BOTTOM, (t0 + t1) * 0.5);
        painter.rect_filled(
            egui::Rect::from_min_max(
                egui::pos2(rect.left(), y0),
                egui::pos2(rect.right(), y1 + 1.0),
            ),
            0.0,
            c,
        );
    }
    // Soft radial darkening toward corners.
    let center = rect.center();
    let max_r = rect.width().max(rect.height()) * 0.72;
    for i in (0..10).rev() {
        let t = (i + 1) as f32 / 10.0;
        let r = max_r * t;
        painter.circle_filled(
            center,
            r,
            Color32::from_rgba_unmultiplied(0, 0, 0, (18.0 * t) as u8),
        );
    }
}

/// 6×4px vector chevron (no font glyph — avoids tofu □).
/// `open` points up; closed points down.
pub fn paint_chevron(painter: &egui::Painter, center: egui::Pos2, open: bool) {
    let half_w = 3.0;
    let half_h = 2.0;
    let (a, b, c) = if open {
        (
            egui::pos2(center.x - half_w, center.y + half_h),
            egui::pos2(center.x, center.y - half_h),
            egui::pos2(center.x + half_w, center.y + half_h),
        )
    } else {
        (
            egui::pos2(center.x - half_w, center.y - half_h),
            egui::pos2(center.x, center.y + half_h),
            egui::pos2(center.x + half_w, center.y - half_h),
        )
    };
    let stroke = Stroke::new(1.4, TEXT_SECONDARY);
    painter.line_segment([a, b], stroke);
    painter.line_segment([b, c], stroke);
}

/// iOS-style pill toggle (track + knob).
pub fn ios_toggle(ui: &mut egui::Ui, on: &mut bool, label: &str) -> egui::Response {
    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new(label)
                .font(body_font())
                .color(TEXT_PRIMARY),
        );
        let size = egui::vec2(42.0, 24.0);
        let (rect, mut resp) = ui.allocate_exact_size(size, egui::Sense::click());
        if resp.clicked() {
            *on = !*on;
            resp.mark_changed();
        }
        let track = if *on {
            ACCENT
        } else {
            Color32::from_rgba_unmultiplied(255, 255, 255, 36)
        };
        ui.painter()
            .rect_filled(rect, CornerRadius::same(12), track);
        let knob_r = 9.0;
        let knob_x = if *on {
            rect.right() - 12.0
        } else {
            rect.left() + 12.0
        };
        ui.painter().circle_filled(
            egui::pos2(knob_x, rect.center().y),
            knob_r,
            Color32::from_rgb(0xF5, 0xF5, 0xF7),
        );
        resp.on_hover_cursor(egui::CursorIcon::PointingHand)
    })
    .inner
}

fn lerp_color(a: Color32, b: Color32, t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    Color32::from_rgb(
        (a.r() as f32 + (b.r() as f32 - a.r() as f32) * t) as u8,
        (a.g() as f32 + (b.g() as f32 - a.g() as f32) * t) as u8,
        (a.b() as f32 + (b.b() as f32 - a.b() as f32) * t) as u8,
    )
}

/// Screen-space AA line as a thin quad (plus egui stroke feather).
pub fn paint_aa_segment(
    painter: &egui::Painter,
    a: egui::Pos2,
    b: egui::Pos2,
    width: f32,
    color: Color32,
) {
    let dir = b - a;
    let len = dir.length();
    if len < 0.5 {
        return;
    }
    let n = egui::vec2(-dir.y, dir.x) / len * (width * 0.5);
    let pts = vec![a + n, b + n, b - n, a - n];
    painter.add(egui::Shape::convex_polygon(
        pts,
        color,
        Stroke::new(1.0, color.linear_multiply(0.35)),
    ));
}
