use super::*;
use cleanup::Strength;
use egui::{Color32, RichText};

fn action(ui: &mut egui::Ui, text: &str, enabled: bool) -> bool {
    ui.add_enabled(
        enabled,
        theme::accent_button(text).min_size(egui::vec2(ui.available_width(), 38.)),
    )
    .clicked()
}
fn hint(ui: &mut egui::Ui, text: impl Into<String>) {
    ui.label(
        RichText::new(text.into())
            .color(theme::TEXT_SECONDARY)
            .size(13.),
    );
}
fn section(ui: &mut egui::Ui, title: &str) {
    ui.add_space(10.);
    ui.separator();
    ui.add_space(6.);
    theme::section_label(ui, title);
}

impl Round3DSplatApp {
    pub(super) fn draw_inspector(&mut self, ctx: &egui::Context) {
        let busy = self.run_active() || self.ply_loading;
        let root = PathBuf::from(self.project_root.trim());
        let loaded = self.studio.original.is_some() && self.scene.is_some();
        let preview = self.preview_root.as_ref() == Some(&root) && !loaded;
        let has_media = !self.input_path.trim().is_empty();
        let cached = !root.as_os_str().is_empty() && root.join("sfm/undistorted/sparse").is_dir();
        let stage = if busy {
            3
        } else if loaded {
            4
        } else if preview {
            2
        } else if has_media || cached {
            1
        } else {
            0
        };
        egui::SidePanel::right("workflow")
            .resizable(true)
            .default_width(336.)
            .width_range(310.0..=440.0)
            .frame(
                egui::Frame::new()
                    .fill(Color32::from_rgb(24, 26, 31))
                    .inner_margin(18),
            )
            .show(ctx, |ui| {
                ui.spacing_mut().item_spacing = egui::vec2(7., 7.);
                ui.horizontal(|ui| {
                    for i in 0..5 {
                        let width = (ui.available_width() - 7. * (4 - i) as f32) / (5 - i) as f32;
                        let (r, _) =
                            ui.allocate_exact_size(egui::vec2(width, 4.), egui::Sense::hover());
                        ui.painter().rect_filled(
                            r,
                            2.,
                            if i <= stage {
                                theme::ACCENT
                            } else {
                                theme::WHITE_12
                            },
                        );
                    }
                });
                ui.add_space(7.);
                let title = if self.studio.cleaning {
                    "Cleaning splats"
                } else if self.ply_loading && !self.ply_hot_swap {
                    "Loading scene"
                } else if busy {
                    self.progress.stage.label()
                } else {
                    [
                        "Import capture",
                        "Scene preview",
                        "Select region",
                        "Build",
                        "Review & export",
                    ][stage]
                };
                ui.label(RichText::new(title).size(22.).strong());
                ui.add_space(5.);
                egui::ScrollArea::vertical()
                    .id_salt(("workflow", stage))
                    .auto_shrink([false, true])
                    .show(ui, |ui| {
                        self.workflow_body(ui, stage);
                    });
            });
    }

    fn box_options(&mut self, ui: &mut egui::Ui, loaded: bool) {
        ui.horizontal_wrapped(|ui| {
            self.history_buttons(ui);
            if ui.button("Focus  F").clicked() {
                self.focus_box();
            }
            if ui.button("Fit").clicked() {
                self.fit_current();
            }
            if ui.button("Reset").clicked() {
                self.crop.reset_bounds();
            }
        });
        ui.checkbox(&mut self.crop.show_wireframe, "Show box");
        hint(ui, "W   Move     E   Rotate     R   Resize");
        ui.checkbox(
            &mut self.crop.crop_enabled,
            if loaded {
                "Crop view and export"
            } else {
                "Hide outside points"
            },
        );
        ui.collapsing("Position, size and rotation", |ui| self.numeric_box(ui));
    }

    fn build_controls(&mut self, ui: &mut egui::Ui, kept: usize) {
        if ui
            .button(if self.studio.saved {
                "Save selection again"
            } else {
                "Save selection  Ctrl+S"
            })
            .clicked()
        {
            match self.save_selection() {
                Ok(()) => self.progress.set_success("Selection saved."),
                Err(e) => self.progress.set_error(e.to_string()),
            }
        }
        section(ui, "Build inside box");
        ui.horizontal(|ui| {
            for (label, preset, factor) in [
                ("Draft", TrainPreset::Fast, 4),
                ("Standard", TrainPreset::Fast, 2),
                ("High", TrainPreset::Quality, 2),
                ("Ultra", TrainPreset::Quality, 1),
            ] {
                if ui
                    .selectable_label(
                        self.project.preset == preset && self.data_factor == factor,
                        label,
                    )
                    .clicked()
                {
                    self.project.preset = preset;
                    self.data_factor = factor;
                }
            }
        });
        let quality = self.project.preset == TrainPreset::Quality;
        hint(
            ui,
            format!(
                "{} steps  ·  {} resolution",
                if quality { "20,000" } else { "10,000" },
                match self.data_factor {
                    1 => "Full",
                    2 => "Half",
                    _ => "Quarter",
                }
            ),
        );
        theme::ios_toggle(ui, &mut self.live_preview, "Live preview");
        if kept < 10 {
            ui.colored_label(
                theme::AXIS_X,
                "Expand the box to include at least 10 points.",
            );
        }
        if action(
            ui,
            if quality {
                "Build Highest Quality"
            } else {
                "Build fast splat"
            },
            kept >= 10,
        ) {
            self.start_quality_in_box_from_ui();
        }
    }

    fn workflow_body(&mut self, ui: &mut egui::Ui, stage: usize) {
        let preview = stage == 2;
        let loaded = stage == 4;
        let busy = stage == 3;
        let root = PathBuf::from(self.project_root.trim());
        let has_media = !self.input_path.trim().is_empty();
        let cached = !root.as_os_str().is_empty() && root.join("sfm/undistorted/sparse").is_dir();
        if busy {
            hint(
                ui,
                if self.studio.cleaning {
                    "Saving a cleaned copy. Your original stays intact."
                } else {
                    "You can orbit and zoom while the job runs."
                },
            );
            if let Some(f) = self.progress.bar_fraction() {
                ui.add(egui::ProgressBar::new(f).show_percentage());
                if f > 0.02 && f < 1. {
                    let secs = (self.progress.elapsed().as_secs_f32() * (1. - f) / f) as u64;
                    hint(
                        ui,
                        format!("About {} min {:02} s remaining", secs / 60, secs % 60),
                    );
                }
            }
            return;
        }
        if !preview && !loaded {
            if !has_media && !cached {
                hint(ui,"Choose overlapping photos or a walk-around video. You can also open a trained PLY.");
                ui.add_space(8.);
                if action(ui, "Open photo folder", true) {
                    self.open_folder_dialog();
                }
                if ui
                    .add_sized(
                        [ui.available_width(), 34.],
                        egui::Button::new("Open video or PLY"),
                    )
                    .clicked()
                {
                    self.open_file_dialog();
                }
                section(ui, "Capture tips");
                hint(ui,"Keep the subject still. Move around it slowly and include high and low angles.");
                hint(ui, "Aim for at least 40 sharp, overlapping views.");
            } else {
                if let Some(n) = self.input_count {
                    ui.label(format!("{n} source images"));
                    if n < 40 {
                        ui.colored_label(
                            Color32::from_rgb(240, 190, 105),
                            "Limited coverage can leave gaps. Aim for 40+ overlapping views.",
                        );
                    }
                }
                hint(ui,"Estimate camera positions and create a sparse scene for selecting your subject.");
                if has_media && action(ui, "Preview Scene", true) {
                    self.start_sfm_preview_from_ui();
                }
            }
        }
        if preview {
            hint(
                ui,
                "Fit the box around your subject. Only points inside the box seed the build.",
            );
            if let Some(n) = self.studio.registered {
                let capture = if let Some(total) = self.input_count {
                    format!("{n} of {total} images registered")
                } else {
                    format!("{n} registered images")
                };
                hint(ui, capture);
                if n < 40 {
                    ui.colored_label(
                        Color32::from_rgb(240, 190, 105),
                        "Limited views may leave gaps.",
                    );
                }
            }
        }
        if preview || loaded {
            if loaded {
                self.cleanup_controls(ui);
            }
            let mut box_ui = |ui: &mut egui::Ui| self.box_options(ui, loaded);
            if preview {
                section(ui, "Selection");
                box_ui(ui);
            } else {
                ui.collapsing("Crop and adjust", box_ui);
            }
            let (kept, total) = self.crop_kept_total(preview);
            if total > 0 {
                let text = if preview {
                    "points inside"
                } else {
                    "splats kept"
                };
                hint(ui, format!("{kept} / {total} {text}"));
            }
            if preview {
                self.build_controls(ui, kept);
            } else {
                section(ui, "Export");
                ui.horizontal(|ui| {
                    ui.selectable_value(
                        &mut self.export_format,
                        ExportFormat::Ply,
                        "PLY  ·  Editable",
                    );
                    ui.selectable_value(
                        &mut self.export_format,
                        ExportFormat::SpzV3,
                        "SPZ  ·  Compact",
                    );
                });
                if action(ui, "Save as…", kept > 0) {
                    self.start_export_background();
                }
                if ui.button("Show in folder").clicked() {
                    self.open_export_folder();
                }
            }
        }
        if cached && !preview {
            section(ui, "Saved preview");
            if ui.button("Reuse preview & selection").clicked() {
                if let Err(e) = self.reuse_selection(&root) {
                    self.progress.set_error(e.to_string());
                }
            }
        }
        if preview && !root.as_os_str().is_empty() {
            let output = root.join("export/point_cloud.ply");
            if output.is_file() && ui.button("View last build").clicked() {
                self.crop = Default::default();
                self.load_ply_path(&output);
            }
        }
        if has_media && (loaded || preview) && ui.button("Rebuild preview from source").clicked() {
            self.start_sfm_preview_from_ui();
        }
        if !root.as_os_str().is_empty()
            && root.join("export/history").is_dir()
            && ui.button("Previous builds").clicked()
        {
            if let Err(e) = reveal_in_explorer(&root.join("export/history")) {
                self.progress.set_error(e.to_string());
            }
        }
        section(ui, "Workspace");
        ui.collapsing("Advanced settings", |ui| self.advanced(ui, busy));
        hint(ui, "Space   Hide controls     F   Focus");
    }

    fn cleanup_controls(&mut self, ui: &mut egui::Ui) {
        let original = self.studio.original.clone().unwrap();
        let current = self.scene.as_ref().unwrap().source.clone();
        hint(
            ui,
            current.file_name().unwrap_or_default().to_string_lossy(),
        );
        section(ui, "Cleanup");
        hint(
            ui,
            if self.studio.reference.is_some() {
                "Remove oversized splats and stray points far from the preview surfaces."
            } else {
                "Reduce oversized and faint splats using this file’s scale distribution."
            },
        );
        ui.horizontal(|ui| {
            for (level, text) in [
                (Strength::Gentle, "Gentle"),
                (Strength::Balanced, "Balanced"),
                (Strength::Strong, "Strong"),
            ] {
                ui.selectable_value(&mut self.studio.strength, level, text);
            }
        });
        if ui
            .add_sized(
                [ui.available_width(), 34.],
                egui::Button::new("Create cleaned copy"),
            )
            .clicked()
        {
            self.start_cleanup();
        }
        if let Some(cleaned) = self.studio.cleaned.clone() {
            ui.horizontal(|ui| {
                for (name, path) in [("Original", original), ("Cleaned", cleaned)] {
                    if ui.selectable_label(path == current, name).clicked() && path != current {
                        self.last_export_path = None;
                        self.compare_version(&path);
                    }
                }
            });
            hint(
                ui,
                "Compare at the same camera angle. Export saves the selected version.",
            );
        } else {
            hint(ui, "Your original is preserved.");
        }
    }
}
