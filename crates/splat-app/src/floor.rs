//! A fixed frame sampled from the selection. Editing the crop later never moves the floor.
use super::*;
use glam::{Mat3, Quat, Vec3};
use serde::{Deserialize, Serialize};
use splat_core::Obb;
use splat_export::RawGaussian;

#[derive(Clone, Copy, Serialize, Deserialize, Debug)]
pub(super) struct Floor {
    pub anchor: Obb,
    pub face: usize,
    pub y_up: bool,
}

impl Floor {
    pub fn from_header(path: &Path) -> Option<Self> {
        use std::io::{BufRead, BufReader, Read};
        let file = std::fs::File::open(path).ok()?;
        let header = BufReader::new(file.take(256)).lines().nth(2)?.ok()?;
        let y_up = match header.as_str() {
            "comment Round3DSplat up Y" => true,
            "comment Round3DSplat up Z" => false,
            _ => return None,
        };
        // A baked model already uses the chosen vertical axis, with origin at zero.
        let mut anchor = Obb::default();
        let axis = if y_up { 1 } else { 2 };
        anchor.center[axis] = anchor.size[axis] * 0.5;
        Some(Self {
            anchor,
            face: 2 * axis + 1,
            y_up,
        })
    }

    // The renderer's horizontal plane is XZ. Choose a right-handed basis with
    // the inward face normal as up and a box edge as the horizontal reference.
    fn grid(self) -> (Quat, Vec3) {
        let up = -Vec3::from(self.anchor.face_normal(self.face));
        let x = Vec3::from(self.anchor.face_normal(match self.face {
            0 | 1 => 4,
            2 => 1,
            _ => 0,
        }));
        let q = Quat::from_mat3(&Mat3::from_cols(x, up, x.cross(up))).normalize();
        (q, self.anchor.face_center(self.face).into())
    }

    fn rotation(self) -> Quat {
        let inverse = self.grid().0.conjugate();
        if self.y_up {
            inverse
        } else {
            Quat::from_rotation_x(std::f32::consts::FRAC_PI_2) * inverse
        }
    }

    pub fn bake(self, raw: &mut [RawGaussian]) {
        let origin = self.grid().1;
        let rotation = self.rotation();
        let sh = sh_transform(rotation);
        for point in raw {
            point.position = (rotation * (Vec3::from(point.position) - origin)).to_array();
            let q = Quat::from_array(point.rotation_xyzw);
            point.rotation_xyzw = (rotation
                * if q.length_squared() > 1e-16 {
                    q.normalize()
                } else {
                    Quat::IDENTITY
                })
            .to_array();
            for (start, end) in [(0, 3), (3, 8), (8, 15)] {
                if end > point.sh_rest_rgb.len() {
                    break;
                }
                let mut out = [Vec3::ZERO; 7];
                for (dst, row) in out.iter_mut().zip(&sh[start..end]) {
                    for (rgb, w) in point.sh_rest_rgb[start..end].iter().zip(&row[start..end]) {
                        *dst += Vec3::from(*rgb) * *w;
                    }
                }
                for (dst, v) in point.sh_rest_rgb[start..end].iter_mut().zip(out) {
                    *dst = v.to_array();
                }
            }
        }
    }
}

// Project rotated real spherical harmonics back onto the original basis once per export.
// Products through band 3 integrate exactly with four Gauss-Legendre heights and
// eight evenly spaced longitudes (maximum degree and angular frequency six).
fn sh_transform(rotation: Quat) -> [[f32; 15]; 15] {
    fn basis(dir: Vec3) -> [f32; 15] {
        std::array::from_fn(|i| {
            let mut unit = [0.; 16];
            unit[i + 1] = 1.;
            splat_viewer::eval_sh_channel(3, &unit, dir.to_array())
        })
    }
    let mut matrix = [[0.; 15]; 15];
    for (height, weight) in [(0.33998105_f32, 0.65214515), (0.8611363, 0.34785485)] {
        for z in [height, -height] {
            let r = (1. - z * z).sqrt();
            for i in 0..8 {
                let step = std::f32::consts::FRAC_PI_4;
                let (s, c) = (i as f32 * step).sin_cos();
                let d = Vec3::new(r * c, r * s, z);
                let source = basis(rotation.conjugate() * d);
                for (row, b) in matrix.iter_mut().zip(basis(d)) {
                    for (v, a) in row.iter_mut().zip(source) {
                        *v += a * b * weight * step;
                    }
                }
            }
        }
    }
    matrix
}

impl Round3DSplatApp {
    pub(super) fn set_floor(&mut self, floor: Option<Floor>) {
        let floor = floor.filter(|f| f.face < 6);
        let direction = self.camera.eye() - self.camera.target;
        self.camera.grid = floor.map(Floor::grid);
        self.studio.floor = floor;
        self.studio.face = floor.map(|f| f.face);
        self.studio.y_up = floor.is_some_and(|f| f.y_up);
        self.studio.saved = false;
        let local = self
            .camera
            .grid
            .map_or(direction, |(q, _)| q.conjugate() * direction);
        self.camera.yaw = local.z.atan2(local.x);
    }

    pub(super) fn bottom_face(&self) -> usize {
        let dot = |i| Vec3::from(self.crop.obb.face_normal(i)).dot(self.camera.up());
        (0..6).min_by(|&a, &b| dot(a).total_cmp(&dot(b))).unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_floor_maps_to_zero_with_positive_height() {
        let anchor = Obb {
            center: [2., -4., 6.],
            rotation_deg: [35., -16., 76.],
            size: [2., 4., 9.],
        };
        for face in 0..6 {
            for y_up in [false, true] {
                let f = Floor { anchor, face, y_up };
                let up = if y_up { Vec3::Y } else { Vec3::Z };
                let (_, o) = f.grid();
                for i in Obb::face_corner_indices(face) {
                    let p = f.rotation() * (Vec3::from(anchor.corners()[i]) - o);
                    assert!(p.dot(up).abs() < 1e-5);
                }
                let p = f.rotation() * (Vec3::from(anchor.face_center(face ^ 1)) - o);
                assert!((p - up * anchor.size[face / 2]).length() < 1e-5);
            }
        }
    }

    #[test]
    fn baked_orientation_preserves_appearance() {
        let f = Floor {
            anchor: Obb {
                rotation_deg: [23., 42., -11.],
                ..Default::default()
            },
            face: 2,
            y_up: false,
        };
        let mut points = [RawGaussian {
            position: f.anchor.face_center(f.face),
            color_sh: [0.; 3],
            scales_log: [-1., 0., 1.],
            opacity_logit: 0.,
            rotation_xyzw: Quat::IDENTITY.to_array(),
            sh_degree: 3,
            sh_rest_rgb: (0..15).map(|i| [(i as f32).sin(); 3]).collect(),
        }];
        let color = |p: &RawGaussian, d: Vec3| {
            let mut c = [0.; 16];
            for (v, rgb) in c[1..].iter_mut().zip(&p.sh_rest_rgb) {
                *v = rgb[0];
            }
            splat_viewer::eval_sh_channel(3, &c, d.to_array())
        };
        let original = points[0].clone();
        f.bake(&mut points);
        assert_eq!(points[0].position, [0.; 3]);
        assert!(Quat::from_array(points[0].rotation_xyzw).dot(f.rotation()) > 0.99999);
        for d in [Vec3::X, Vec3::Y, Vec3::Z, Vec3::new(1., 2., 3.).normalize()] {
            assert!((color(&original, d) - color(&points[0], f.rotation() * d)).abs() < 1e-5);
        }
    }

    #[test]
    #[ignore = "requires an isolated project copy with a built model"]
    fn aligned_round_trip() {
        let root = PathBuf::from(std::env::var_os("ROUND3DSPLAT_TEST_PROJECT").unwrap());
        let mut app = Round3DSplatApp::with_viewport(None);
        let source = root.join("export/point_cloud.ply");
        app.recover_build(&source);
        let floor = app.studio.floor.unwrap();
        let mut raw = splat_export::read_raw_gaussians(&source).unwrap();
        floor.bake(&mut raw);
        let ply = root.join("Aligned.ply");
        let spz = root.join("Aligned.spz");
        assert!(!ply.exists() && !spz.exists());
        splat_export::write_oriented_ply(&ply, &raw, Some(floor.y_up)).unwrap();
        splat_export::write_spz_v3(&spz, &raw).unwrap();
        let restored = Floor::from_header(&ply).unwrap();
        assert!(restored.rotation().dot(Quat::IDENTITY).abs() > 0.99999);
        let (_, packed) = splat_export::read_spz_v3(&spz).unwrap();
        assert_eq!(packed.len(), raw.len());
        let axis = if floor.y_up { 1 } else { 2 };
        let height = floor.anchor.size[floor.face / 2];
        for p in &packed {
            assert!((-0.001..=height + 0.001).contains(&p.position[axis]));
        }
        assert_eq!(splat_viewer::load_ply(&ply).unwrap().len(), raw.len());
    }

    #[test]
    fn projection_and_cardinal_keys() {
        let mut app = Round3DSplatApp::with_viewport(None);
        app.scene = Some(SplatScene::from_preview_points(
            PathBuf::new(),
            &[([1.; 3], [0.; 3])],
            0.01,
        ));
        let ctx = egui::Context::default();
        for (key, ctrl) in [(egui::Key::Num5, false), (egui::Key::Num7, true)] {
            let modifiers = egui::Modifiers {
                ctrl,
                command: ctrl,
                ..Default::default()
            };
            let input = egui::RawInput {
                modifiers,
                events: vec![egui::Event::Key {
                    key,
                    physical_key: None,
                    pressed: true,
                    repeat: false,
                    modifiers,
                }],
                ..Default::default()
            };
            let _ = ctx.run(input, |ctx| app.shortcuts(ctx));
            assert!(app.camera.orthographic);
        }
        assert_eq!(app.camera.pitch, -std::f32::consts::FRAC_PI_2);
    }
}
