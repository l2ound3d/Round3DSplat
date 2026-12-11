//! wgpu paint-callback viewport for anisotropic 3DGS.

use crate::{OrbitCamera, SplatScene, ViewQuality};
use eframe::egui_wgpu::{self, wgpu};
use egui::{PaintCallbackInfo, Rect};
use glam::{Mat4, Vec3};
use std::sync::{Arc, Mutex};
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuGaussian {
    position: [f32; 3],
    opacity: f32,
    scale: [f32; 3],
    _pad0: f32,
    rotation: [f32; 4],
    color: [f32; 3],
    _pad1: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    view_proj: [[f32; 4]; 4],
    view: [[f32; 4]; 4],
    /// focal_x, focal_y, width, height
    viewport: [f32; 4],
}

struct GpuResources {
    pipeline: wgpu::RenderPipeline,
    uniform_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    instance_buf: Option<wgpu::Buffer>,
    instance_count: u32,
    capacity: u64,
}

struct CpuScene {
    gaussians: Vec<GpuGaussian>,
    sort_scratch: Vec<(f32, u32)>,
    last_eye: Vec3,
    dirty: bool,
}

/// Shared handle registered into egui-wgpu callback resources.
pub struct ViewportGpu {
    inner: Mutex<Option<GpuResources>>,
    cpu: Mutex<CpuScene>,
}

impl ViewportGpu {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(None),
            cpu: Mutex::new(CpuScene {
                gaussians: Vec::new(),
                sort_scratch: Vec::new(),
                last_eye: Vec3::splat(f32::NAN),
                dirty: true,
            }),
        })
    }

    pub fn upload_scene(&self, scene: &SplatScene, quality: ViewQuality) {
        let step = quality.sample_stride();
        let boost = quality.scale_boost();
        let mut data = Vec::with_capacity(scene.len().div_ceil(step));
        for (i, g) in scene.gaussians.iter().enumerate() {
            if i % step != 0 {
                continue;
            }
            data.push(GpuGaussian {
                position: g.position.to_array(),
                opacity: g.opacity,
                scale: (g.scale * boost).to_array(),
                _pad0: 0.0,
                rotation: g.rotation,
                color: g.color,
                _pad1: 0.0,
            });
        }
        let mut cpu = self.cpu.lock().expect("viewport cpu");
        cpu.gaussians = data;
        cpu.sort_scratch.clear();
        cpu.last_eye = Vec3::splat(f32::NAN);
        cpu.dirty = true;
    }

    pub fn clear(&self) {
        let mut cpu = self.cpu.lock().expect("viewport cpu");
        cpu.gaussians.clear();
        cpu.sort_scratch.clear();
        cpu.last_eye = Vec3::splat(f32::NAN);
        cpu.dirty = true;
    }

    fn drawn_count(&self) -> u32 {
        self.cpu
            .lock()
            .expect("viewport cpu")
            .gaussians
            .len()
            .min(u32::MAX as usize) as u32
    }
}

struct FrameCallback {
    gpu: Arc<ViewportGpu>,
    view_proj: Mat4,
    view: Mat4,
    eye: Vec3,
    rect: Rect,
    focal: [f32; 2],
}

impl egui_wgpu::CallbackTrait for FrameCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &egui_wgpu::ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        if callback_resources.get::<Arc<ViewportGpu>>().is_none() {
            callback_resources.insert(self.gpu.clone());
        }

        {
            let mut cpu = self.gpu.cpu.lock().expect("viewport cpu");
            let eye_moved = (cpu.last_eye - self.eye).length_squared() > 1e-8;
            if cpu.dirty || eye_moved {
                // Back-to-front: larger view-space z (farther) drawn first with
                // premultiplied alpha blending.
                let view = self.view;
                let n = cpu.gaussians.len();
                cpu.sort_scratch.clear();
                cpu.sort_scratch.reserve(n);
                for i in 0..n {
                    let p = Vec3::from_array(cpu.gaussians[i].position);
                    let view_z = (view * p.extend(1.0)).z;
                    cpu.sort_scratch.push((view_z, i as u32));
                }
                cpu.sort_scratch.sort_unstable_by(|a, b| {
                    b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal)
                });
                let order: Vec<u32> = cpu.sort_scratch.iter().map(|&(_, i)| i).collect();
                let sorted: Vec<GpuGaussian> =
                    order.iter().map(|&i| cpu.gaussians[i as usize]).collect();
                upload_instances(device, queue, &self.gpu, &sorted);
                cpu.last_eye = self.eye;
                cpu.dirty = false;
            }
        }

        let mut guard = self.gpu.inner.lock().expect("gpu");
        if let Some(res) = guard.as_mut() {
            let uniforms = Uniforms {
                view_proj: self.view_proj.to_cols_array_2d(),
                view: self.view.to_cols_array_2d(),
                viewport: [
                    self.focal[0],
                    self.focal[1],
                    self.rect.width().max(1.0),
                    self.rect.height().max(1.0),
                ],
            };
            queue.write_buffer(&res.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        }
        Vec::new()
    }

    fn paint(
        &self,
        _info: PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        _callback_resources: &egui_wgpu::CallbackResources,
    ) {
        let guard = self.gpu.inner.lock().expect("gpu");
        let Some(res) = guard.as_ref() else {
            return;
        };
        let Some(instances) = res.instance_buf.as_ref() else {
            return;
        };
        if res.instance_count == 0 {
            return;
        }
        render_pass.set_pipeline(&res.pipeline);
        render_pass.set_bind_group(0, &res.bind_group, &[]);
        render_pass.set_vertex_buffer(0, instances.slice(..));
        render_pass.draw(0..4, 0..res.instance_count);
    }
}

/// Build the render pipeline against egui's target format (call once from app init).
pub fn warm_pipeline(device: &wgpu::Device, format: wgpu::TextureFormat, gpu: &ViewportGpu) {
    let mut guard = gpu.inner.lock().expect("gpu");
    if guard.is_some() {
        return;
    }
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("splat_viewport_aniso"),
        source: wgpu::ShaderSource::Wgsl(SHADER.into()),
    });
    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("splat_uniforms_layout"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("splat_pipeline_layout"),
        bind_group_layouts: &[&bind_group_layout],
        push_constant_ranges: &[],
    });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("splat_pipeline_aniso"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<GpuGaussian>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &wgpu::vertex_attr_array![
                    0 => Float32x3, // position
                    1 => Float32,   // opacity
                    2 => Float32x3, // scale
                    3 => Float32,   // pad
                    4 => Float32x4, // rotation
                    5 => Float32x3, // color
                    6 => Float32,   // pad
                ],
            }],
        },
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleStrip,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    });
    let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("splat_uniforms"),
        size: std::mem::size_of::<Uniforms>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("splat_bind_group"),
        layout: &bind_group_layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: uniform_buf.as_entire_binding(),
        }],
    });
    let _ = bind_group_layout;
    *guard = Some(GpuResources {
        pipeline,
        uniform_buf,
        bind_group,
        instance_buf: None,
        instance_count: 0,
        capacity: 0,
    });
}

fn upload_instances(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    gpu: &ViewportGpu,
    data: &[GpuGaussian],
) {
    let mut guard = gpu.inner.lock().expect("gpu");
    let Some(res) = guard.as_mut() else {
        return;
    };
    let bytes = bytemuck::cast_slice(data);
    let need = bytes.len() as u64;
    if res.instance_buf.is_none() || res.capacity < need {
        let capacity = need.max(256).next_power_of_two();
        res.instance_buf = Some(
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("splat_instances"),
                contents: &vec![0u8; capacity as usize],
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            }),
        );
        res.capacity = capacity;
    }
    if let Some(buf) = res.instance_buf.as_ref() {
        if !bytes.is_empty() {
            queue.write_buffer(buf, 0, bytes);
        }
    }
    res.instance_count = data.len() as u32;
}

/// Paint the anisotropic splat viewport into `rect` using egui's wgpu callback.
pub fn paint_viewport(
    ui: &mut egui::Ui,
    rect: Rect,
    gpu: &Arc<ViewportGpu>,
    camera: &OrbitCamera,
    _quality: ViewQuality,
) {
    let aspect = rect.width() / rect.height().max(1.0);
    let view = camera.view_matrix();
    let view_proj = camera.view_proj(aspect);
    let (fx, fy) = camera.focal_px(rect.width(), rect.height());
    let cb = FrameCallback {
        gpu: gpu.clone(),
        view_proj,
        view,
        eye: camera.eye(),
        rect,
        focal: [fx, fy],
    };
    ui.painter()
        .add(egui_wgpu::Callback::new_paint_callback(rect, cb));
}

/// Number of Gaussians currently resident for draw (after quality stride).
pub fn drawn_splat_count(gpu: &ViewportGpu) -> u32 {
    gpu.drawn_count()
}

const SHADER: &str = r#"
struct Uniforms {
    view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    viewport: vec4<f32>, // fx, fy, width, height
};

@group(0) @binding(0) var<uniform> u: Uniforms;

struct VsIn {
    @builtin(vertex_index) vid: u32,
    @location(0) position: vec3<f32>,
    @location(1) opacity: f32,
    @location(2) scale: vec3<f32>,
    @location(3) _pad0: f32,
    @location(4) rotation: vec4<f32>,
    @location(5) color: vec3<f32>,
    @location(6) _pad1: f32,
};

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) pix_offset: vec2<f32>,
    @location(1) conic: vec3<f32>,
    @location(2) color: vec4<f32>,
};

fn quat_to_mat(q: vec4<f32>) -> mat3x3<f32> {
    let w = q.x;
    let x = q.y;
    let y = q.z;
    let z = q.w;
    let xx = x * x;
    let yy = y * y;
    let zz = z * z;
    let xy = x * y;
    let xz = x * z;
    let yz = y * z;
    let wx = w * x;
    let wy = w * y;
    let wz = w * z;
    return mat3x3<f32>(
        vec3<f32>(1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz), 2.0 * (xz - wy)),
        vec3<f32>(2.0 * (xy - wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx)),
        vec3<f32>(2.0 * (xz + wy), 2.0 * (yz - wx), 1.0 - 2.0 * (xx + yy)),
    );
}

fn cov3d_from_trs(scale: vec3<f32>, rot: vec4<f32>) -> mat3x3<f32> {
    let r = quat_to_mat(rot);
    let m = mat3x3<f32>(
        r[0] * scale.x,
        r[1] * scale.y,
        r[2] * scale.z,
    );
    return m * transpose(m);
}

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var corners = array<vec2<f32>, 4>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>(-1.0,  1.0),
        vec2<f32>( 1.0,  1.0),
    );
    let corner = corners[in.vid];

    var out: VsOut;
    out.color = vec4<f32>(in.color, in.opacity);

    let mean_cam = u.view * vec4<f32>(in.position, 1.0);
    if (mean_cam.z > -0.05) {
        // Behind / too close: collapse to a degenerate quad.
        out.clip = vec4<f32>(0.0, 0.0, -1.0, 1.0);
        out.pix_offset = vec2<f32>(0.0);
        out.conic = vec3<f32>(1.0, 0.0, 1.0);
        return out;
    }

    let cov3d = cov3d_from_trs(in.scale, in.rotation);
    let w = mat3x3<f32>(
        u.view[0].xyz,
        u.view[1].xyz,
        u.view[2].xyz,
    );
    let t = mean_cam.xyz;
    let fx = u.viewport.x;
    let fy = u.viewport.y;
    let jz = 1.0 / t.z;
    let j = mat3x3<f32>(
        vec3<f32>(fx * jz, 0.0, -fx * t.x * jz * jz),
        vec3<f32>(0.0, fy * jz, -fy * t.y * jz * jz),
        vec3<f32>(0.0, 0.0, 0.0),
    );
    let t_mat = j * w;
    let cov = t_mat * cov3d * transpose(t_mat);
    // 2D covariance in pixel units + low-pass (as in 3DGS).
    var a = cov[0][0] + 0.3;
    var b = cov[0][1];
    var c = cov[1][1] + 0.3;

    let det = a * c - b * b;
    if (det <= 1e-8) {
        out.clip = vec4<f32>(0.0, 0.0, -1.0, 1.0);
        out.pix_offset = vec2<f32>(0.0);
        out.conic = vec3<f32>(1.0, 0.0, 1.0);
        return out;
    }
    let det_inv = 1.0 / det;
    out.conic = vec3<f32>(c * det_inv, -b * det_inv, a * det_inv);

    // Eigenbasis for the elliptical billboard (~3σ extent).
    let mid = 0.5 * (a + c);
    let diag = a - c;
    let lambda1 = mid + sqrt(max(0.1, 0.25 * diag * diag + b * b));
    let lambda2 = mid - sqrt(max(0.1, 0.25 * diag * diag + b * b));
    let radius1 = 3.0 * sqrt(lambda1);
    let radius2 = 3.0 * sqrt(max(lambda2, 0.1));

    var axis1 = vec2<f32>(1.0, 0.0);
    if (abs(b) > 1e-6 || abs(a - lambda1) > 1e-6) {
        axis1 = normalize(vec2<f32>(b, lambda1 - a));
    }
    let axis2 = vec2<f32>(-axis1.y, axis1.x);
    let extent = corner.x * axis1 * radius1 + corner.y * axis2 * radius2;
    out.pix_offset = extent;

    var center = u.view_proj * vec4<f32>(in.position, 1.0);
    let wclip = max(abs(center.w), 1e-4);
    let width = max(u.viewport.z, 1.0);
    let height = max(u.viewport.w, 1.0);
    center.x += (extent.x * 2.0 / width) * wclip;
    center.y += (extent.y * 2.0 / height) * wclip;
    out.clip = center;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let dx = in.pix_offset.x;
    let dy = in.pix_offset.y;
    let power = -0.5 * (in.conic.x * dx * dx + in.conic.z * dy * dy)
        - in.conic.y * dx * dy;
    if (power > 0.0) {
        discard;
    }
    let alpha = min(0.99, in.color.a * exp(power));
    if (alpha < 1.0 / 255.0) {
        discard;
    }
    let rgb = in.color.rgb * alpha;
    return vec4<f32>(rgb, alpha);
}
"#;
