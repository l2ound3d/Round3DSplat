//! wgpu paint-callback viewport for loaded Gaussians.

use crate::{OrbitCamera, SplatScene, ViewQuality};
use eframe::egui_wgpu::{self, wgpu};
use egui::{PaintCallbackInfo, Rect};
use glam::Mat4;
use std::sync::{Arc, Mutex};
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuGaussian {
    position: [f32; 3],
    radius: f32,
    color: [f32; 3],
    opacity: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    view_proj: [[f32; 4]; 4],
    viewport: [f32; 4], // w, h, point_scale, _pad
}

struct GpuResources {
    pipeline: wgpu::RenderPipeline,
    uniform_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    instance_buf: Option<wgpu::Buffer>,
    instance_count: u32,
    capacity: u64,
}

/// Shared handle registered into egui-wgpu callback resources.
pub struct ViewportGpu {
    inner: Mutex<Option<GpuResources>>,
    pending: Mutex<Option<Vec<GpuGaussian>>>,
}

impl ViewportGpu {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(None),
            pending: Mutex::new(None),
        })
    }

    pub fn upload_scene(&self, scene: &SplatScene, quality: ViewQuality) {
        let step = quality.sample_stride();
        let mut data = Vec::with_capacity(scene.len().div_ceil(step));
        for (i, g) in scene.gaussians.iter().enumerate() {
            if i % step != 0 {
                continue;
            }
            data.push(GpuGaussian {
                position: g.position.to_array(),
                radius: g.radius * quality.radius_scale(),
                color: g.color,
                opacity: g.opacity,
            });
        }
        *self.pending.lock().expect("viewport pending") = Some(data);
    }

    pub fn clear(&self) {
        *self.pending.lock().expect("viewport pending") = Some(Vec::new());
    }
}

struct FrameCallback {
    gpu: Arc<ViewportGpu>,
    view_proj: Mat4,
    rect: Rect,
    point_scale: f32,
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
        // Pipeline is created in `warm_pipeline` / first upload with known format.

        if let Some(data) = self.gpu.pending.lock().expect("pending").take() {
            upload_instances(device, queue, &self.gpu, &data);
        }

        let mut guard = self.gpu.inner.lock().expect("gpu");
        if let Some(res) = guard.as_mut() {
            let uniforms = Uniforms {
                view_proj: self.view_proj.to_cols_array_2d(),
                viewport: [
                    self.rect.width().max(1.0),
                    self.rect.height().max(1.0),
                    self.point_scale,
                    0.0,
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
        label: Some("splat_viewport"),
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
        label: Some("splat_pipeline"),
        layout: Some(&pipeline_layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<GpuGaussian>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &wgpu::vertex_attr_array![
                    0 => Float32x3,
                    1 => Float32,
                    2 => Float32x3,
                    3 => Float32,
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

/// Paint the splat viewport into `rect` using egui's wgpu callback.
pub fn paint_viewport(
    ui: &mut egui::Ui,
    rect: Rect,
    gpu: &Arc<ViewportGpu>,
    camera: &OrbitCamera,
    quality: ViewQuality,
) {
    let aspect = rect.width() / rect.height().max(1.0);
    let view_proj = camera.view_proj(aspect);
    let cb = FrameCallback {
        gpu: gpu.clone(),
        view_proj,
        rect,
        point_scale: quality.point_scale(),
    };
    ui.painter()
        .add(egui_wgpu::Callback::new_paint_callback(rect, cb));
}

const SHADER: &str = r#"
struct Uniforms {
    view_proj: mat4x4<f32>,
    viewport: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;

struct VsIn {
    @builtin(vertex_index) vid: u32,
    @location(0) position: vec3<f32>,
    @location(1) radius: f32,
    @location(2) color: vec3<f32>,
    @location(3) opacity: f32,
};

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var corners = array<vec2<f32>, 4>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>(-1.0,  1.0),
        vec2<f32>( 1.0,  1.0),
    );
    let corner = corners[in.vid];
    // Depth-scaled size: screen px ∝ radius / w, then offset * center.w so the
    // perspective divide yields that px size (do not cancel the 1/w).
    var center = u.view_proj * vec4<f32>(in.position, 1.0);
    let w = max(abs(center.w), 0.05);
    let focal_px = u.viewport.z;
    let world_px = clamp(in.radius * focal_px / w, 1.5, 64.0);
    let dx = (world_px / max(u.viewport.x, 1.0)) * center.w;
    let dy = (world_px / max(u.viewport.y, 1.0)) * center.w;
    center.x += corner.x * dx;
    center.y += corner.y * dy;
    var out: VsOut;
    out.clip = center;
    out.uv = corner;
    out.color = vec4<f32>(in.color, in.opacity);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let r2 = dot(in.uv, in.uv);
    if (r2 > 1.0) {
        discard;
    }
    let alpha = in.color.a * exp(-2.0 * r2);
    let rgb = in.color.rgb * alpha;
    return vec4<f32>(rgb, alpha);
}
"#;
