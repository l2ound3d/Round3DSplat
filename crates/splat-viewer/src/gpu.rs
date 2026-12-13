//! wgpu paint-callback viewport for anisotropic 3DGS.
//!
//! Splats live in a storage buffer uploaded once; orbit only rewrites a `u32`
//! index buffer used as `splats[indices[instance_index]]` in the vertex shader.
//! Live AABB / max-scale cull happens when rebuilding that index buffer.

use crate::sort::sort_indices_back_to_front_filtered;
use crate::{OrbitCamera, SplatScene, ViewQuality};
use eframe::egui_wgpu::{self, wgpu};
use egui::{PaintCallbackInfo, Rect};
use glam::{Mat4, Vec3};
use splat_core::{CropFilter, Obb};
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

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct WireUniforms {
    view_proj: [[f32; 4]; 4],
    color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct WireVertex {
    position: [f32; 3],
}

/// Fullscreen studio backdrop: gradient + vignette + fwidth ground grid.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct StudioUniforms {
    inv_view_proj: [[f32; 4]; 4],
    /// Camera eye xyz; w unused.
    eye: [f32; 4],
    /// ground_y, half_extent, grid_step, peak_alpha (0.06–0.08).
    ground: [f32; 4],
    /// grid origin xz + fade radius; w unused.
    origin: [f32; 4],
}

struct GpuResources {
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    uniform_buf: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    splat_buf: Option<wgpu::Buffer>,
    splat_capacity: u64,
    index_buf: Option<wgpu::Buffer>,
    index_capacity: u64,
    instance_count: u32,
    /// CPU-side positions for depth keys (matches uploaded splat order).
    positions: Vec<[f32; 3]>,
    /// Linear scales matching `positions` (for max-scale cull).
    scales: Vec<[f32; 3]>,
    /// Last uploaded draw order.
    indices: Vec<u32>,
    last_eye: Vec3,
    splats_dirty: bool,
    /// Last crop/scale filter applied to the index buffer (skip re-sort when unchanged).
    last_filter: Option<CropFilter>,
    /// Studio backdrop (drawn before splats).
    studio_pipeline: wgpu::RenderPipeline,
    studio_uniform_buf: wgpu::Buffer,
    studio_bind_group: wgpu::BindGroup,
    /// Wireframe AABB overlay.
    wire_pipeline: wgpu::RenderPipeline,
    wire_uniform_buf: wgpu::Buffer,
    wire_bind_group: wgpu::BindGroup,
    wire_vertex_buf: wgpu::Buffer,
    wire_vertex_count: u32,
}

/// Shared handle registered into egui-wgpu callback resources.
pub struct ViewportGpu {
    inner: Mutex<Option<GpuResources>>,
    /// Pending CPU gaussians from `upload_scene` / `clear` (applied in prepare).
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
        *self.pending.lock().expect("viewport pending") = Some(data);
    }

    pub fn clear(&self) {
        *self.pending.lock().expect("viewport pending") = Some(Vec::new());
    }

    fn drawn_count(&self) -> u32 {
        if let Some(pending) = self.pending.lock().expect("viewport pending").as_ref() {
            return pending.len().min(u32::MAX as usize) as u32;
        }
        self.inner
            .lock()
            .expect("gpu")
            .as_ref()
            .map(|r| r.instance_count)
            .unwrap_or(0)
    }
}

struct FrameCallback {
    gpu: Arc<ViewportGpu>,
    view_proj: Mat4,
    view: Mat4,
    eye: Vec3,
    rect: Rect,
    focal: [f32; 2],
    filter: CropFilter,
    /// World-space ground plane + grid params for the studio pass.
    studio: StudioUniforms,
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

        let pending = self.gpu.pending.lock().expect("pending").take();
        let mut guard = self.gpu.inner.lock().expect("gpu");
        let Some(res) = guard.as_mut() else {
            return Vec::new();
        };

        if let Some(data) = pending {
            upload_splats(device, queue, res, &data);
            res.splats_dirty = true;
            res.last_eye = Vec3::splat(f32::NAN);
        }

        let eye_moved = (res.last_eye - self.eye).length_squared() > 1e-8;
        // Rebuild when camera moves, scene uploads, crop/scale filter changes, or
        // when turning cull off (need_uncull). Skip when camera + filter + scene
        // are unchanged — even if cull is still active.
        let filter_changed = res.last_filter.as_ref() != Some(&self.filter);
        let cull_live = self.filter.culling_active();
        let need_uncull = !cull_live && (res.instance_count as usize) != res.positions.len();
        if res.splats_dirty || eye_moved || filter_changed || need_uncull {
            let indices = sort_indices_back_to_front_filtered(
                self.view,
                &res.positions,
                Some(&res.scales),
                Some(&self.filter),
            );
            upload_indices(device, queue, res, &indices);
            res.instance_count = indices.len() as u32;
            res.indices = indices;
            res.last_eye = self.eye;
            res.last_filter = Some(self.filter.clone());
            res.splats_dirty = false;
        }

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
        queue.write_buffer(&res.studio_uniform_buf, 0, bytemuck::bytes_of(&self.studio));

        // Wireframe OBB uses the same view_proj (flip_up lives in the camera matrices).
        if self.filter.show_wireframe {
            let verts = wire_vertices_for_obb(&self.filter.obb);
            queue.write_buffer(&res.wire_vertex_buf, 0, bytemuck::cast_slice(&verts));
            res.wire_vertex_count = verts.len() as u32;
            let wire_u = WireUniforms {
                view_proj: self.view_proj.to_cols_array_2d(),
                color: [0.35, 0.85, 1.0, 1.0],
            };
            queue.write_buffer(&res.wire_uniform_buf, 0, bytemuck::bytes_of(&wire_u));
        } else {
            res.wire_vertex_count = 0;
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
        // Studio gradient + vignette + ground grid under the splats.
        render_pass.set_pipeline(&res.studio_pipeline);
        render_pass.set_bind_group(0, &res.studio_bind_group, &[]);
        render_pass.draw(0..3, 0..1);
        if res.instance_count > 0 && res.splat_buf.is_some() && res.index_buf.is_some() {
            render_pass.set_pipeline(&res.pipeline);
            render_pass.set_bind_group(0, &res.bind_group, &[]);
            render_pass.draw(0..4, 0..res.instance_count);
        }
        if res.wire_vertex_count > 0 {
            render_pass.set_pipeline(&res.wire_pipeline);
            render_pass.set_bind_group(0, &res.wire_bind_group, &[]);
            render_pass.set_vertex_buffer(0, res.wire_vertex_buf.slice(..));
            render_pass.draw(0..res.wire_vertex_count, 0..1);
        }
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
        label: Some("splat_bind_layout"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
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
            buffers: &[],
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
    // Placeholder empty storage buffers so the bind group is valid before load.
    let splat_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("splat_storage_empty"),
        size: 64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let index_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("splat_indices_empty"),
        size: 16,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let bind_group = make_bind_group(
        device,
        &bind_group_layout,
        &uniform_buf,
        &splat_buf,
        &index_buf,
    );

    let studio_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("studio_backdrop"),
        source: wgpu::ShaderSource::Wgsl(STUDIO_SHADER.into()),
    });
    let studio_bind_group_layout =
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("studio_bind_layout"),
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
    let studio_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("studio_pipeline_layout"),
        bind_group_layouts: &[&studio_bind_group_layout],
        push_constant_ranges: &[],
    });
    let studio_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("studio_pipeline"),
        layout: Some(&studio_pipeline_layout),
        vertex: wgpu::VertexState {
            module: &studio_shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: &studio_shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                // Replace under-splat pixels; opaque studio fill.
                blend: Some(wgpu::BlendState::REPLACE),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    });
    let studio_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("studio_uniforms"),
        size: std::mem::size_of::<StudioUniforms>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let studio_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("studio_bind_group"),
        layout: &studio_bind_group_layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: studio_uniform_buf.as_entire_binding(),
        }],
    });

    let wire_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("splat_aabb_wire"),
        source: wgpu::ShaderSource::Wgsl(WIRE_SHADER.into()),
    });
    let wire_bind_group_layout =
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("wire_bind_layout"),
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
    let wire_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("wire_pipeline_layout"),
        bind_group_layouts: &[&wire_bind_group_layout],
        push_constant_ranges: &[],
    });
    let wire_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("aabb_wire_pipeline"),
        layout: Some(&wire_pipeline_layout),
        vertex: wgpu::VertexState {
            module: &wire_shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<WireVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &wgpu::vertex_attr_array![0 => Float32x3],
            }],
        },
        fragment: Some(wgpu::FragmentState {
            module: &wire_shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::LineList,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    });
    let wire_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("wire_uniforms"),
        size: std::mem::size_of::<WireUniforms>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let wire_vertex_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("wire_vertices"),
        size: (std::mem::size_of::<WireVertex>() * 24) as u64,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let wire_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("wire_bind_group"),
        layout: &wire_bind_group_layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wire_uniform_buf.as_entire_binding(),
        }],
    });

    *guard = Some(GpuResources {
        pipeline,
        bind_group_layout,
        uniform_buf,
        bind_group,
        splat_buf: Some(splat_buf),
        splat_capacity: 64,
        index_buf: Some(index_buf),
        index_capacity: 16,
        instance_count: 0,
        positions: Vec::new(),
        scales: Vec::new(),
        indices: Vec::new(),
        last_eye: Vec3::splat(f32::NAN),
        splats_dirty: false,
        last_filter: None,
        studio_pipeline,
        studio_uniform_buf,
        studio_bind_group,
        wire_pipeline,
        wire_uniform_buf,
        wire_bind_group,
        wire_vertex_buf,
        wire_vertex_count: 0,
    });
}

fn make_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform_buf: &wgpu::Buffer,
    splat_buf: &wgpu::Buffer,
    index_buf: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("splat_bind_group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: splat_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: index_buf.as_entire_binding(),
            },
        ],
    })
}

fn wire_vertices_for_obb(obb: &Obb) -> Vec<WireVertex> {
    obb.edge_endpoints()
        .into_iter()
        .map(|p| WireVertex { position: p })
        .collect()
}

fn upload_splats(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    res: &mut GpuResources,
    data: &[GpuGaussian],
) {
    res.positions = data.iter().map(|g| g.position).collect();
    res.scales = data.iter().map(|g| g.scale).collect();
    res.instance_count = data.len() as u32;
    let bytes = bytemuck::cast_slice(data);
    let need = bytes.len().max(64) as u64;
    let realloc = res.splat_buf.is_none() || res.splat_capacity < need;
    if realloc {
        let capacity = need.next_power_of_two().max(64);
        let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("splat_storage"),
            contents: &vec![0u8; capacity as usize],
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        res.splat_capacity = capacity;
        res.splat_buf = Some(buf);
    }
    if let Some(buf) = res.splat_buf.as_ref() {
        if !bytes.is_empty() {
            queue.write_buffer(buf, 0, bytes);
        }
    }
    // Bind group must track the live splat + index buffers.
    if realloc {
        if let (Some(splat), Some(index)) = (res.splat_buf.as_ref(), res.index_buf.as_ref()) {
            res.bind_group = make_bind_group(
                device,
                &res.bind_group_layout,
                &res.uniform_buf,
                splat,
                index,
            );
        }
    }
}

fn upload_indices(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    res: &mut GpuResources,
    indices: &[u32],
) {
    let bytes = bytemuck::cast_slice(indices);
    let need = bytes.len().max(16) as u64;
    let realloc = res.index_buf.is_none() || res.index_capacity < need;
    if realloc {
        let capacity = need.next_power_of_two().max(16);
        let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("splat_indices"),
            contents: &vec![0u8; capacity as usize],
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        res.index_capacity = capacity;
        res.index_buf = Some(buf);
        if let (Some(splat), Some(index)) = (res.splat_buf.as_ref(), res.index_buf.as_ref()) {
            res.bind_group = make_bind_group(
                device,
                &res.bind_group_layout,
                &res.uniform_buf,
                splat,
                index,
            );
        }
    }
    if let Some(buf) = res.index_buf.as_ref() {
        if !bytes.is_empty() {
            queue.write_buffer(buf, 0, bytes);
        }
    }
}

/// Paint the anisotropic splat viewport into `rect` using egui's wgpu callback.
///
/// Always draws the studio backdrop (gradient + vignette + ground grid) first.
/// When a scene is loaded, anisotropic splats composite on top.
///
/// `filter` drives live cull in the index rebuild and optional AABB wireframe
/// (same `view_proj` / `flip_up` as the splat camera).
///
/// `ground` is `(ground_y, half_extent, grid_step, origin_xz)` — pass scene-derived
/// values so the grid sits under the subject; empty-state callers use camera defaults.
pub fn paint_viewport(
    ui: &mut egui::Ui,
    rect: Rect,
    gpu: &Arc<ViewportGpu>,
    camera: &OrbitCamera,
    _quality: ViewQuality,
    filter: &CropFilter,
    ground: StudioGround,
) {
    let aspect = rect.width() / rect.height().max(1.0);
    let view = camera.view_matrix();
    let view_proj = camera.view_proj(aspect);
    let (fx, fy) = camera.focal_px(rect.width(), rect.height());
    let eye = camera.eye();
    let studio = StudioUniforms {
        inv_view_proj: view_proj.inverse().to_cols_array_2d(),
        eye: [eye.x, eye.y, eye.z, 0.0],
        ground: [
            ground.y,
            ground.half,
            ground.step,
            ground.peak_alpha.clamp(0.04, 0.10),
        ],
        origin: [ground.origin_x, ground.origin_z, ground.fade_r, 0.0],
    };
    let cb = FrameCallback {
        gpu: gpu.clone(),
        view_proj,
        view,
        eye,
        rect,
        focal: [fx, fy],
        filter: filter.clone(),
        studio,
    };
    ui.painter()
        .add(egui_wgpu::Callback::new_paint_callback(rect, cb));
}

/// Ground-plane params for the studio wgpu pass.
#[derive(Debug, Clone, Copy)]
pub struct StudioGround {
    pub y: f32,
    pub half: f32,
    pub step: f32,
    pub origin_x: f32,
    pub origin_z: f32,
    pub fade_r: f32,
    /// Peak grid line alpha (~0.06–0.08).
    pub peak_alpha: f32,
}

impl StudioGround {
    /// Default empty-state grid under the orbit target.
    pub fn from_camera(camera: &OrbitCamera) -> Self {
        let below = if camera.flip_up { 1.0 } else { -1.0 };
        let half = camera.distance.max(2.0);
        let step = (half / 8.0).clamp(0.25, 2.5);
        Self {
            y: camera.target.y + below * camera.distance * 0.35,
            half,
            step,
            origin_x: camera.target.x,
            origin_z: camera.target.z,
            fade_r: half * 0.92,
            peak_alpha: 0.07,
        }
    }

    /// Place the grid under a loaded scene's robust bounds.
    pub fn from_scene(camera: &OrbitCamera, center: Vec3, radius: f32) -> Self {
        let below = if camera.flip_up { 1.0 } else { -1.0 };
        let half = (radius * 2.4).max(1.5);
        let step = (half / 8.0).clamp(0.25, 2.5);
        Self {
            y: center.y + below * radius * 0.92,
            half,
            step,
            origin_x: camera.target.x,
            origin_z: camera.target.z,
            fade_r: half * 0.92,
            peak_alpha: 0.07,
        }
    }
}

/// Number of Gaussians currently resident for draw (after quality stride).
pub fn drawn_splat_count(gpu: &ViewportGpu) -> u32 {
    gpu.drawn_count()
}

const STUDIO_SHADER: &str = r#"
struct StudioUniforms {
    inv_view_proj: mat4x4<f32>,
    eye: vec4<f32>,
    ground: vec4<f32>, // y, half, step, peak_alpha
    origin: vec4<f32>, // cx, cz, fade_r, _
};

@group(0) @binding(0) var<uniform> u: StudioUniforms;

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) ndc: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    // Fullscreen triangle covering NDC [-1,1]^2.
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    let p = pos[vid];
    var out: VsOut;
    out.clip = vec4<f32>(p, 0.0, 1.0);
    out.ndc = p;
    out.uv = p * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5, 0.5);
    return out;
}

fn smoothstep01(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    // Studio vertical gradient #2A2D33 → #0E1013.
    let top = vec3<f32>(0.1647, 0.1765, 0.2000);
    let bot = vec3<f32>(0.0549, 0.0627, 0.0745);
    var col = mix(top, bot, clamp(in.uv.y, 0.0, 1.0));

    // Soft radial vignette toward corners.
    let vig = length(in.uv - vec2<f32>(0.5, 0.5));
    col *= 1.0 - smoothstep01(0.32, 0.92, vig) * 0.42;

    // Reconstruct world ray and intersect constant-Y ground plane.
    let near_h = u.inv_view_proj * vec4<f32>(in.ndc, -1.0, 1.0);
    let far_h = u.inv_view_proj * vec4<f32>(in.ndc, 1.0, 1.0);
    let near = near_h.xyz / max(abs(near_h.w), 1e-5);
    let far = far_h.xyz / max(abs(far_h.w), 1e-5);
    let dir = normalize(far - near);
    let origin = u.eye.xyz;
    let ground_y = u.ground.x;
    let dy = dir.y;
    if (abs(dy) > 1e-5) {
        let t = (ground_y - origin.y) / dy;
        if (t > 0.02) {
            let hit = origin + dir * t;
            let cx = u.origin.x;
            let cz = u.origin.y;
            let fade_r = max(u.origin.z, 1e-3);
            let half = max(u.ground.y, 1e-3);
            let step = max(u.ground.z, 1e-3);
            let peak = u.ground.w;
            let dx = hit.x - cx;
            let dz = hit.z - cz;
            // Outside the drawn square: skip.
            if (abs(dx) <= half && abs(dz) <= half) {
                let uv = vec2<f32>(dx, dz) / step;
                let fw = max(fwidth(uv), vec2<f32>(1e-4, 1e-4));
                let g = abs(fract(uv - 0.5) - 0.5) / fw;
                let line = 1.0 - min(min(g.x, g.y), 1.0);
                // Slightly stronger axes through origin.
                let ax = abs(uv.x) / fw.x;
                let az = abs(uv.y) / fw.y;
                let axis = 1.0 - min(min(ax, az), 1.0);
                let grid = max(line * 0.85, axis * 1.15);
                let dist = length(vec2<f32>(dx, dz)) / fade_r;
                let radial = 1.0 - smoothstep01(0.32, 0.78, dist);
                // Dissolve when looking along the plane (grazing).
                let graze = smoothstep01(0.03, 0.20, abs(dy));
                let a = clamp(peak * grid * radial * graze, 0.0, peak);
                col = mix(col, vec3<f32>(1.0, 1.0, 1.0), a);
                // Soft colored axis hints (very low).
                let ax_a = clamp(peak * 1.6 * axis * radial * graze * (1.0 - min(ax, 1.0)), 0.0, peak * 1.5);
                let az_a = clamp(peak * 1.6 * axis * radial * graze * (1.0 - min(az, 1.0)), 0.0, peak * 1.5);
                // Prefer X vs Z by which axis line is closer.
                if (ax < az) {
                    col = mix(col, vec3<f32>(1.0, 0.27, 0.23), ax_a * 0.55);
                } else {
                    col = mix(col, vec3<f32>(0.04, 0.52, 1.0), az_a * 0.55);
                }
            }
        }
    }
    return vec4<f32>(col, 1.0);
}
"#;

const WIRE_SHADER: &str = r#"
struct WireUniforms {
    view_proj: mat4x4<f32>,
    color: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: WireUniforms;

struct VsOut {
    @builtin(position) clip: vec4<f32>,
};

@vertex
fn vs_main(@location(0) position: vec3<f32>) -> VsOut {
    var out: VsOut;
    out.clip = u.view_proj * vec4<f32>(position, 1.0);
    return out;
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return u.color;
}
"#;

const SHADER: &str = r#"
struct Uniforms {
    view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    viewport: vec4<f32>, // fx, fy, width, height
};

struct Gaussian {
    position: vec3<f32>,
    opacity: f32,
    scale: vec3<f32>,
    _pad0: f32,
    rotation: vec4<f32>,
    color: vec3<f32>,
    _pad1: f32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> splats: array<Gaussian>;
@group(0) @binding(2) var<storage, read> indices: array<u32>;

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
fn vs_main(
    @builtin(vertex_index) vid: u32,
    @builtin(instance_index) iid: u32,
) -> VsOut {
    var corners = array<vec2<f32>, 4>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>(-1.0,  1.0),
        vec2<f32>( 1.0,  1.0),
    );
    let corner = corners[vid];
    let g = splats[indices[iid]];

    var out: VsOut;
    out.color = vec4<f32>(g.color, g.opacity);

    let mean_cam = u.view * vec4<f32>(g.position, 1.0);
    if (mean_cam.z > -0.05) {
        out.clip = vec4<f32>(0.0, 0.0, -1.0, 1.0);
        out.pix_offset = vec2<f32>(0.0);
        out.conic = vec3<f32>(1.0, 0.0, 1.0);
        return out;
    }

    let cov3d = cov3d_from_trs(g.scale, g.rotation);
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

    var center = u.view_proj * vec4<f32>(g.position, 1.0);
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
