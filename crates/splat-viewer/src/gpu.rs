//! wgpu paint-callback viewport for anisotropic 3DGS.
//!
//! Splats live in a storage buffer uploaded once; orbit only rewrites a `u32`
//! index buffer used as `splats[indices[instance_index]]` in the vertex shader.
//! Crop cull rebuilds a cached kept-index list; depth sort runs on a background
//! thread (draw previous order until the new sort swaps in).

use crate::sh::pack_sh_rest_f16;
use crate::sort::{AsyncDepthSorter, MIN_DRAW_OPACITY};
use crate::{OrbitCamera, SplatScene, ViewQuality};
use eframe::egui_wgpu::{self, wgpu};
use egui::{PaintCallbackInfo, Rect};
use glam::{Mat4, Vec3};
use splat_core::{CropFilter, Obb};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use wgpu::util::DeviceExt;

/// Base per-splat attributes — kept at 64 bytes so 2M fits common storage limits.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuGaussian {
    position: [f32; 3],
    opacity: f32,
    scale: [f32; 3],
    /// `0` = SH-0 only; `1..3` = evaluate that degree in the vertex shader.
    sh_degree: u32,
    rotation: [f32; 4],
    f_dc: [f32; 3],
    _pad1: f32,
}

const _: () = assert!(std::mem::size_of::<GpuGaussian>() == 64);

/// Separate SH rest buffer: 45× f16 → 24× `u32` (96 bytes) per splat.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuShRest {
    packed: [u32; 24],
}

struct PendingUpload {
    gaussians: Vec<GpuGaussian>,
    sh_rest: Vec<GpuShRest>,
    /// Epoch captured at queue time — apply this in `prepare`, never re-load the atomic.
    scene_epoch: u64,
}

/// Exact size for small buffers; 64 KiB chunks for large ones (no power-of-two blowup).
fn storage_buffer_capacity(need: u64, min: u64) -> u64 {
    const CHUNK: u64 = 64 * 1024;
    let need = need.max(min);
    if need <= CHUNK {
        need
    } else {
        need.div_ceil(CHUNK) * CHUNK
    }
}

/// Cull-relevant crop fields (ignore `show_wireframe` / reset snapshot).
fn crop_cull_key(f: &CropFilter) -> (bool, splat_core::Obb, bool, f32) {
    // A wireframe-only edit changes shader uniforms, never the sort order.
    (
        f.crop_enabled,
        if f.crop_enabled {
            f.obb
        } else {
            Default::default()
        },
        f.max_scale_enabled,
        if f.max_scale_enabled {
            f.max_scale
        } else {
            0.0
        },
    )
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    view_proj: [[f32; 4]; 4],
    view: [[f32; 4]; 4],
    /// focal_x, focal_y, width, height
    viewport: [f32; 4],
    /// Camera eye xyz; w marks orthographic projection.
    camera_pos: [f32; 4],
    box_center: [f32; 4],
    box_axes: [[f32; 4]; 3],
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
    /// Camera eye xyz; w marks orthographic projection.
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
    sh_rest_buf: Option<wgpu::Buffer>,
    sh_rest_capacity: u64,
    index_buf: Option<wgpu::Buffer>,
    index_capacity: u64,
    instance_count: u32,
    /// CPU-side positions for depth keys (matches uploaded splat order).
    positions: Arc<Vec<[f32; 3]>>,
    /// Linear scales matching `positions` (for max-scale cull).
    scales: Vec<[f32; 3]>,
    /// Last uploaded draw order (double-buffered vs. in-flight sort).
    indices: Vec<u32>,
    /// Crop-filtered index list; recomputed only when cull-relevant crop fields change.
    kept_indices: Arc<Vec<u32>>,
    last_direction: Vec3,
    splats_dirty: bool,
    /// Last cull key applied to the kept-index cache.
    last_cull_key: Option<(bool, splat_core::Obb, bool, f32)>,
    /// Discard older results when membership changes, even within one scene.
    min_sort_gen: u64,
    /// Scene upload epoch — reject stale background sorts after hot-swap / clear.
    scene_epoch: u64,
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
    pending: Mutex<Option<PendingUpload>>,
    sorter: AsyncDepthSorter,
    /// Bumped on every `upload_scene` / `clear` so stale sorts are rejected.
    scene_epoch: AtomicU64,
}

impl ViewportGpu {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(None),
            pending: Mutex::new(None),
            sorter: AsyncDepthSorter::spawn(),
            scene_epoch: AtomicU64::new(1),
        })
    }

    pub fn upload_scene(&self, scene: &SplatScene, quality: ViewQuality) {
        let step = quality.sample_stride();
        let boost = quality.scale_boost();
        let mut gaussians = Vec::with_capacity(scene.len().div_ceil(step));
        let mut sh_rest = Vec::with_capacity(scene.len().div_ceil(step));
        for (i, g) in scene.gaussians.iter().enumerate() {
            if i % step != 0 {
                continue;
            }
            if g.opacity < MIN_DRAW_OPACITY {
                continue;
            }
            gaussians.push(GpuGaussian {
                position: g.position.to_array(),
                opacity: g.opacity,
                scale: (g.scale * boost).to_array(),
                sh_degree: u32::from(g.sh_degree),
                rotation: g.rotation,
                f_dc: g.f_dc,
                _pad1: 0.0,
            });
            sh_rest.push(GpuShRest {
                packed: pack_sh_rest_f16(&g.sh_rest),
            });
        }
        let scene_epoch = self.scene_epoch.fetch_add(1, Ordering::AcqRel) + 1;
        *self.pending.lock().expect("viewport pending") = Some(PendingUpload {
            gaussians,
            sh_rest,
            scene_epoch,
        });
    }

    pub fn clear(&self) {
        let scene_epoch = self.scene_epoch.fetch_add(1, Ordering::AcqRel) + 1;
        *self.pending.lock().expect("viewport pending") = Some(PendingUpload {
            gaussians: Vec::new(),
            sh_rest: Vec::new(),
            scene_epoch,
        });
    }

    /// True when a background sort finished — caller should `request_repaint`.
    pub fn take_sort_needs_repaint(&self) -> bool {
        self.sorter.take_needs_repaint()
    }

    fn drawn_count(&self) -> u32 {
        if let Some(pending) = self.pending.lock().expect("viewport pending").as_ref() {
            return pending.gaussians.len().min(u32::MAX as usize) as u32;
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
            // Use the epoch attached at queue time — do not re-load the atomic
            // (a live-preview upload/clear can bump it after we took `pending`).
            res.scene_epoch = data.scene_epoch;
            res.splats_dirty = true;
            res.last_direction = Vec3::splat(f32::NAN);
            res.last_cull_key = None;
        }

        // Panning and dollying shift all depths by the same amount.
        let direction = self.view.row(2).truncate();
        let rotated = (res.last_direction - direction).length_squared() > 1e-10;
        let cull_key = crop_cull_key(&self.filter);
        let filter_changed = res.last_cull_key.as_ref() != Some(&cull_key);
        // Recompute crop kept-index cache only when cull-relevant fields (or scene)
        // change — never on every camera orbit or wireframe toggle.
        if res.splats_dirty || filter_changed {
            let kept = if self.filter.culling_active() {
                self.filter.kept_indices(&res.positions, &res.scales)
            } else {
                (0..res.positions.len() as u32).collect()
            };
            res.kept_indices = Arc::new(kept);
            res.last_cull_key = Some(cull_key);
            // Bootstrap draw order with unsorted kept list until the sort lands.
            res.instance_count = res.kept_indices.len() as u32;
            if res.indices.as_slice() != res.kept_indices.as_slice() {
                let kept = res.kept_indices.as_ref().clone();
                upload_indices(device, queue, res, &kept);
                res.indices = kept;
            }
            res.splats_dirty = false;
            res.min_sort_gen = self.gpu.sorter.submit(
                res.scene_epoch,
                self.view,
                Arc::clone(&res.positions),
                Arc::clone(&res.kept_indices),
            );
            res.last_direction = direction;
        } else if rotated {
            // Keep accepting camera sorts for this selection during continuous orbit.
            self.gpu.sorter.submit(
                res.scene_epoch,
                self.view,
                Arc::clone(&res.positions),
                Arc::clone(&res.kept_indices),
            );
            res.last_direction = direction;
        }

        if let Some(done) = self.gpu.sorter.take_ready(res.min_sort_gen) {
            // Reject sorts from a superseded scene upload / clear.
            if done.scene_epoch == res.scene_epoch {
                upload_indices(device, queue, res, &done.indices);
                res.instance_count = done.indices.len() as u32;
                res.indices = done.indices;
            }
        }

        let obb = &self.filter.obb;
        let rotation = obb.rotation_matrix();
        let fade = self.filter.show_wireframe && !self.filter.crop_enabled;
        let uniforms = Uniforms {
            box_center: [
                obb.center[0],
                obb.center[1],
                obb.center[2],
                if fade { 1.0 } else { 0.0 },
            ],
            box_axes: std::array::from_fn(|i| {
                [
                    rotation[0][i],
                    rotation[1][i],
                    rotation[2][i],
                    0.5 * obb.size[i],
                ]
            }),
            view_proj: self.view_proj.to_cols_array_2d(),
            view: self.view.to_cols_array_2d(),
            viewport: [
                self.focal[0],
                self.focal[1],
                self.rect.width().max(1.0),
                self.rect.height().max(1.0),
            ],
            camera_pos: [self.eye.x, self.eye.y, self.eye.z, self.studio.eye[3]],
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
        if res.instance_count > 0
            && res.splat_buf.is_some()
            && res.sh_rest_buf.is_some()
            && res.index_buf.is_some()
        {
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
            wgpu::BindGroupLayoutEntry {
                binding: 3,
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
    let sh_rest_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("splat_sh_rest_empty"),
        size: 96,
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
        &sh_rest_buf,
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
        sh_rest_buf: Some(sh_rest_buf),
        sh_rest_capacity: 96,
        index_buf: Some(index_buf),
        index_capacity: 16,
        instance_count: 0,
        positions: Arc::new(Vec::new()),
        scales: Vec::new(),
        indices: Vec::new(),
        kept_indices: Arc::new(Vec::new()),
        last_direction: Vec3::splat(f32::NAN),
        splats_dirty: false,
        last_cull_key: None,
        min_sort_gen: 0,
        scene_epoch: 0,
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
    sh_rest_buf: &wgpu::Buffer,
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
            wgpu::BindGroupEntry {
                binding: 3,
                resource: sh_rest_buf.as_entire_binding(),
            },
        ],
    })
}

fn rebuild_bind_group(device: &wgpu::Device, res: &mut GpuResources) {
    if let (Some(splat), Some(index), Some(sh)) = (
        res.splat_buf.as_ref(),
        res.index_buf.as_ref(),
        res.sh_rest_buf.as_ref(),
    ) {
        res.bind_group = make_bind_group(
            device,
            &res.bind_group_layout,
            &res.uniform_buf,
            splat,
            index,
            sh,
        );
    }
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
    data: &PendingUpload,
) {
    res.positions = Arc::new(data.gaussians.iter().map(|g| g.position).collect());
    res.scales = data.gaussians.iter().map(|g| g.scale).collect();
    res.instance_count = data.gaussians.len() as u32;

    let splat_bytes = bytemuck::cast_slice(&data.gaussians);
    let splat_need = (splat_bytes.len() as u64).max(64);
    let mut realloc = false;
    if res.splat_buf.is_none() || res.splat_capacity < splat_need {
        let capacity = storage_buffer_capacity(splat_need, 64);
        let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("splat_storage"),
            contents: &vec![0u8; capacity as usize],
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        res.splat_capacity = capacity;
        res.splat_buf = Some(buf);
        realloc = true;
    }
    if let Some(buf) = res.splat_buf.as_ref() {
        if !splat_bytes.is_empty() {
            queue.write_buffer(buf, 0, splat_bytes);
        }
    }

    let sh_bytes = bytemuck::cast_slice(&data.sh_rest);
    let sh_need = (sh_bytes.len() as u64).max(96);
    if res.sh_rest_buf.is_none() || res.sh_rest_capacity < sh_need {
        let capacity = storage_buffer_capacity(sh_need, 96);
        let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("splat_sh_rest"),
            contents: &vec![0u8; capacity as usize],
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        res.sh_rest_capacity = capacity;
        res.sh_rest_buf = Some(buf);
        realloc = true;
    }
    if let Some(buf) = res.sh_rest_buf.as_ref() {
        if !sh_bytes.is_empty() {
            queue.write_buffer(buf, 0, sh_bytes);
        }
    }

    if realloc {
        rebuild_bind_group(device, res);
    }
}

fn upload_indices(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    res: &mut GpuResources,
    indices: &[u32],
) {
    let bytes = bytemuck::cast_slice(indices);
    let need = (bytes.len() as u64).max(16);
    let realloc = res.index_buf.is_none() || res.index_capacity < need;
    if realloc {
        let capacity = storage_buffer_capacity(need, 16);
        let buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("splat_indices"),
            contents: &vec![0u8; capacity as usize],
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        res.index_capacity = capacity;
        res.index_buf = Some(buf);
        rebuild_bind_group(device, res);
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
    // Evaluate the backdrop in floor coordinates. The splat pass stays
    // in reconstruction coordinates, including SH directions and crop tests.
    let (inv, grid_eye, ground) = if let Some((q, origin)) = camera.grid {
        let to_grid = Mat4::from_rotation_translation(q, origin).inverse();
        (
            to_grid * view_proj.inverse(),
            to_grid.transform_point3(eye),
            StudioGround {
                y: 0.,
                origin_x: 0.,
                origin_z: 0.,
                peak_alpha: 0.10,
                ..ground
            },
        )
    } else {
        (view_proj.inverse(), eye, ground)
    };
    let studio = StudioUniforms {
        inv_view_proj: inv.to_cols_array_2d(),
        eye: [
            grid_eye.x,
            grid_eye.y,
            grid_eye.z,
            camera.orthographic as u8 as f32,
        ],
        ground: [
            ground.y,
            ground.half,
            ground.step,
            ground.peak_alpha.clamp(0.04, 0.10),
        ],
        origin: [
            ground.origin_x,
            ground.origin_z,
            ground.fade_r,
            camera.grid.is_some() as u8 as f32,
        ],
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
    let near_h = u.inv_view_proj * vec4<f32>(in.ndc, 0.0, 1.0);
    let far_h = u.inv_view_proj * vec4<f32>(in.ndc, 1.0, 1.0);
    let near = near_h.xyz / max(abs(near_h.w), 1e-5);
    let far = far_h.xyz / max(abs(far_h.w), 1e-5);
    let dir = normalize(far - near);
    let origin = select(u.eye.xyz,near,u.eye.w > 0.5);
    let ground_y = u.ground.x;
    let dy = dir.y;
    let cx = u.origin.x;
    let cz = u.origin.y;
    let fade_r = max(u.origin.z, 1e-3);
    let half = max(u.ground.y, 1e-3);
    let step = max(u.ground.z, 1e-3);
    let peak = u.ground.w;

    // Stable plane hit for derivatives (even when nearly parallel / behind).
    let dy_safe = select(dy, 1e-5 * select(-1.0, 1.0, dy >= 0.0), abs(dy) <= 1e-5);
    let t_raw = (ground_y - origin.y) / dy_safe;
    let hit = origin + dir * t_raw;
    let uv = vec2<f32>(hit.x - cx, hit.z - cz) / step;
    // HARD: fwidth must run unconditionally before any divergent branches.
    let fw = max(fwidth(uv), vec2<f32>(1e-4, 1e-4));

    // Edge-on orthographic views show the floor as a one-pixel datum.
    let height_px = abs(origin.y-ground_y) / max(fwidth(origin.y), 1e-7);
    if (u.origin.w > 0.5 && u.eye.w > 0.5 && abs(dy) < 1e-5) {
        col = mix(col, vec3<f32>(0.10,0.80,0.67), 0.62 * (1.0-smoothstep01(0.15,1.1,height_px)));
    }
    let on_plane = abs(dy) > 1e-5 && t_raw > 0.02;
    let dx = hit.x - cx;
    let dz = hit.z - cz;
    let in_square = abs(dx) <= half && abs(dz) <= half;
    if (on_plane && in_square) {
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
    camera_pos: vec4<f32>,
    box_center: vec4<f32>,
    box_axes: array<vec4<f32>, 3>,
};

struct Gaussian {
    position: vec3<f32>,
    opacity: f32,
    scale: vec3<f32>,
    sh_degree: u32,
    rotation: vec4<f32>,
    f_dc: vec3<f32>,
    _pad1: f32,
};

struct ShRest {
    packed: array<u32, 24>,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> splats: array<Gaussian>;
@group(0) @binding(2) var<storage, read> indices: array<u32>;
@group(0) @binding(3) var<storage, read> sh_rests: array<ShRest>;

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) pix_offset: vec2<f32>,
    @location(1) conic: vec3<f32>,
    @location(2) color: vec4<f32>,
};

const SH_C0: f32 = 0.28209479177387814;
const SH_C1: f32 = 0.4886025119029199;
const SH_C2: array<f32, 5> = array<f32, 5>(
    1.0925484305920792,
    -1.0925484305920792,
    0.31539156525252005,
    -1.0925484305920792,
    0.5462742152960396,
);
const SH_C3: array<f32, 7> = array<f32, 7>(
    -0.5900435899266435,
    2.890611442640554,
    -0.4570457994644658,
    0.3731763325901154,
    -0.4570457994644658,
    1.445305721320277,
    -0.5900435899266435,
);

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

fn sh_rest_at(rest: ShRest, i: u32) -> f32 {
    let word = rest.packed[i / 2u];
    let pair = unpack2x16float(word);
    if ((i % 2u) == 0u) {
        return pair.x;
    }
    return pair.y;
}

fn eval_sh_rgb(g: Gaussian, rest: ShRest, dir: vec3<f32>) -> vec3<f32> {
    let x = dir.x;
    let y = dir.y;
    let z = dir.z;
    var rgb = SH_C0 * g.f_dc;
    if (g.sh_degree == 0u) {
        return max(rgb + vec3<f32>(0.5), vec3<f32>(0.0));
    }
    // Fixed 15-per-channel layout (reindexed from PLY stride 3/8/15 at load).
    let r1 = sh_rest_at(rest, 0u);
    let g1 = sh_rest_at(rest, 15u);
    let b1 = sh_rest_at(rest, 30u);
    let r2 = sh_rest_at(rest, 1u);
    let g2 = sh_rest_at(rest, 16u);
    let b2 = sh_rest_at(rest, 31u);
    let r3 = sh_rest_at(rest, 2u);
    let g3 = sh_rest_at(rest, 17u);
    let b3 = sh_rest_at(rest, 32u);
    rgb = rgb - SH_C1 * y * vec3<f32>(r1, g1, b1)
              + SH_C1 * z * vec3<f32>(r2, g2, b2)
              - SH_C1 * x * vec3<f32>(r3, g3, b3);
    if (g.sh_degree >= 2u) {
        let xx = x * x;
        let yy = y * y;
        let zz = z * z;
        let xy = x * y;
        let yz = y * z;
        let xz = x * z;
        rgb = rgb
            + SH_C2[0] * xy * vec3<f32>(sh_rest_at(rest, 3u), sh_rest_at(rest, 18u), sh_rest_at(rest, 33u))
            + SH_C2[1] * yz * vec3<f32>(sh_rest_at(rest, 4u), sh_rest_at(rest, 19u), sh_rest_at(rest, 34u))
            + SH_C2[2] * (2.0 * zz - xx - yy) * vec3<f32>(sh_rest_at(rest, 5u), sh_rest_at(rest, 20u), sh_rest_at(rest, 35u))
            + SH_C2[3] * xz * vec3<f32>(sh_rest_at(rest, 6u), sh_rest_at(rest, 21u), sh_rest_at(rest, 36u))
            + SH_C2[4] * (xx - yy) * vec3<f32>(sh_rest_at(rest, 7u), sh_rest_at(rest, 22u), sh_rest_at(rest, 37u));
        if (g.sh_degree >= 3u) {
            rgb = rgb
                + SH_C3[0] * y * (3.0 * xx - yy) * vec3<f32>(sh_rest_at(rest, 8u), sh_rest_at(rest, 23u), sh_rest_at(rest, 38u))
                + SH_C3[1] * xy * z * vec3<f32>(sh_rest_at(rest, 9u), sh_rest_at(rest, 24u), sh_rest_at(rest, 39u))
                + SH_C3[2] * y * (4.0 * zz - xx - yy) * vec3<f32>(sh_rest_at(rest, 10u), sh_rest_at(rest, 25u), sh_rest_at(rest, 40u))
                + SH_C3[3] * z * (2.0 * zz - 3.0 * xx - 3.0 * yy) * vec3<f32>(sh_rest_at(rest, 11u), sh_rest_at(rest, 26u), sh_rest_at(rest, 41u))
                + SH_C3[4] * x * (4.0 * zz - xx - yy) * vec3<f32>(sh_rest_at(rest, 12u), sh_rest_at(rest, 27u), sh_rest_at(rest, 42u))
                + SH_C3[5] * z * (xx - yy) * vec3<f32>(sh_rest_at(rest, 13u), sh_rest_at(rest, 28u), sh_rest_at(rest, 43u))
                + SH_C3[6] * x * (xx - 3.0 * yy) * vec3<f32>(sh_rest_at(rest, 14u), sh_rest_at(rest, 29u), sh_rest_at(rest, 44u));
        }
    }
    return max(rgb + vec3<f32>(0.5), vec3<f32>(0.0));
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
    let idx = indices[iid];
    let g = splats[idx];
    let rest = sh_rests[idx];

    let ortho = u.camera_pos.w > 0.5;
    let view_dir = select(normalize(g.position - u.camera_pos.xyz), -vec3<f32>(u.view[0].z,u.view[1].z,u.view[2].z),ortho);
    var rgb = eval_sh_rgb(g, rest, view_dir);
    var opacity = g.opacity;
    if (u.box_center.w > 0.5) {
        let d = g.position - u.box_center.xyz;
        if (abs(dot(d,u.box_axes[0].xyz)) > u.box_axes[0].w ||
            abs(dot(d,u.box_axes[1].xyz)) > u.box_axes[1].w ||
            abs(dot(d,u.box_axes[2].xyz)) > u.box_axes[2].w) {
            rgb = vec3<f32>(dot(rgb, vec3<f32>(0.2126,0.7152,0.0722)));
            opacity *= 0.24;
        }
    }

    var out: VsOut;
    out.color = vec4<f32>(rgb, opacity);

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
    let jz = select(1.0 / t.z,1.0,ortho);
    // Column-major perspective Jacobian (WGSL mat3x3 takes columns):
    //   | fx/z   0    -fx*x/z^2 |
    //   | 0     fy/z  -fy*y/z^2 |
    //   | 0      0      0        |
    let j = mat3x3<f32>(
        vec3<f32>(fx * jz, 0.0, 0.0),
        vec3<f32>(0.0, fy * jz, 0.0),
        select(vec3<f32>(-fx * t.x * jz * jz, -fy * t.y * jz * jz, 0.0),vec3<f32>(0.0),ortho),
    );
    let t_mat = j * w;
    let cov = t_mat * cov3d * transpose(t_mat);
    // Mip-Splatting / gsplat --antialiased: low-pass + opacity compensation.
    let eps2d = 0.3;
    let a0 = cov[0][0];
    let b0 = cov[0][1];
    let c0 = cov[1][1];
    let det_orig = a0 * c0 - b0 * b0;
    var a = a0 + eps2d;
    var b = b0;
    var c = c0 + eps2d;
    let det_blur = a * c - b * b;
    if (det_blur <= 1e-8) {
        out.clip = vec4<f32>(0.0, 0.0, -1.0, 1.0);
        out.pix_offset = vec2<f32>(0.0);
        out.conic = vec3<f32>(1.0, 0.0, 1.0);
        return out;
    }
    let compensation = sqrt(max(0.0, det_orig / det_blur));
    out.color = vec4<f32>(rgb, opacity * compensation);
    let det_inv = 1.0 / det_blur;
    out.conic = vec3<f32>(c * det_inv, -b * det_inv, a * det_inv);

    let mid = 0.5 * (a + c);
    let diag = a - c;
    let lambda1 = mid + sqrt(max(0.1, 0.25 * diag * diag + b * b));
    let lambda2 = mid - sqrt(max(0.1, 0.25 * diag * diag + b * b));
    let width = max(u.viewport.z, 1.0);
    let height = max(u.viewport.w, 1.0);
    // Clamp screen-space radius so giant cov never covers the whole frame.
    let max_radius = 0.35 * max(max(width, height), 1.0);
    // Opacity-aware quad extent (replaces fixed 3σ): sqrt(2 ln(255 α)), max 3.
    let extent_sigma = min(3.0, sqrt(2.0 * log(max(255.0 * g.opacity, 1.0001))));
    let radius1 = min(extent_sigma * sqrt(lambda1), max_radius);
    let radius2 = min(extent_sigma * sqrt(max(lambda2, 0.1)), max_radius);

    var axis1 = vec2<f32>(1.0, 0.0);
    if (abs(b) > 1e-6 || abs(a - lambda1) > 1e-6) {
        axis1 = normalize(vec2<f32>(b, lambda1 - a));
    }
    let axis2 = vec2<f32>(-axis1.y, axis1.x);
    let extent = corner.x * axis1 * radius1 + corner.y * axis2 * radius2;
    out.pix_offset = extent;

    var center = u.view_proj * vec4<f32>(g.position, 1.0);
    let wclip = max(abs(center.w), 1e-4);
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

#[cfg(test)]
#[test]
fn wireframe_edit_keeps_sort_cache_until_cropping() {
    let mut f = CropFilter::default();
    let key = crop_cull_key(&f);
    f.show_wireframe = true;
    f.obb.center[0] = 20.;
    assert_eq!(key, crop_cull_key(&f));
    f.crop_enabled = true;
    assert_ne!(key, crop_cull_key(&f));
}

#[cfg(test)]
mod ewa_math {
    /// Perspective Jacobian in **column-major** layout matching WGSL `mat3x3` columns.
    pub fn perspective_jacobian_columns(fx: f32, fy: f32, t: [f32; 3]) -> [[f32; 3]; 3] {
        let jz = 1.0 / t[2];
        [
            [fx * jz, 0.0, 0.0],
            [0.0, fy * jz, 0.0],
            [-fx * t[0] * jz * jz, -fy * t[1] * jz * jz, 0.0],
        ]
    }

    fn mat3_mul(a: [[f32; 3]; 3], b: [[f32; 3]; 3]) -> [[f32; 3]; 3] {
        let mut out = [[0.0f32; 3]; 3];
        for c in 0..3 {
            for r in 0..3 {
                out[c][r] = a[0][r] * b[c][0] + a[1][r] * b[c][1] + a[2][r] * b[c][2];
            }
        }
        out
    }

    fn mat3_transpose(m: [[f32; 3]; 3]) -> [[f32; 3]; 3] {
        [
            [m[0][0], m[1][0], m[2][0]],
            [m[0][1], m[1][1], m[2][1]],
            [m[0][2], m[1][2], m[2][2]],
        ]
    }

    /// Screen-space covariance via EWA: `J * W * Σ * Wᵀ * Jᵀ` (upper-left 2×2).
    pub fn ewa_cov2d_compensated(
        j_cols: [[f32; 3]; 3],
        w_cols: [[f32; 3]; 3],
        cov3d_cols: [[f32; 3]; 3],
        eps2d: f32,
    ) -> (f32, f32, f32, f32) {
        let t_mat = mat3_mul(j_cols, w_cols);
        let tmp = mat3_mul(t_mat, cov3d_cols);
        let cov = mat3_mul(tmp, mat3_transpose(t_mat));
        let a0 = cov[0][0];
        let b0 = cov[0][1];
        let c0 = cov[1][1];
        let det_orig = a0 * c0 - b0 * b0;
        let a = a0 + eps2d;
        let b = b0;
        let c = c0 + eps2d;
        let det_blur = a * c - b * b;
        let compensation = if det_blur > 1e-12 {
            (det_orig / det_blur).max(0.0).sqrt()
        } else {
            0.0
        };
        (a, b, c, compensation)
    }
}

#[cfg(test)]
mod tests {
    use super::ewa_math::*;

    #[test]
    fn jacobian_columns_match_row_form() {
        let fx = 800.0;
        let fy = 600.0;
        let t = [0.5, -0.25, -2.0];
        let j = perspective_jacobian_columns(fx, fy, t);
        let jz = 1.0 / t[2];
        // Column 0 / 1 are the focal terms; column 2 holds the perspective terms.
        assert!((j[0][0] - fx * jz).abs() < 1e-5);
        assert!((j[1][1] - fy * jz).abs() < 1e-5);
        assert!((j[2][0] - (-fx * t[0] * jz * jz)).abs() < 1e-5);
        assert!((j[2][1] - (-fy * t[1] * jz * jz)).abs() < 1e-5);
        assert_eq!(j[0][1], 0.0);
        assert_eq!(j[0][2], 0.0);
        assert_eq!(j[1][0], 0.0);
        assert_eq!(j[1][2], 0.0);
    }

    #[test]
    fn ewa_j_cov_jt_isotropic_at_optical_axis() {
        // Identity view, unit isotropic Σ, mean on -Z axis → diagonal cov2d.
        let fx = 100.0;
        let fy = 100.0;
        let t = [0.0, 0.0, -2.0];
        let j = perspective_jacobian_columns(fx, fy, t);
        let w = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let sigma = 0.25f32;
        let cov3d = [[sigma, 0.0, 0.0], [0.0, sigma, 0.0], [0.0, 0.0, sigma]];
        let (a, b, c, comp) = ewa_cov2d_compensated(j, w, cov3d, 0.3);
        // Σ' = (fx/z)² * σ on both diagonals before blur.
        let expected = (fx / t[2]).powi(2) * sigma;
        assert!(
            (a - 0.3 - expected).abs() < 1e-4,
            "a={a} expected {}",
            expected + 0.3
        );
        assert!((c - 0.3 - expected).abs() < 1e-4);
        assert!(b.abs() < 1e-5);
        assert!(comp > 0.0 && comp <= 1.0);
        // Compensation must shrink opacity when low-pass grows det.
        let det_orig = expected * expected;
        let det_blur = (expected + 0.3) * (expected + 0.3);
        let expect_comp = (det_orig / det_blur).sqrt();
        assert!((comp - expect_comp).abs() < 1e-4);
    }

    #[test]
    fn transposed_j_would_break_off_axis_ewa() {
        // Off-axis mean: correct J puts perspective terms in column 2.
        // A row-major-mistaken constructor (old bug) zeros those coupling terms
        // into the wrong places and yields a mismatched cov2d.
        let fx = 200.0;
        let fy = 150.0;
        let t = [1.0, 0.5, -3.0];
        let j_ok = perspective_jacobian_columns(fx, fy, t);
        // Simulate the old transposed constructor (passed row vectors as columns).
        let jz = 1.0 / t[2];
        let j_bad = [
            [fx * jz, 0.0, -fx * t[0] * jz * jz],
            [0.0, fy * jz, -fy * t[1] * jz * jz],
            [0.0, 0.0, 0.0],
        ];
        let w = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let cov3d = [[0.4, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.2]];
        let (a_ok, b_ok, c_ok, _) = ewa_cov2d_compensated(j_ok, w, cov3d, 0.3);
        let (a_bad, b_bad, c_bad, _) = ewa_cov2d_compensated(j_bad, w, cov3d, 0.3);
        let diff = (a_ok - a_bad).abs() + (b_ok - b_bad).abs() + (c_ok - c_bad).abs();
        assert!(
            diff > 1e-3,
            "expected transposed J to disagree (diff={diff})"
        );
    }
}
