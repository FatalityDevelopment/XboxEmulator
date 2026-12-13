//! Vulkan through `ash`: the crate's only `unsafe` code.
//!
//! Everything above this module is safe Rust because of what it allows:
//!
//! - Buffers and pipelines keep the device alive (`Arc<Shared>`), so no
//!   handle is used or destroyed after its device.
//! - [`Vulkan::submit`] records the commands, submits them and waits for
//!   them to finish before returning: the GPU never runs while Rust code
//!   can touch a buffer, so host access to mapped memory never races it.
//! - [`Vulkan::submit_async`] returns without waiting; up to [`IN_FLIGHT`]
//!   submissions run at once, each with its own command buffer,
//!   descriptor pool and fence, reused only after its fence is waited for.
//!   It counts the host-visible buffers it uses as busy until it is waited
//!   for, and host reads and writes of a busy buffer panic instead of
//!   racing the GPU; device-local buffers Rust code cannot touch at all.
//!   Each submission starts with a barrier on all earlier work in the
//!   queue, so the GPU runs submissions one after another as if each had
//!   been waited for. Buffers and pipelines wait for the device to be idle
//!   before they are destroyed.
//! - Copies and dispatches are checked against the buffers' sizes and the
//!   pipelines' layouts before they are recorded, and the device runs with
//!   `robustBufferAccess`, so a shader indexing out of bounds cannot touch
//!   memory outside its buffers. (What such an access does inside them is
//!   up to the device: reads may return zero or any of the buffer's
//!   values, and writes may land anywhere in the buffer. The shaders stay
//!   in bounds; this is a safety net, not behaviour they rely on.)
#![allow(unsafe_code)]

use std::{
    ptr::NonNull,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use ash::vk;

const _: () = assert!(cfg!(target_endian = "little"), "words are copied as they are");

/// Why the GPU could not be used.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error(pub(crate) String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

/// A failed Vulkan call.
fn failed(call: &str) -> impl FnOnce(vk::Result) -> Error + '_ {
    move |result| Error(format!("{call}: {result}"))
}

/// The device and instance, destroyed when the last user lets go.
struct Shared {
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
}

impl Drop for Shared {
    fn drop(&mut self) {
        // SAFETY: every object created from the device holds this `Arc`, so
        // all of them have been destroyed, and nothing is running (each
        // submission is waited for).
        unsafe {
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

/// Where a buffer lives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Memory {
    /// GPU memory, for shaders.
    Device,
    /// Host-visible, coherent memory mapped for the CPU, which mostly
    /// writes it: staging for uploads.
    Host,
    /// Host-visible, coherent memory the CPU reads back: cached for the
    /// CPU where the device has such a type. Discrete GPUs list uncached
    /// (write-combined) host memory first, and CPU reads of that are many
    /// times slower than of cached memory.
    Readback,
}

impl Memory {
    /// The memory type for a buffer of this kind: the first of `types`
    /// (the device's, in its order) allowed by `allowed` (a bit per type)
    /// with the required properties, preferring cached memory for
    /// [`Memory::Readback`]. The Vulkan spec orders types so the first
    /// match is the best one for the properties asked for; it also
    /// guarantees a host-visible, coherent type for every buffer.
    pub(crate) fn pick(self, types: &[vk::MemoryPropertyFlags], allowed: u32) -> Option<usize> {
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let (required, preferred) = match self {
            Memory::Device => {
                (vk::MemoryPropertyFlags::DEVICE_LOCAL, vk::MemoryPropertyFlags::empty())
            }
            Memory::Host => (host, vk::MemoryPropertyFlags::empty()),
            Memory::Readback => (host, vk::MemoryPropertyFlags::HOST_CACHED),
        };
        let fits = |wanted: vk::MemoryPropertyFlags| {
            types.iter().enumerate().position(|(index, flags)| {
                index < 32 && allowed & (1 << index) != 0 && flags.contains(wanted)
            })
        };
        fits(required | preferred).or_else(|| fits(required))
    }
}

/// A storage buffer.
pub(crate) struct Buffer {
    shared: Arc<Shared>,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size: u64,
    /// The mapping of a host-visible buffer.
    mapped: Option<NonNull<u8>>,
    /// How many uses of the buffer by running asynchronous submissions
    /// there are.
    busy: Arc<AtomicUsize>,
}

// SAFETY: the mapping is only reached through `&mut self` (writes) or
// `&self` (reads) while no GPU work using the buffer is in flight (see the
// module docs).
unsafe impl Send for Buffer {}

impl Buffer {
    /// Size in bytes.
    pub(crate) fn size(&self) -> u64 {
        self.size
    }

    /// Whether the buffer is host-visible (the host can touch it).
    fn is_host(&self) -> bool {
        self.mapped.is_some()
    }

    /// Whether an asynchronous submission using the buffer is running.
    pub(crate) fn is_busy(&self) -> bool {
        self.busy.load(Ordering::Acquire) > 0
    }

    /// Copies `bytes` to `offset` of a host buffer.
    ///
    /// # Panics
    ///
    /// If the buffer is not a host buffer or the bytes do not fit.
    pub(crate) fn write(&mut self, offset: usize, bytes: &[u8]) {
        let mapped = self.mapped.expect("a host buffer");
        assert!(!self.is_busy(), "a buffer the GPU is using");
        let end = offset.checked_add(bytes.len()).expect("no overflow");
        assert!(end as u64 <= self.size, "{end} bytes in a {}-byte buffer", self.size);
        // SAFETY: `offset..end` lies inside the mapping (checked above),
        // which no GPU work is using (not busy, and synchronous submissions
        // are waited for), and `bytes` cannot overlap it.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), mapped.as_ptr().add(offset), bytes.len());
        }
    }

    /// Copies `words` (little-endian, as the device reads them) to
    /// `offset` of a host buffer.
    ///
    /// # Panics
    ///
    /// As [`Buffer::write`].
    pub(crate) fn write_words(&mut self, offset: usize, words: &[u32]) {
        let mapped = self.mapped.expect("a host buffer");
        assert!(!self.is_busy(), "a buffer the GPU is using");
        let bytes = std::mem::size_of_val(words);
        let end = offset.checked_add(bytes).expect("no overflow");
        assert!(end as u64 <= self.size, "{end} bytes in a {}-byte buffer", self.size);
        // SAFETY: as in `write`; x86 and ARM hosts are little-endian, as
        // Vulkan devices read these words (checked at compile time below).
        unsafe {
            std::ptr::copy_nonoverlapping(
                words.as_ptr().cast::<u8>(),
                mapped.as_ptr().add(offset),
                bytes,
            );
        }
    }

    /// Copies `out.len()` bytes from `offset` of a host buffer.
    ///
    /// # Panics
    ///
    /// If the buffer is not a host buffer or the range does not fit.
    pub(crate) fn read(&self, offset: usize, out: &mut [u8]) {
        let mapped = self.mapped.expect("a host buffer");
        assert!(!self.is_busy(), "a buffer the GPU is using");
        let end = offset.checked_add(out.len()).expect("no overflow");
        assert!(end as u64 <= self.size, "{end} bytes in a {}-byte buffer", self.size);
        // SAFETY: as in `write`.
        unsafe {
            std::ptr::copy_nonoverlapping(mapped.as_ptr().add(offset), out.as_mut_ptr(), out.len());
        }
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        let device = &self.shared.device;
        // SAFETY: the device is idled first, so no submission uses the
        // buffer; it was created by this device.
        unsafe {
            let _ = device.device_wait_idle();
            if self.mapped.is_some() {
                device.unmap_memory(self.memory);
            }
            device.destroy_buffer(self.buffer, None);
            device.free_memory(self.memory, None);
        }
    }
}

/// A compute pipeline: one SPIR-V entry point `main`, `buffers` storage
/// buffers at bindings 0.. of set 0, and `immediates` bytes of push
/// constants.
pub(crate) struct Pipeline {
    shared: Arc<Shared>,
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
    buffers: u32,
    images: u32,
    immediates: u32,
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        let device = &self.shared.device;
        // SAFETY: the device is idled first, so no submission uses the
        // pipeline; created here.
        unsafe {
            let _ = device.device_wait_idle();
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

/// What an [`Image`] holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ImageKind {
    /// Colour: RGBA, 8 bits each (also a storage image for compute).
    Color,
    /// Depth and stencil (the device's 24-bit depth format with 8 bits of
    /// stencil, or 32-bit float depth where it has none).
    DepthStencil,
}

/// A 2D image in device memory, always in the `GENERAL` layout (the first
/// submission that uses it lays it out).
pub(crate) struct Image {
    shared: Arc<Shared>,
    image: vk::Image,
    memory: vk::DeviceMemory,
    view: vk::ImageView,
    kind: ImageKind,
    width: u32,
    height: u32,
    /// Laid out yet.
    ready: std::sync::atomic::AtomicBool,
}

impl Image {
    /// Its size in pixels.
    pub(crate) fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// What it holds.
    pub(crate) fn kind(&self) -> ImageKind {
        self.kind
    }

    fn aspects(&self) -> vk::ImageAspectFlags {
        match self.kind {
            ImageKind::Color => vk::ImageAspectFlags::COLOR,
            ImageKind::DepthStencil => vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
        }
    }
}

impl Drop for Image {
    fn drop(&mut self) {
        let device = &self.shared.device;
        // SAFETY: the device is idled first, so no submission uses the
        // image; created here.
        unsafe {
            let _ = device.device_wait_idle();
            device.destroy_image_view(self.view, None);
            device.destroy_image(self.image, None);
            device.free_memory(self.memory, None);
        }
    }
}

/// A graphics pipeline: a vertex and a fragment shader (entry points
/// `main`), no vertex input (the vertex shader reads its buffers), triangle
/// lists, one RGBA colour attachment and a depth-stencil one, and the
/// graphics layout every such pipeline shares (storage buffers at bindings
/// 0.. of set 0 and push constants for both stages; see
/// [`Vulkan::graphics_pipeline`]). Viewport, scissor, blending, the colour
/// write mask, depth and stencil state are set per draw.
pub(crate) struct GraphicsPipeline {
    shared: Arc<Shared>,
    pipeline: vk::Pipeline,
}

impl Drop for GraphicsPipeline {
    fn drop(&mut self) {
        // SAFETY: the device is idled first, so no submission uses it.
        unsafe {
            let _ = self.shared.device.device_wait_idle();
            self.shared.device.destroy_pipeline(self.pipeline, None);
        }
    }
}

/// A rectangle (x, y, width, height) in pixels.
pub(crate) type Rect = (u32, u32, u32, u32);

/// The fixed-function state of a draw.
#[derive(Clone, Copy)]
pub(crate) struct FixedState {
    /// Where pixels may be written.
    pub(crate) scissor: Rect,
    /// The depth range the viewport maps to (depth is clamped to it).
    pub(crate) depth_range: (f32, f32),
    /// Blending (colour and alpha equations), if on.
    pub(crate) blend: Option<vk::ColorBlendEquationEXT>,
    pub(crate) blend_constants: [f32; 4],
    pub(crate) write_mask: vk::ColorComponentFlags,
    /// The depth test's comparison, if on, and whether depth is written.
    pub(crate) depth_test: Option<vk::CompareOp>,
    pub(crate) depth_write: bool,
    /// The stencil test, if on: compare op, fail, depth fail and pass ops;
    /// the compare mask, write mask and reference.
    pub(crate) stencil: Option<(vk::CompareOp, [vk::StencilOp; 3], u32, u32, u32)>,
    /// Which faces are culled, and which winding is the front.
    pub(crate) cull: vk::CullModeFlags,
    pub(crate) front: vk::FrontFace,
}

/// One command of a [`Step::Render`].
pub(crate) enum RenderCommand<'a> {
    /// Draws `count` vertices from `first` (the vertex shader's index) with
    /// `pipeline`, reading `buffers` (in binding order) with `immediates`
    /// as push constants.
    Draw {
        pipeline: &'a GraphicsPipeline,
        immediates: &'a [u8],
        state: FixedState,
        first: u32,
        count: u32,
    },
    /// Clears `rect` of the attachments: the colour (masked), depth and
    /// stencil given.
    Clear { rect: Rect, color: Option<[f32; 4]>, depth: Option<f32>, stencil: Option<u32> },
}

/// One step of a submission. Each step sees everything the steps before it
/// wrote.
pub(crate) enum Step<'a> {
    /// Copies `size` bytes between buffers.
    Copy { from: &'a Buffer, from_offset: u64, to: &'a Buffer, to_offset: u64, size: u64 },
    /// Copies regions (from offset, to offset, size) between two buffers
    /// in one command: the regions must not overlap in `to`.
    Copies { from: &'a Buffer, to: &'a Buffer, regions: &'a [(u64, u64, u64)] },
    /// Runs `groups` workgroups of `pipeline` on `buffers` (in binding
    /// order) with `immediates` as its push constants.
    Dispatch {
        pipeline: &'a Pipeline,
        buffers: &'a [&'a Buffer],
        immediates: &'a [u8],
        groups: u32,
    },
    /// Runs `groups` workgroups (x, y) of `pipeline` on `buffers` and then
    /// `images` (storage images, in binding order after the buffers).
    DispatchImages {
        pipeline: &'a Pipeline,
        buffers: &'a [&'a Buffer],
        images: &'a [&'a Image],
        immediates: &'a [u8],
        groups: (u32, u32),
    },
    /// Copies a rectangle of one aspect of an image from a buffer at
    /// `offset`, tightly packed (4 bytes a pixel for colour and depth, 1
    /// for stencil).
    BufferToImage { from: &'a Buffer, offset: u64, to: &'a Image, aspect: Aspect, rect: Rect },
    /// The reverse of [`Step::BufferToImage`].
    ImageToBuffer { from: &'a Image, aspect: Aspect, rect: Rect, to: &'a Buffer, offset: u64 },
    /// Renders into `color` and `depth` (over the part both cover, from
    /// (0, 0)), reading `buffers`.
    Render {
        color: &'a Image,
        depth: &'a Image,
        buffers: &'a [&'a Buffer],
        commands: &'a [RenderCommand<'a>],
    },
}

/// One aspect of an image, for copies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Aspect {
    Color,
    Depth,
    Stencil,
}

impl Aspect {
    fn flags(self) -> vk::ImageAspectFlags {
        match self {
            Aspect::Color => vk::ImageAspectFlags::COLOR,
            Aspect::Depth => vk::ImageAspectFlags::DEPTH,
            Aspect::Stencil => vk::ImageAspectFlags::STENCIL,
        }
    }

    /// Bytes per pixel in a buffer.
    pub(crate) fn bytes(self) -> u64 {
        if self == Aspect::Stencil { 1 } else { 4 }
    }
}

/// Submissions that can run at once. Games wait on many small ones; the
/// GPU finishes each long after it is submitted, so with few slots the CPU
/// waits for a free one while the GPU is mostly idle. Draws also come in
/// bursts: with 64 rather than 16 the boot's CPU waited 0.3 s less for a
/// slot (the GPU catches up between bursts).
pub(crate) const IN_FLIGHT: usize = 64;

/// What one submission needs: reused once its fence was waited for.
struct Slot {
    commands: vk::CommandBuffer,
    descriptors: vk::DescriptorPool,
    fence: vk::Fence,
    /// A submission is running in this slot.
    in_flight: bool,
    /// The busy counts of the host buffers it uses, one entry per use.
    busy: Vec<Arc<AtomicUsize>>,
}

/// What kind of device a Vulkan device is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum DeviceKind {
    /// A GPU sharing the CPU's memory.
    Integrated,
    /// A GPU of its own.
    Discrete,
    /// A GPU in a virtual machine.
    Virtual,
    /// A software implementation on the CPU.
    Cpu,
    /// Anything else.
    Other,
}

impl DeviceKind {
    /// A lower-case word for it.
    pub fn as_str(self) -> &'static str {
        match self {
            DeviceKind::Integrated => "integrated",
            DeviceKind::Discrete => "discrete",
            DeviceKind::Virtual => "virtual",
            DeviceKind::Cpu => "cpu",
            DeviceKind::Other => "other",
        }
    }
}

/// A Vulkan device found on this machine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Device {
    /// Its name, as the driver reports it.
    pub name: String,
    /// What kind of device it is.
    pub kind: DeviceKind,
    /// Whether the renderer can run on it (Vulkan 1.1, a compute queue,
    /// robust buffer access).
    pub usable: bool,
}

impl Device {
    /// Whether `part` is in its name, ignoring case.
    pub fn is_named(&self, part: &str) -> bool {
        self.name.to_lowercase().contains(&part.to_lowercase())
    }
}

/// A device of an instance while one is picked.
struct Candidate {
    physical: vk::PhysicalDevice,
    /// Its compute queue family, if usable (one that also draws, where
    /// there is one).
    family: Option<u32>,
    properties: vk::PhysicalDeviceProperties,
    device: Device,
    /// Its depth-stencil format, if it can run the graphics pipeline (see
    /// [`graphics_support`]).
    graphics: Option<vk::Format>,
}

/// Storage buffers of the graphics pipelines' shared layout.
pub(crate) const GRAPHICS_BUFFERS: u32 = 2;
/// Push constant bytes of the graphics pipelines' shared layout.
pub(crate) const GRAPHICS_IMMEDIATES: u32 = 32;

/// Whether `physical` can run the graphics pipeline: Vulkan 1.3 (dynamic
/// rendering and dynamic depth and stencil state), the dynamic blend
/// state of `VK_EXT_extended_dynamic_state3`, depth clamping, a family
/// that draws and computes, and a depth-stencil format. Returns that
/// format.
fn graphics_support(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    properties: &vk::PhysicalDeviceProperties,
    family_draws: bool,
) -> Option<vk::Format> {
    if properties.api_version < vk::API_VERSION_1_3 || !family_draws {
        return None;
    }
    // SAFETY: a device of this instance; the structures chained are valid
    // for the query.
    unsafe {
        let extensions = instance.enumerate_device_extension_properties(physical).ok()?;
        let has = |name: &std::ffi::CStr| {
            extensions.iter().any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == name))
        };
        if !has(ash::ext::extended_dynamic_state3::NAME) {
            return None;
        }
        let mut v13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut eds3 = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default();
        let mut features =
            vk::PhysicalDeviceFeatures2::default().push_next(&mut v13).push_next(&mut eds3);
        instance.get_physical_device_features2(physical, &mut features);
        let depth_clamp = features.features.depth_clamp == vk::TRUE;
        let ok = v13.dynamic_rendering == vk::TRUE
            && depth_clamp
            && eds3.extended_dynamic_state3_color_blend_enable == vk::TRUE
            && eds3.extended_dynamic_state3_color_blend_equation == vk::TRUE
            && eds3.extended_dynamic_state3_color_write_mask == vk::TRUE;
        if !ok {
            return None;
        }
        let attachable = |format| {
            instance
                .get_physical_device_format_properties(physical, format)
                .optimal_tiling_features
                .contains(
                    vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT
                        | vk::FormatFeatureFlags::TRANSFER_SRC
                        | vk::FormatFeatureFlags::TRANSFER_DST,
                )
        };
        let color = instance
            .get_physical_device_format_properties(physical, vk::Format::R8G8B8A8_UNORM)
            .optimal_tiling_features
            .contains(
                vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND
                    | vk::FormatFeatureFlags::STORAGE_IMAGE,
            );
        if !color {
            return None;
        }
        [vk::Format::D24_UNORM_S8_UINT, vk::Format::D32_SFLOAT_S8_UINT]
            .into_iter()
            .find(|&f| attachable(f))
    }
}

/// What the graphics pipelines of a device share.
struct Graphics {
    eds3: ash::ext::extended_dynamic_state3::Device,
    depth_format: vk::Format,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
}

impl Candidate {
    /// Its name, and why it is unusable if it is.
    fn describe(&self) -> String {
        let name = &self.device.name;
        if self.device.usable {
            name.clone()
        } else {
            format!("{name} (unusable: needs compute and robust buffer access)")
        }
    }
}

/// The first usable candidate, or the first usable one with `part` in its
/// name.
fn choose(candidates: &[Candidate], part: Option<&str>) -> Option<usize> {
    candidates
        .iter()
        .position(|c| c.device.usable && part.is_none_or(|part| c.device.is_named(part)))
}

/// A Vulkan device with one compute queue.
pub(crate) struct Vulkan {
    shared: Arc<Shared>,
    name: String,
    /// The other Vulkan devices found, best first.
    others: Vec<String>,
    queue: vk::Queue,
    memory_types: vk::PhysicalDeviceMemoryProperties,
    pool: vk::CommandPool,
    slots: Vec<Slot>,
    /// The slot the next submission uses: also the oldest running one, if
    /// any (slots are used in turn).
    next: usize,
    /// Largest workgroup count of a dispatch.
    max_groups: u32,
    /// Two timestamps per slot, around its submission, and nanoseconds
    /// per tick and the ticks' valid bits; `None` where the queue has no
    /// timestamps.
    timestamps: Option<(vk::QueryPool, f64, u32)>,
    /// Nanoseconds the device spent on the submissions waited for.
    busy_ns: u64,
    /// What graphics pipelines need, where the device can run them.
    graphics: Option<Graphics>,
}

// SAFETY: the handles are only used through `&mut self` or by objects that
// keep the device alive; Vulkan objects may move between threads.
unsafe impl Send for Vulkan {}

/// Descriptor sets (and their buffers) one submission can use.
pub(crate) const SETS_PER_SUBMIT: u32 = 64;
const BUFFERS_PER_SET: u32 = 8;

impl Vulkan {
    /// Loads Vulkan and opens a device with a compute queue and robust
    /// buffer access.
    ///
    /// `wanted`, part of a device's name (any case), picks that device, or
    /// fails naming the devices there are. Without it, the device whose
    /// name contains `XBOX_GPU_DEVICE` if that is set and matches, else an
    /// discrete GPU before an integrated one. (Ps2Emulator prefers an
    /// integrated GPU, whose answers come sooner; the NV2A's draws are
    /// fill-rate bound, and the boot animation ran 2.8 times faster on a
    /// GTX 1050 Ti than on the same laptop's UHD 630.)
    pub(crate) fn new(wanted: Option<&str>) -> Result<Self, Error> {
        let (entry, instance) = Self::instance()?;
        let candidates = match Self::survey(&instance) {
            Ok(candidates) => candidates,
            Err(error) => {
                // SAFETY: nothing was created from the instance.
                unsafe { instance.destroy_instance(None) };
                return Err(error);
            }
        };
        let from_env = std::env::var("XBOX_GPU_DEVICE").ok().filter(|name| !name.is_empty());
        let chosen = match wanted {
            Some(wanted) => choose(&candidates, Some(wanted)).ok_or_else(|| {
                let names: Vec<_> = candidates.iter().map(Candidate::describe).collect();
                Error(format!(
                    "no usable Vulkan device has \"{wanted}\" in its name (found: {})",
                    if names.is_empty() { "none".into() } else { names.join(", ") }
                ))
            }),
            None => choose(&candidates, from_env.as_deref())
                .or_else(|| choose(&candidates, None))
                .ok_or_else(|| {
                    Error("no Vulkan device with compute and robust buffer access".into())
                }),
        };
        match chosen {
            Ok(n) => Self::open(entry, instance, candidates, n),
            Err(error) => {
                // SAFETY: nothing was created from the instance.
                unsafe { instance.destroy_instance(None) };
                Err(error)
            }
        }
    }

    /// The Vulkan devices there are, the automatic choice first, then in
    /// the order it would fall back to them (`XBOX_GPU_DEVICE` aside).
    pub(crate) fn devices() -> Result<Vec<Device>, Error> {
        let (_entry, instance) = Self::instance()?;
        let candidates = Self::survey(&instance);
        // SAFETY: nothing was created from the instance.
        unsafe { instance.destroy_instance(None) };
        Ok(candidates?.into_iter().map(|c| c.device).collect())
    }

    /// The loader and an instance.
    fn instance() -> Result<(ash::Entry, ash::Instance), Error> {
        // SAFETY: loading the system's Vulkan loader runs its initialisation,
        // which is what it is for.
        let entry =
            unsafe { ash::Entry::load() }.map_err(|e| Error(format!("no Vulkan loader: {e}")))?;
        let application = vk::ApplicationInfo::default()
            .application_name(c"xbox")
            .api_version(vk::API_VERSION_1_3);
        let info = vk::InstanceCreateInfo::default().application_info(&application);
        // SAFETY: valid create info; the caller destroys it (`Shared::drop`
        // once a device is open).
        let instance =
            unsafe { entry.create_instance(&info, None) }.map_err(failed("vkCreateInstance"))?;
        Ok((entry, instance))
    }

    /// The devices of `instance`, usable ones first, discrete GPUs before
    /// integrated ones (stable: the loader's order breaks ties).
    fn survey(instance: &ash::Instance) -> Result<Vec<Candidate>, Error> {
        // SAFETY: a valid instance.
        let physicals = unsafe { instance.enumerate_physical_devices() }
            .map_err(failed("vkEnumeratePhysicalDevices"))?;
        let mut candidates: Vec<_> = physicals
            .into_iter()
            .map(|physical| {
                // SAFETY: a device of this instance.
                let (properties, features, families) = unsafe {
                    (
                        instance.get_physical_device_properties(physical),
                        instance.get_physical_device_features(physical),
                        instance.get_physical_device_queue_family_properties(physical),
                    )
                };
                let usable = properties.api_version >= vk::API_VERSION_1_1
                    && features.robust_buffer_access == vk::TRUE;
                let both = vk::QueueFlags::COMPUTE | vk::QueueFlags::GRAPHICS;
                let drawing = families.iter().position(|f| f.queue_flags.contains(both));
                let family = drawing
                    .or_else(|| {
                        families
                            .iter()
                            .position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE))
                    })
                    .filter(|_| usable)
                    .map(|family| family as u32);
                let graphics = family.and_then(|_| {
                    graphics_support(instance, physical, &properties, drawing.is_some())
                });
                let name = properties.device_name_as_c_str().map_or_else(
                    |_| "unknown device".into(),
                    |name| name.to_string_lossy().into_owned(),
                );
                let kind = match properties.device_type {
                    vk::PhysicalDeviceType::INTEGRATED_GPU => DeviceKind::Integrated,
                    vk::PhysicalDeviceType::DISCRETE_GPU => DeviceKind::Discrete,
                    vk::PhysicalDeviceType::VIRTUAL_GPU => DeviceKind::Virtual,
                    vk::PhysicalDeviceType::CPU => DeviceKind::Cpu,
                    _ => DeviceKind::Other,
                };
                let device = Device { name, kind, usable: family.is_some() };
                Candidate { physical, family, properties, device, graphics }
            })
            .collect();
        let rank = |kind: DeviceKind| match kind {
            DeviceKind::Discrete => 0,
            DeviceKind::Integrated => 1,
            DeviceKind::Virtual => 2,
            DeviceKind::Other => 3,
            DeviceKind::Cpu => 4,
        };
        candidates.sort_by_key(|c| (!c.device.usable, rank(c.device.kind)));
        Ok(candidates)
    }

    /// Opens candidate `n` of `candidates` (usable); destroys the instance
    /// if that fails.
    fn open(
        entry: ash::Entry,
        instance: ash::Instance,
        mut candidates: Vec<Candidate>,
        n: usize,
    ) -> Result<Self, Error> {
        let give_up = |instance: ash::Instance, error: Error| {
            // SAFETY: nothing was created from the instance.
            unsafe { instance.destroy_instance(None) };
            Err(error)
        };
        let Candidate { physical, family, properties, device: Device { name, .. }, graphics } =
            candidates.remove(n);
        let family = family.expect("a usable device");
        let others = candidates.iter().map(Candidate::describe).collect();
        let priorities = [1.0];
        let queue_info = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&priorities);
        let features = vk::PhysicalDeviceFeatures::default()
            .robust_buffer_access(true)
            .depth_clamp(graphics.is_some());
        let queues = [queue_info];
        let mut v13 = vk::PhysicalDeviceVulkan13Features::default().dynamic_rendering(true);
        let mut eds3 = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default()
            .extended_dynamic_state3_color_blend_enable(true)
            .extended_dynamic_state3_color_blend_equation(true)
            .extended_dynamic_state3_color_write_mask(true);
        let extensions = [ash::ext::extended_dynamic_state3::NAME.as_ptr()];
        let mut info =
            vk::DeviceCreateInfo::default().queue_create_infos(&queues).enabled_features(&features);
        if graphics.is_some() {
            info =
                info.enabled_extension_names(&extensions).push_next(&mut v13).push_next(&mut eds3);
        }
        // SAFETY: the features, extension and queue family were checked
        // above.
        let device = match unsafe { instance.create_device(physical, &info, None) } {
            Ok(device) => device,
            Err(e) => return give_up(instance, failed("vkCreateDevice")(e)),
        };
        // SAFETY: a device of this instance.
        let memory_types = unsafe { instance.get_physical_device_memory_properties(physical) };
        let shared = Arc::new(Shared { _entry: entry, instance, device });
        let max_groups = properties.limits.max_compute_work_group_count[0];
        // SAFETY: a device of this instance.
        let families =
            unsafe { shared.instance.get_physical_device_queue_family_properties(physical) };
        let bits = families.get(family as usize).map_or(0, |f| f.timestamp_valid_bits);
        let period = f64::from(properties.limits.timestamp_period);
        let mut vulkan = Self::finish(shared, (name, others), family, memory_types, max_groups);
        if let Some(depth_format) = graphics {
            vulkan.graphics = Some(vulkan.graphics_layout(depth_format));
        }
        if bits != 0 {
            let info = vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count(2 * IN_FLIGHT as u32);
            // SAFETY: a valid create info; destroyed in `Vulkan::drop`.
            if let Ok(pool) = unsafe { vulkan.shared.device.create_query_pool(&info, None) } {
                vulkan.timestamps = Some((pool, period, bits));
            }
        }
        Ok(vulkan)
    }

    /// The queue, command buffers, descriptor pools and fences of a new
    /// device. Their creation only fails when out of memory.
    fn finish(
        shared: Arc<Shared>,
        (name, others): (String, Vec<String>),
        family: u32,
        memory_types: vk::PhysicalDeviceMemoryProperties,
        max_groups: u32,
    ) -> Self {
        let device = &shared.device;
        // SAFETY: the family index was used to create the device.
        let queue = unsafe { device.get_device_queue(family, 0) };
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(SETS_PER_SUBMIT * BUFFERS_PER_SET),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(SETS_PER_SUBMIT * BUFFERS_PER_SET),
        ];
        let descriptor_info =
            vk::DescriptorPoolCreateInfo::default().max_sets(SETS_PER_SUBMIT).pool_sizes(&sizes);
        // SAFETY: valid create infos for this device; each object is
        // destroyed in `Vulkan::drop`. Creation failures here are only out
        // of memory, which `expect` reports.
        let pool = unsafe { device.create_command_pool(&pool_info, None) }.expect("a command pool");
        let allocate = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(IN_FLIGHT as u32);
        // SAFETY: a pool of this device.
        let commands =
            unsafe { device.allocate_command_buffers(&allocate) }.expect("command buffers");
        let slots = commands
            .into_iter()
            .map(|commands| {
                // SAFETY: as above.
                let (descriptors, fence) = unsafe {
                    (
                        device
                            .create_descriptor_pool(&descriptor_info, None)
                            .expect("a descriptor pool"),
                        device
                            .create_fence(&vk::FenceCreateInfo::default(), None)
                            .expect("a fence"),
                    )
                };
                Slot { commands, descriptors, fence, in_flight: false, busy: Vec::new() }
            })
            .collect();
        Self {
            shared,
            name,
            others,
            queue,
            memory_types,
            pool,
            slots,
            next: 0,
            max_groups,
            timestamps: None,
            busy_ns: 0,
            graphics: None,
        }
    }

    /// Seconds the device spent on the submissions waited for so far (0
    /// without timestamps).
    pub(crate) fn busy(&self) -> f64 {
        self.busy_ns as f64 * 1e-9
    }

    /// Largest workgroup count of a dispatch.
    pub(crate) fn max_groups(&self) -> u32 {
        self.max_groups
    }

    /// The device's name.
    pub(crate) fn name(&self) -> &str {
        &self.name
    }

    /// The names of the other Vulkan devices found, best first; an
    /// unusable one says why.
    pub(crate) fn others(&self) -> &[String] {
        &self.others
    }

    /// A storage buffer of `size` bytes (also usable for copies).
    pub(crate) fn buffer(&self, size: u64, memory: Memory) -> Result<Buffer, Error> {
        let device = &self.shared.device;
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        let info = vk::BufferCreateInfo::default()
            .size(size.max(4))
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        // SAFETY: valid create info; destroyed by `Buffer::drop` or below.
        let buffer =
            unsafe { device.create_buffer(&info, None) }.map_err(failed("vkCreateBuffer"))?;
        // SAFETY: a buffer of this device.
        let requirements = unsafe { device.get_buffer_memory_requirements(buffer) };
        let types: Vec<_> = self.memory_types.memory_types
            [..self.memory_types.memory_type_count as usize]
            .iter()
            .map(|kind| kind.property_flags)
            .collect();
        let Some(index) = memory.pick(&types, requirements.memory_type_bits) else {
            // SAFETY: created above, unused.
            unsafe { device.destroy_buffer(buffer, None) };
            return Err(Error(format!("no {memory:?} memory for a buffer")));
        };
        let allocate = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(index as u32);
        // SAFETY: a memory type the buffer accepts; bound and freed with it.
        let bound = unsafe {
            device.allocate_memory(&allocate, None).and_then(|allocation| {
                device.bind_buffer_memory(buffer, allocation, 0).map(|()| allocation)
            })
        };
        let allocation = match bound {
            Ok(allocation) => allocation,
            Err(e) => {
                // SAFETY: created above, unused.
                unsafe { device.destroy_buffer(buffer, None) };
                return Err(failed("vkAllocateMemory")(e));
            }
        };
        let mapped = if memory != Memory::Device {
            // SAFETY: host-visible memory of this device, mapped once.
            let pointer = unsafe {
                device.map_memory(allocation, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
            }
            .map_err(failed("vkMapMemory"))?;
            NonNull::new(pointer.cast::<u8>())
        } else {
            None
        };
        Ok(Buffer {
            shared: self.shared.clone(),
            buffer,
            memory: allocation,
            size,
            mapped,
            busy: Arc::new(AtomicUsize::new(0)),
        })
    }

    /// A compute pipeline from SPIR-V (see [`Pipeline`]).
    pub(crate) fn pipeline(
        &self,
        spirv: &[u8],
        buffers: u32,
        immediates: u32,
    ) -> Result<Pipeline, Error> {
        self.pipeline_with_images(spirv, buffers, 0, immediates)
    }

    /// A compute pipeline from SPIR-V with `buffers` storage buffers, then
    /// `images` storage images, at bindings 0.. of set 0.
    pub(crate) fn pipeline_with_images(
        &self,
        spirv: &[u8],
        buffers: u32,
        images: u32,
        immediates: u32,
    ) -> Result<Pipeline, Error> {
        assert!(buffers <= BUFFERS_PER_SET, "at most {BUFFERS_PER_SET} buffers");
        assert!(images <= BUFFERS_PER_SET, "at most {BUFFERS_PER_SET} images");
        let device = &self.shared.device;
        let words: Vec<u32> =
            spirv.as_chunks::<4>().0.iter().map(|word| u32::from_le_bytes(*word)).collect();
        let bindings: Vec<_> = (0..buffers + images)
            .map(|binding| {
                let kind = if binding < buffers {
                    vk::DescriptorType::STORAGE_BUFFER
                } else {
                    vk::DescriptorType::STORAGE_IMAGE
                };
                vk::DescriptorSetLayoutBinding::default()
                    .binding(binding)
                    .descriptor_type(kind)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let set_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        let ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(immediates)];
        let module_info = vk::ShaderModuleCreateInfo::default().code(&words);
        // SAFETY: valid create infos; the SPIR-V comes from naga, which
        // validated it at build time. Every object is destroyed in
        // `Pipeline::drop`, the module right here.
        unsafe {
            let set_layout = device
                .create_descriptor_set_layout(&set_info, None)
                .map_err(failed("vkCreateDescriptorSetLayout"))?;
            let set_layouts = [set_layout];
            let mut layout_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
            if immediates > 0 {
                layout_info = layout_info.push_constant_ranges(&ranges);
            }
            let layout = device
                .create_pipeline_layout(&layout_info, None)
                .map_err(failed("vkCreatePipelineLayout"))?;
            let module = device
                .create_shader_module(&module_info, None)
                .map_err(failed("vkCreateShaderModule"))?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
            let info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
            let created = device.create_compute_pipelines(vk::PipelineCache::null(), &[info], None);
            device.destroy_shader_module(module, None);
            let pipeline = created.map_err(|(_, e)| failed("vkCreateComputePipelines")(e))?[0];
            Ok(Pipeline {
                shared: self.shared.clone(),
                pipeline,
                layout,
                set_layout,
                buffers,
                images,
                immediates,
            })
        }
    }

    /// Whether the device can run graphics pipelines (see
    /// [`graphics_support`]).
    pub(crate) fn has_graphics(&self) -> bool {
        self.graphics.is_some()
    }

    /// The layout graphics pipelines share.
    fn graphics_layout(&self, depth_format: vk::Format) -> Graphics {
        let device = &self.shared.device;
        let stages = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;
        let bindings: Vec<_> = (0..GRAPHICS_BUFFERS)
            .map(|binding| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(binding)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(stages)
            })
            .collect();
        let set_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        let ranges =
            [vk::PushConstantRange::default().stage_flags(stages).size(GRAPHICS_IMMEDIATES)];
        // SAFETY: valid create infos; destroyed in `Vulkan::drop`. Failures
        // are only out of memory.
        unsafe {
            let set_layout =
                device.create_descriptor_set_layout(&set_info, None).expect("a set layout");
            let set_layouts = [set_layout];
            let info = vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&set_layouts)
                .push_constant_ranges(&ranges);
            let layout = device.create_pipeline_layout(&info, None).expect("a pipeline layout");
            Graphics {
                eds3: ash::ext::extended_dynamic_state3::Device::new(&self.shared.instance, device),
                depth_format,
                set_layout,
                layout,
            }
        }
    }

    /// A `width` × `height` image of `kind` (at least 1 × 1).
    ///
    /// # Panics
    ///
    /// For a depth-stencil image on a device without graphics pipelines.
    pub(crate) fn image(&self, kind: ImageKind, width: u32, height: u32) -> Result<Image, Error> {
        let device = &self.shared.device;
        let (width, height) = (width.max(1), height.max(1));
        let (format, usage, aspects) = match kind {
            ImageKind::Color => (
                vk::Format::R8G8B8A8_UNORM,
                vk::ImageUsageFlags::COLOR_ATTACHMENT
                    | vk::ImageUsageFlags::STORAGE
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST,
                vk::ImageAspectFlags::COLOR,
            ),
            ImageKind::DepthStencil => (
                self.graphics.as_ref().expect("graphics pipelines").depth_format,
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST,
                vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
            ),
        };
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D { width, height, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        // SAFETY: valid create infos for this device; each object is
        // destroyed on failure below or in `Image::drop`.
        unsafe {
            let image = device.create_image(&info, None).map_err(failed("vkCreateImage"))?;
            let requirements = device.get_image_memory_requirements(image);
            let types: Vec<_> = self.memory_types.memory_types
                [..self.memory_types.memory_type_count as usize]
                .iter()
                .map(|kind| kind.property_flags)
                .collect();
            let Some(index) = Memory::Device.pick(&types, requirements.memory_type_bits) else {
                device.destroy_image(image, None);
                return Err(Error("no device memory for an image".into()));
            };
            let allocate = vk::MemoryAllocateInfo::default()
                .allocation_size(requirements.size)
                .memory_type_index(index as u32);
            let memory = match device.allocate_memory(&allocate, None) {
                Ok(memory) => memory,
                Err(e) => {
                    device.destroy_image(image, None);
                    return Err(failed("vkAllocateMemory")(e));
                }
            };
            if let Err(e) = device.bind_image_memory(image, memory, 0) {
                device.destroy_image(image, None);
                device.free_memory(memory, None);
                return Err(failed("vkBindImageMemory")(e));
            }
            let range = vk::ImageSubresourceRange::default()
                .aspect_mask(aspects)
                .level_count(1)
                .layer_count(1);
            let view_info = vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(format)
                .subresource_range(range);
            let view = match device.create_image_view(&view_info, None) {
                Ok(view) => view,
                Err(e) => {
                    device.destroy_image(image, None);
                    device.free_memory(memory, None);
                    return Err(failed("vkCreateImageView")(e));
                }
            };
            Ok(Image {
                shared: self.shared.clone(),
                image,
                memory,
                view,
                kind,
                width,
                height,
                ready: std::sync::atomic::AtomicBool::new(false),
            })
        }
    }

    /// A graphics pipeline from SPIR-V (see [`GraphicsPipeline`]).
    ///
    /// # Panics
    ///
    /// On a device without graphics pipelines.
    pub(crate) fn graphics_pipeline(
        &self,
        vertex: &[u32],
        fragment: &[u32],
    ) -> Result<GraphicsPipeline, Error> {
        self.pipeline_builder().build(vertex, fragment)
    }

    /// A builder of graphics pipelines that other threads can use while
    /// this one submits work.
    ///
    /// # Panics
    ///
    /// If the device was opened without graphics pipelines.
    pub(crate) fn pipeline_builder(&self) -> PipelineBuilder {
        let graphics = self.graphics.as_ref().expect("graphics pipelines");
        PipelineBuilder {
            shared: self.shared.clone(),
            layout: graphics.layout,
            depth_format: graphics.depth_format,
        }
    }

    /// Runs `steps` in order and waits for them to finish.
    ///
    /// # Panics
    ///
    /// If a step does not fit its buffers or pipeline, or there are more
    /// dispatches than a submission allows.
    pub(crate) fn submit(&mut self, steps: &[Step]) -> Result<(), Error> {
        self.submit_async(steps)?;
        self.wait()
    }

    /// Starts `steps` and returns without waiting for them (unless all
    /// [`IN_FLIGHT`] slots are running: then for the oldest). Host-visible
    /// buffers the steps use are busy until the submission is waited for
    /// (host access to them panics); see [`Vulkan::wait_free`].
    ///
    /// # Panics
    ///
    /// As [`Vulkan::submit`].
    pub(crate) fn submit_async(&mut self, steps: &[Step]) -> Result<(), Error> {
        let n = self.next;
        self.wait_slot(n)?;
        self.start(n, steps)?;
        self.next = (n + 1) % IN_FLIGHT;
        for step in steps {
            let buffers: &[&Buffer] = match step {
                Step::Copy { from, to, .. } | Step::Copies { from, to, .. } => &[from, to],
                Step::Dispatch { buffers, .. }
                | Step::DispatchImages { buffers, .. }
                | Step::Render { buffers, .. } => buffers,
                Step::BufferToImage { from, .. } => &[from],
                Step::ImageToBuffer { to, .. } => &[to],
            };
            for buffer in buffers.iter().filter(|b| b.is_host()) {
                buffer.busy.fetch_add(1, Ordering::AcqRel);
                self.slots[n].busy.push(buffer.busy.clone());
            }
        }
        Ok(())
    }

    /// Waits for every running submission.
    pub(crate) fn wait(&mut self) -> Result<(), Error> {
        for k in 0..IN_FLIGHT {
            self.wait_slot((self.next + k) % IN_FLIGHT)?;
        }
        Ok(())
    }

    /// Retires the running submissions that have finished, without
    /// waiting: host buffers only they used are free again.
    #[allow(dead_code)] // For asynchronous submissions (stage G5).
    pub(crate) fn retire(&mut self) -> Result<(), Error> {
        for n in 0..IN_FLIGHT {
            if !self.slots[n].in_flight {
                continue;
            }
            // SAFETY: the fence belongs to the submission in this slot.
            let done = unsafe { self.shared.device.get_fence_status(self.slots[n].fence) }
                .map_err(failed("vkGetFenceStatus"))?;
            if done {
                self.wait_slot(n)?;
            }
        }
        Ok(())
    }

    /// Whether the last submission has finished (or there is none): the
    /// device has nothing left to do.
    pub(crate) fn is_idle(&self) -> Result<bool, Error> {
        let slot = &self.slots[(self.next + IN_FLIGHT - 1) % IN_FLIGHT];
        if !slot.in_flight {
            return Ok(true);
        }
        // SAFETY: the fence belongs to the submission in this slot.
        unsafe { self.shared.device.get_fence_status(slot.fence) }
            .map_err(failed("vkGetFenceStatus"))
    }

    /// Waits for running submissions, oldest first, until none uses
    /// `buffer`.
    #[allow(dead_code)] // For asynchronous submissions (stage G5).
    pub(crate) fn wait_free(&mut self, buffer: &Buffer) -> Result<(), Error> {
        for k in 0..IN_FLIGHT {
            if !buffer.is_busy() {
                break;
            }
            self.wait_slot((self.next + k) % IN_FLIGHT)?;
        }
        Ok(())
    }

    /// Waits for the submission in slot `n`, if one is running.
    fn wait_slot(&mut self, n: usize) -> Result<(), Error> {
        let slot = &mut self.slots[n];
        if !slot.in_flight {
            return Ok(());
        }
        slot.in_flight = false;
        let device = &self.shared.device;
        // SAFETY: the fence and command buffer belong to the submission
        // `start` made in this slot.
        unsafe {
            let waited = device.wait_for_fences(&[slot.fence], true, u64::MAX);
            device.reset_fences(&[slot.fence]).map_err(failed("vkResetFences"))?;
            waited.map_err(failed("vkWaitForFences"))?;
            device
                .reset_command_buffer(slot.commands, vk::CommandBufferResetFlags::empty())
                .map_err(failed("vkResetCommandBuffer"))?;
            if let Some((pool, period, bits)) = self.timestamps {
                let mut ticks = [0u64; 2];
                let read = device.get_query_pool_results(
                    pool,
                    2 * n as u32,
                    &mut ticks,
                    vk::QueryResultFlags::TYPE_64,
                );
                if read.is_ok() {
                    let mask = if bits >= 64 { u64::MAX } else { (1 << bits) - 1 };
                    let ticks = (ticks[1] & mask).wrapping_sub(ticks[0] & mask) & mask;
                    self.busy_ns += (ticks as f64 * period) as u64;
                }
            }
        }
        for busy in slot.busy.drain(..) {
            busy.fetch_sub(1, Ordering::AcqRel);
        }
        Ok(())
    }

    /// Records and submits `steps` in slot `n` (idle: waited for).
    fn start(&mut self, n: usize, steps: &[Step]) -> Result<(), Error> {
        let device = &self.shared.device;
        let Slot { commands, descriptors, fence, .. } = self.slots[n];
        let dispatches = steps
            .iter()
            .filter(|s| {
                matches!(
                    s,
                    Step::Dispatch { .. } | Step::DispatchImages { .. } | Step::Render { .. }
                )
            })
            .count();
        assert!(dispatches as u32 <= SETS_PER_SUBMIT, "{dispatches} dispatches in one submission");
        for step in steps {
            match *step {
                Step::Copy { from, from_offset, to, to_offset, size } => {
                    assert!(from_offset + size <= from.size && to_offset + size <= to.size);
                    assert!(
                        Arc::ptr_eq(&from.shared, &self.shared)
                            && Arc::ptr_eq(&to.shared, &self.shared)
                    );
                }
                Step::Copies { from, to, regions } => {
                    assert!(regions.iter().all(|&(f, t, size)| {
                        f.checked_add(size).is_some_and(|end| end <= from.size)
                            && t.checked_add(size).is_some_and(|end| end <= to.size)
                    }));
                    assert!(
                        Arc::ptr_eq(&from.shared, &self.shared)
                            && Arc::ptr_eq(&to.shared, &self.shared)
                    );
                }
                Step::Dispatch { pipeline, buffers, immediates, groups } => {
                    assert_eq!(buffers.len() as u32, pipeline.buffers, "one buffer per binding");
                    assert_eq!(pipeline.images, 0, "no images");
                    assert_eq!(immediates.len() as u32, pipeline.immediates, "push constant size");
                    assert!(groups <= self.max_groups, "{groups} workgroups");
                    assert!(Arc::ptr_eq(&pipeline.shared, &self.shared));
                    assert!(buffers.iter().all(|b| Arc::ptr_eq(&b.shared, &self.shared)));
                }
                Step::DispatchImages { pipeline, buffers, images, immediates, groups } => {
                    assert_eq!(buffers.len() as u32, pipeline.buffers, "one buffer per binding");
                    assert_eq!(images.len() as u32, pipeline.images, "one image per binding");
                    assert!(images.iter().all(|i| i.kind == ImageKind::Color), "storage images");
                    assert_eq!(immediates.len() as u32, pipeline.immediates, "push constant size");
                    assert!(groups.0 <= self.max_groups && groups.1 <= self.max_groups);
                    assert!(Arc::ptr_eq(&pipeline.shared, &self.shared));
                    assert!(buffers.iter().all(|b| Arc::ptr_eq(&b.shared, &self.shared)));
                    assert!(images.iter().all(|i| Arc::ptr_eq(&i.shared, &self.shared)));
                }
                Step::BufferToImage { from: buffer, offset, to: image, aspect, rect }
                | Step::ImageToBuffer { to: buffer, offset, from: image, aspect, rect } => {
                    let (x, y, w, h) = rect;
                    assert!(x.checked_add(w).is_some_and(|e| e <= image.width));
                    assert!(y.checked_add(h).is_some_and(|e| e <= image.height));
                    let bytes = u64::from(w) * u64::from(h) * aspect.bytes();
                    assert!(offset.checked_add(bytes).is_some_and(|e| e <= buffer.size));
                    assert_eq!(aspect == Aspect::Color, image.kind == ImageKind::Color);
                    assert!(Arc::ptr_eq(&buffer.shared, &self.shared));
                    assert!(Arc::ptr_eq(&image.shared, &self.shared));
                }
                Step::Render { color, depth, buffers, commands } => {
                    assert!(self.graphics.is_some(), "graphics pipelines");
                    assert_eq!(color.kind, ImageKind::Color);
                    assert_eq!(depth.kind, ImageKind::DepthStencil);
                    let (aw, ah) = (color.width.min(depth.width), color.height.min(depth.height));
                    assert_eq!(buffers.len() as u32, GRAPHICS_BUFFERS, "one buffer per binding");
                    assert!(buffers.iter().all(|b| Arc::ptr_eq(&b.shared, &self.shared)));
                    assert!(Arc::ptr_eq(&color.shared, &self.shared));
                    assert!(Arc::ptr_eq(&depth.shared, &self.shared));
                    let inside = |(x, y, w, h): Rect| {
                        x.checked_add(w).is_some_and(|e| e <= aw)
                            && y.checked_add(h).is_some_and(|e| e <= ah)
                    };
                    for command in commands {
                        match command {
                            RenderCommand::Draw { pipeline, immediates, state, .. } => {
                                assert!(Arc::ptr_eq(&pipeline.shared, &self.shared));
                                assert_eq!(immediates.len() as u32, GRAPHICS_IMMEDIATES);
                                assert!(inside(state.scissor), "scissor inside");
                            }
                            RenderCommand::Clear { rect, .. } => assert!(inside(*rect)),
                        }
                    }
                }
            }
        }
        // Images used for the first time are laid out first.
        let mut fresh: Vec<&Image> = Vec::new();
        for step in steps {
            let used: Vec<&Image> = match step {
                Step::DispatchImages { images, .. } => images.to_vec(),
                Step::BufferToImage { to: image, .. } | Step::ImageToBuffer { from: image, .. } => {
                    vec![image]
                }
                Step::Render { color, depth, .. } => vec![color, depth],
                _ => Vec::new(),
            };
            for image in used {
                if !image.ready.load(Ordering::Acquire)
                    && !fresh.iter().any(|f| std::ptr::eq(*f, image))
                {
                    fresh.push(image);
                }
            }
        }
        let all_writes = vk::AccessFlags::MEMORY_WRITE;
        let all_reads = vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE;
        let stages = vk::PipelineStageFlags::ALL_COMMANDS;
        let host_reads = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::HOST_WRITE)
            .dst_access_mask(all_reads)];
        let between =
            [vk::MemoryBarrier::default().src_access_mask(all_writes).dst_access_mask(all_reads)];
        let to_host = [vk::MemoryBarrier::default()
            .src_access_mask(all_writes)
            .dst_access_mask(vk::AccessFlags::HOST_READ)];
        // SAFETY: every step was checked above against its buffers and
        // pipeline, all of this device; the slot's command buffer,
        // descriptor pool and fence are idle (its last submission was
        // waited for).
        unsafe {
            device
                .reset_descriptor_pool(descriptors, vk::DescriptorPoolResetFlags::empty())
                .map_err(failed("vkResetDescriptorPool"))?;
            device
                .begin_command_buffer(
                    commands,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(failed("vkBeginCommandBuffer"))?;
            let barrier = |memory: &[vk::MemoryBarrier], from, to| {
                device.cmd_pipeline_barrier(
                    commands,
                    from,
                    to,
                    vk::DependencyFlags::empty(),
                    memory,
                    &[],
                    &[],
                );
            };
            // Earlier submissions still running finish first and their
            // writes are visible, and so are host writes to staging buffers.
            barrier(&between, stages, stages);
            barrier(&host_reads, vk::PipelineStageFlags::HOST, stages);
            if !fresh.is_empty() {
                let layouts: Vec<_> = fresh
                    .iter()
                    .map(|image| {
                        vk::ImageMemoryBarrier::default()
                            .old_layout(vk::ImageLayout::UNDEFINED)
                            .new_layout(vk::ImageLayout::GENERAL)
                            .dst_access_mask(all_reads)
                            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                            .image(image.image)
                            .subresource_range(
                                vk::ImageSubresourceRange::default()
                                    .aspect_mask(image.aspects())
                                    .level_count(1)
                                    .layer_count(1),
                            )
                    })
                    .collect();
                device.cmd_pipeline_barrier(
                    commands,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    stages,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &layouts,
                );
                for image in &fresh {
                    image.ready.store(true, Ordering::Release);
                }
            }
            if let Some((pool, ..)) = self.timestamps {
                device.cmd_reset_query_pool(commands, pool, 2 * n as u32, 2);
                // When everything before has finished: submissions that
                // overlap are not counted twice.
                let all = vk::PipelineStageFlags::ALL_COMMANDS;
                device.cmd_write_timestamp(commands, all, pool, 2 * n as u32);
            }
            for (n, step) in steps.iter().enumerate() {
                if n > 0 {
                    barrier(&between, stages, stages);
                }
                match *step {
                    Step::Copy { from, from_offset, to, to_offset, size } => {
                        let region =
                            vk::BufferCopy { src_offset: from_offset, dst_offset: to_offset, size };
                        device.cmd_copy_buffer(commands, from.buffer, to.buffer, &[region]);
                    }
                    Step::Copies { from, to, regions } => {
                        let regions: Vec<vk::BufferCopy> = regions
                            .iter()
                            .map(|&(src_offset, dst_offset, size)| vk::BufferCopy {
                                src_offset,
                                dst_offset,
                                size,
                            })
                            .collect();
                        if !regions.is_empty() {
                            device.cmd_copy_buffer(commands, from.buffer, to.buffer, &regions);
                        }
                    }
                    Step::Dispatch { pipeline, buffers, immediates, groups } => {
                        let layouts = [pipeline.set_layout];
                        let allocate = vk::DescriptorSetAllocateInfo::default()
                            .descriptor_pool(descriptors)
                            .set_layouts(&layouts);
                        let set = device
                            .allocate_descriptor_sets(&allocate)
                            .map_err(failed("vkAllocateDescriptorSets"))?[0];
                        let infos: Vec<[vk::DescriptorBufferInfo; 1]> = buffers
                            .iter()
                            .map(|b| {
                                [vk::DescriptorBufferInfo::default()
                                    .buffer(b.buffer)
                                    .range(vk::WHOLE_SIZE)]
                            })
                            .collect();
                        let writes: Vec<_> = infos
                            .iter()
                            .enumerate()
                            .map(|(binding, info)| {
                                vk::WriteDescriptorSet::default()
                                    .dst_set(set)
                                    .dst_binding(binding as u32)
                                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                                    .buffer_info(info)
                            })
                            .collect();
                        device.update_descriptor_sets(&writes, &[]);
                        let point = vk::PipelineBindPoint::COMPUTE;
                        device.cmd_bind_pipeline(commands, point, pipeline.pipeline);
                        device.cmd_bind_descriptor_sets(
                            commands,
                            point,
                            pipeline.layout,
                            0,
                            &[set],
                            &[],
                        );
                        if !immediates.is_empty() {
                            device.cmd_push_constants(
                                commands,
                                pipeline.layout,
                                vk::ShaderStageFlags::COMPUTE,
                                0,
                                immediates,
                            );
                        }
                        device.cmd_dispatch(commands, groups, 1, 1);
                    }
                    Step::DispatchImages { pipeline, buffers, images, immediates, groups } => {
                        let layouts = [pipeline.set_layout];
                        let allocate = vk::DescriptorSetAllocateInfo::default()
                            .descriptor_pool(descriptors)
                            .set_layouts(&layouts);
                        let set = device
                            .allocate_descriptor_sets(&allocate)
                            .map_err(failed("vkAllocateDescriptorSets"))?[0];
                        let buffer_infos: Vec<[vk::DescriptorBufferInfo; 1]> = buffers
                            .iter()
                            .map(|b| {
                                [vk::DescriptorBufferInfo::default()
                                    .buffer(b.buffer)
                                    .range(vk::WHOLE_SIZE)]
                            })
                            .collect();
                        let image_infos: Vec<[vk::DescriptorImageInfo; 1]> = images
                            .iter()
                            .map(|i| {
                                [vk::DescriptorImageInfo::default()
                                    .image_view(i.view)
                                    .image_layout(vk::ImageLayout::GENERAL)]
                            })
                            .collect();
                        let mut writes: Vec<_> = buffer_infos
                            .iter()
                            .enumerate()
                            .map(|(binding, info)| {
                                vk::WriteDescriptorSet::default()
                                    .dst_set(set)
                                    .dst_binding(binding as u32)
                                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                                    .buffer_info(info)
                            })
                            .collect();
                        writes.extend(image_infos.iter().enumerate().map(|(k, info)| {
                            vk::WriteDescriptorSet::default()
                                .dst_set(set)
                                .dst_binding((buffers.len() + k) as u32)
                                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                                .image_info(info)
                        }));
                        device.update_descriptor_sets(&writes, &[]);
                        let point = vk::PipelineBindPoint::COMPUTE;
                        device.cmd_bind_pipeline(commands, point, pipeline.pipeline);
                        device.cmd_bind_descriptor_sets(
                            commands,
                            point,
                            pipeline.layout,
                            0,
                            &[set],
                            &[],
                        );
                        if !immediates.is_empty() {
                            device.cmd_push_constants(
                                commands,
                                pipeline.layout,
                                vk::ShaderStageFlags::COMPUTE,
                                0,
                                immediates,
                            );
                        }
                        device.cmd_dispatch(commands, groups.0, groups.1, 1);
                    }
                    Step::BufferToImage { from, offset, to, aspect, rect } => {
                        let region = buffer_image_copy(offset, aspect, rect);
                        device.cmd_copy_buffer_to_image(
                            commands,
                            from.buffer,
                            to.image,
                            vk::ImageLayout::GENERAL,
                            &[region],
                        );
                    }
                    Step::ImageToBuffer { from, aspect, rect, to, offset } => {
                        let region = buffer_image_copy(offset, aspect, rect);
                        device.cmd_copy_image_to_buffer(
                            commands,
                            from.image,
                            vk::ImageLayout::GENERAL,
                            to.buffer,
                            &[region],
                        );
                    }
                    Step::Render { color, depth, buffers, commands: list } => {
                        let graphics = self.graphics.as_ref().expect("checked above");
                        let layouts = [graphics.set_layout];
                        let allocate = vk::DescriptorSetAllocateInfo::default()
                            .descriptor_pool(descriptors)
                            .set_layouts(&layouts);
                        let set = device
                            .allocate_descriptor_sets(&allocate)
                            .map_err(failed("vkAllocateDescriptorSets"))?[0];
                        let infos: Vec<[vk::DescriptorBufferInfo; 1]> = buffers
                            .iter()
                            .map(|b| {
                                [vk::DescriptorBufferInfo::default()
                                    .buffer(b.buffer)
                                    .range(vk::WHOLE_SIZE)]
                            })
                            .collect();
                        let writes: Vec<_> = infos
                            .iter()
                            .enumerate()
                            .map(|(binding, info)| {
                                vk::WriteDescriptorSet::default()
                                    .dst_set(set)
                                    .dst_binding(binding as u32)
                                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                                    .buffer_info(info)
                            })
                            .collect();
                        device.update_descriptor_sets(&writes, &[]);
                        self.record_render(commands, graphics, set, color, depth, list);
                    }
                }
            }
            if let Some((pool, ..)) = self.timestamps {
                let all = vk::PipelineStageFlags::ALL_COMMANDS;
                device.cmd_write_timestamp(commands, all, pool, 2 * n as u32 + 1);
            }
            // Results are visible to host reads of staging buffers.
            barrier(&to_host, stages, vk::PipelineStageFlags::HOST);
            device.end_command_buffer(commands).map_err(failed("vkEndCommandBuffer"))?;
            let buffers = [commands];
            let submit = vk::SubmitInfo::default().command_buffers(&buffers);
            device.queue_submit(self.queue, &[submit], fence).map_err(failed("vkQueueSubmit"))?;
            self.slots[n].in_flight = true;
        }
        Ok(())
    }
}

/// A copy region between a tightly packed buffer at `offset` and a
/// rectangle of one aspect of an image.
fn buffer_image_copy(offset: u64, aspect: Aspect, (x, y, w, h): Rect) -> vk::BufferImageCopy {
    vk::BufferImageCopy {
        buffer_offset: offset,
        buffer_row_length: 0,
        buffer_image_height: 0,
        image_subresource: vk::ImageSubresourceLayers::default()
            .aspect_mask(aspect.flags())
            .layer_count(1),
        image_offset: vk::Offset3D { x: x as i32, y: y as i32, z: 0 },
        image_extent: vk::Extent3D { width: w, height: h, depth: 1 },
    }
}

impl Vulkan {
    /// Records a render pass over `color` and `depth` running `list`, with
    /// descriptor set `set` (of the graphics layout).
    ///
    /// # Safety
    ///
    /// `commands` is recording; `set`, the images and every pipeline in
    /// `list` are of this device, and `list` was checked against the
    /// images (scissors and rectangles inside them).
    unsafe fn record_render(
        &self,
        commands: vk::CommandBuffer,
        graphics: &Graphics,
        set: vk::DescriptorSet,
        color: &Image,
        depth: &Image,
        list: &[RenderCommand],
    ) {
        let device = &self.shared.device;
        let rect = |(x, y, w, h): Rect| vk::Rect2D {
            offset: vk::Offset2D { x: x as i32, y: y as i32 },
            extent: vk::Extent2D { width: w, height: h },
        };
        let color_attachment = [vk::RenderingAttachmentInfo::default()
            .image_view(color.view)
            .image_layout(vk::ImageLayout::GENERAL)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE)];
        let depth_attachment = vk::RenderingAttachmentInfo::default()
            .image_view(depth.view)
            .image_layout(vk::ImageLayout::GENERAL)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE);
        let (width, height) = (color.width.min(depth.width), color.height.min(depth.height));
        let info = vk::RenderingInfo::default()
            .render_area(rect((0, 0, width, height)))
            .layer_count(1)
            .color_attachments(&color_attachment)
            .depth_attachment(&depth_attachment)
            .stencil_attachment(&depth_attachment);
        let both = vk::StencilFaceFlags::FRONT_AND_BACK;
        // SAFETY: as the caller promises.
        unsafe {
            device.cmd_begin_rendering(commands, &info);
            let mut bound = None;
            for command in list {
                match *command {
                    RenderCommand::Draw { pipeline, immediates, state, first, count } => {
                        let point = vk::PipelineBindPoint::GRAPHICS;
                        if bound != Some(pipeline.pipeline) {
                            device.cmd_bind_pipeline(commands, point, pipeline.pipeline);
                            if bound.is_none() {
                                device.cmd_bind_descriptor_sets(
                                    commands,
                                    point,
                                    graphics.layout,
                                    0,
                                    &[set],
                                    &[],
                                );
                            }
                            bound = Some(pipeline.pipeline);
                        }
                        device.cmd_push_constants(
                            commands,
                            graphics.layout,
                            vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                            0,
                            immediates,
                        );
                        let (near, far) = state.depth_range;
                        device.cmd_set_viewport(
                            commands,
                            0,
                            &[vk::Viewport {
                                x: 0.0,
                                y: 0.0,
                                width: width as f32,
                                height: height as f32,
                                min_depth: near.clamp(0.0, 1.0),
                                max_depth: far.clamp(0.0, 1.0),
                            }],
                        );
                        device.cmd_set_scissor(commands, 0, &[rect(state.scissor)]);
                        device.cmd_set_blend_constants(commands, &state.blend_constants);
                        let equation = state.blend.unwrap_or_default();
                        graphics.eds3.cmd_set_color_blend_enable(
                            commands,
                            0,
                            &[u32::from(state.blend.is_some())],
                        );
                        graphics.eds3.cmd_set_color_blend_equation(commands, 0, &[equation]);
                        graphics.eds3.cmd_set_color_write_mask(commands, 0, &[state.write_mask]);
                        device.cmd_set_cull_mode(commands, state.cull);
                        device.cmd_set_front_face(commands, state.front);
                        device.cmd_set_depth_test_enable(commands, state.depth_test.is_some());
                        device.cmd_set_depth_write_enable(commands, state.depth_write);
                        device.cmd_set_depth_compare_op(
                            commands,
                            state.depth_test.unwrap_or(vk::CompareOp::ALWAYS),
                        );
                        let (op, [fail, depth_fail, pass], compare, write, reference) = state
                            .stencil
                            .unwrap_or((vk::CompareOp::ALWAYS, [vk::StencilOp::KEEP; 3], 0, 0, 0));
                        device.cmd_set_stencil_test_enable(commands, state.stencil.is_some());
                        device.cmd_set_stencil_op(commands, both, fail, pass, depth_fail, op);
                        device.cmd_set_stencil_compare_mask(commands, both, compare);
                        device.cmd_set_stencil_write_mask(commands, both, write);
                        device.cmd_set_stencil_reference(commands, both, reference);
                        if count > 0 {
                            device.cmd_draw(commands, count, 1, first, 0);
                        }
                    }
                    RenderCommand::Clear { rect: r, color: c, depth: d, stencil: st } => {
                        let mut attachments = Vec::with_capacity(2);
                        if let Some(c) = c {
                            attachments.push(vk::ClearAttachment {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                color_attachment: 0,
                                clear_value: vk::ClearValue {
                                    color: vk::ClearColorValue { float32: c },
                                },
                            });
                        }
                        let mut aspects = vk::ImageAspectFlags::empty();
                        if d.is_some() {
                            aspects |= vk::ImageAspectFlags::DEPTH;
                        }
                        if st.is_some() {
                            aspects |= vk::ImageAspectFlags::STENCIL;
                        }
                        if !aspects.is_empty() {
                            attachments.push(vk::ClearAttachment {
                                aspect_mask: aspects,
                                color_attachment: 0,
                                clear_value: vk::ClearValue {
                                    depth_stencil: vk::ClearDepthStencilValue {
                                        depth: d.unwrap_or(0.0).clamp(0.0, 1.0),
                                        stencil: st.unwrap_or(0),
                                    },
                                },
                            });
                        }
                        let rects =
                            [vk::ClearRect { rect: rect(r), base_array_layer: 0, layer_count: 1 }];
                        if !attachments.is_empty() && r.2 > 0 && r.3 > 0 {
                            device.cmd_clear_attachments(commands, &attachments, &rects);
                        }
                    }
                }
            }
            device.cmd_end_rendering(commands);
        }
    }

    /// Whether the depth aspect of depth-stencil images is 32-bit float
    /// in copies (else 24-bit integer in the low bits of 32).
    pub(crate) fn depth_is_float(&self) -> bool {
        self.graphics.as_ref().is_some_and(|g| g.depth_format == vk::Format::D32_SFLOAT_S8_UINT)
    }
}

impl Drop for Vulkan {
    fn drop(&mut self) {
        let device = &self.shared.device;
        // SAFETY: idle (every submission was waited for); created here.
        unsafe {
            let _ = device.device_wait_idle();
            for slot in &self.slots {
                device.destroy_fence(slot.fence, None);
                device.destroy_descriptor_pool(slot.descriptors, None);
            }
            device.destroy_command_pool(self.pool, None);
            if let Some((pool, ..)) = self.timestamps {
                device.destroy_query_pool(pool, None);
            }
            if let Some(g) = &self.graphics {
                device.destroy_pipeline_layout(g.layout, None);
                device.destroy_descriptor_set_layout(g.set_layout, None);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOCAL: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::DEVICE_LOCAL;
    const VISIBLE: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::HOST_VISIBLE;
    const COHERENT: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::HOST_COHERENT;
    const CACHED: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::HOST_CACHED;

    #[test]
    fn readback_buffers_get_cached_memory_on_a_discrete_gpu() {
        // A GeForce GTX 1050 Ti's types (vulkaninfo): seven for images,
        // VRAM, uncached host memory, cached host memory, the BAR window.
        let mut types = vec![vk::MemoryPropertyFlags::empty(); 7];
        types.extend([LOCAL, VISIBLE | COHERENT, VISIBLE | COHERENT | CACHED]);
        types.push(LOCAL | VISIBLE | COHERENT);
        let buffers = 0b111_1000_0000;
        assert_eq!(Memory::Device.pick(&types, buffers), Some(7));
        assert_eq!(Memory::Host.pick(&types, buffers), Some(8));
        assert_eq!(Memory::Readback.pick(&types, buffers), Some(9));
    }

    #[test]
    fn readback_buffers_get_cached_memory_on_an_integrated_gpu() {
        // An Intel UHD Graphics 630's types.
        let types = [LOCAL, LOCAL | VISIBLE | COHERENT, LOCAL | VISIBLE | COHERENT | CACHED];
        assert_eq!(Memory::Device.pick(&types, 0b111), Some(0));
        assert_eq!(Memory::Host.pick(&types, 0b111), Some(1));
        assert_eq!(Memory::Readback.pick(&types, 0b111), Some(2));
    }

    #[test]
    fn readback_falls_back_to_uncached_memory_and_types_must_be_allowed() {
        let types = [LOCAL, VISIBLE | COHERENT, VISIBLE | CACHED];
        // The cached type is not coherent: the coherent one is used.
        assert_eq!(Memory::Readback.pick(&types, 0b111), Some(1));
        assert_eq!(Memory::Readback.pick(&types, 0b101), None);
        assert_eq!(Memory::Device.pick(&types, 0b110), None);
    }
}

/// Builds graphics pipelines for [`Vulkan`]'s graphics layout from any
/// thread ([`Vulkan::pipeline_builder`]): a driver can take seconds over a
/// big shader, and the render thread need not wait for it. It must not
/// outlive the [`Vulkan`] it came from (the layout is that one's).
#[derive(Clone)]
pub(crate) struct PipelineBuilder {
    shared: Arc<Shared>,
    layout: vk::PipelineLayout,
    depth_format: vk::Format,
}

// SAFETY: the handles are plain Vulkan handles; creating pipelines and
// shader modules needs no external synchronization of the device or the
// layout, so any thread may do it while another submits work.
unsafe impl Send for PipelineBuilder {}
// SAFETY: as for `Send`: `build` only reads the handles.
unsafe impl Sync for PipelineBuilder {}

impl std::fmt::Debug for PipelineBuilder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PipelineBuilder").finish_non_exhaustive()
    }
}

impl PipelineBuilder {
    /// A graphics pipeline from SPIR-V vertex and fragment shaders: the
    /// graphics layout, dynamic rendering into an RGBA8 colour and the
    /// depth format, most state dynamic.
    ///
    /// # Errors
    ///
    /// If Vulkan refuses a shader module or the pipeline.
    pub(crate) fn build(
        &self,
        vertex: &[u32],
        fragment: &[u32],
    ) -> Result<GraphicsPipeline, Error> {
        let device = &self.shared.device;
        let dynamic = [
            vk::DynamicState::VIEWPORT,
            vk::DynamicState::SCISSOR,
            vk::DynamicState::BLEND_CONSTANTS,
            vk::DynamicState::STENCIL_COMPARE_MASK,
            vk::DynamicState::STENCIL_WRITE_MASK,
            vk::DynamicState::STENCIL_REFERENCE,
            vk::DynamicState::DEPTH_TEST_ENABLE,
            vk::DynamicState::DEPTH_WRITE_ENABLE,
            vk::DynamicState::DEPTH_COMPARE_OP,
            vk::DynamicState::STENCIL_TEST_ENABLE,
            vk::DynamicState::STENCIL_OP,
            vk::DynamicState::COLOR_BLEND_ENABLE_EXT,
            vk::DynamicState::COLOR_BLEND_EQUATION_EXT,
            vk::DynamicState::COLOR_WRITE_MASK_EXT,
            vk::DynamicState::CULL_MODE,
            vk::DynamicState::FRONT_FACE,
        ];
        let formats = [vk::Format::R8G8B8A8_UNORM];
        let mut rendering = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(&formats)
            .depth_attachment_format(self.depth_format)
            .stencil_attachment_format(self.depth_format);
        let input = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
        let viewport =
            vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
        let raster = vk::PipelineRasterizationStateCreateInfo::default()
            .depth_clamp_enable(true)
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
            .line_width(1.0);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let depth = vk::PipelineDepthStencilStateCreateInfo::default();
        let attachments = [vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&attachments);
        let dynamic_info = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic);
        // SAFETY: valid create infos; the SPIR-V comes from naga, which
        // validated it. The modules are destroyed right here, the pipeline
        // in `GraphicsPipeline::drop`.
        unsafe {
            let vertex_module = device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(vertex), None)
                .map_err(failed("vkCreateShaderModule"))?;
            let fragment_module = match device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(fragment), None)
            {
                Ok(module) => module,
                Err(e) => {
                    device.destroy_shader_module(vertex_module, None);
                    return Err(failed("vkCreateShaderModule")(e));
                }
            };
            let stages = [
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::VERTEX)
                    .module(vertex_module)
                    .name(c"main"),
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .module(fragment_module)
                    .name(c"main"),
            ];
            let info = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vertex_input)
                .input_assembly_state(&input)
                .viewport_state(&viewport)
                .rasterization_state(&raster)
                .multisample_state(&multisample)
                .depth_stencil_state(&depth)
                .color_blend_state(&blend)
                .dynamic_state(&dynamic_info)
                .layout(self.layout)
                .push_next(&mut rendering);
            let created =
                device.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None);
            device.destroy_shader_module(vertex_module, None);
            device.destroy_shader_module(fragment_module, None);
            let pipeline = created.map_err(|(_, e)| failed("vkCreateGraphicsPipelines")(e))?[0];
            Ok(GraphicsPipeline { shared: self.shared.clone(), pipeline })
        }
    }
}
