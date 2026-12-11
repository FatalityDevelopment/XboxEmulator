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
    /// Its compute queue family, if usable.
    family: Option<u32>,
    properties: vk::PhysicalDeviceProperties,
    device: Device,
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
            .api_version(vk::API_VERSION_1_1);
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
                let family = families
                    .iter()
                    .position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE))
                    .filter(|_| usable)
                    .map(|family| family as u32);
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
                Candidate { physical, family, properties, device }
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
        let Candidate { physical, family, properties, device: Device { name, .. } } =
            candidates.remove(n);
        let family = family.expect("a usable device");
        let others = candidates.iter().map(Candidate::describe).collect();
        let priorities = [1.0];
        let queue_info = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&priorities);
        let features = vk::PhysicalDeviceFeatures::default().robust_buffer_access(true);
        let queues = [queue_info];
        let info =
            vk::DeviceCreateInfo::default().queue_create_infos(&queues).enabled_features(&features);
        // SAFETY: the features and queue family were checked above.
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
        let sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(SETS_PER_SUBMIT * BUFFERS_PER_SET)];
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
        assert!(buffers <= BUFFERS_PER_SET, "at most {BUFFERS_PER_SET} buffers");
        let device = &self.shared.device;
        let words: Vec<u32> =
            spirv.as_chunks::<4>().0.iter().map(|word| u32::from_le_bytes(*word)).collect();
        let bindings: Vec<_> = (0..buffers)
            .map(|binding| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(binding)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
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
                immediates,
            })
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
                Step::Dispatch { buffers, .. } => buffers,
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
        let dispatches = steps.iter().filter(|s| matches!(s, Step::Dispatch { .. })).count();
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
                    assert_eq!(immediates.len() as u32, pipeline.immediates, "push constant size");
                    assert!(groups <= self.max_groups, "{groups} workgroups");
                    assert!(Arc::ptr_eq(&pipeline.shared, &self.shared));
                    assert!(buffers.iter().all(|b| Arc::ptr_eq(&b.shared, &self.shared)));
                }
            }
        }
        let all_writes = vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE;
        let all_reads = vk::AccessFlags::SHADER_READ
            | vk::AccessFlags::SHADER_WRITE
            | vk::AccessFlags::TRANSFER_READ
            | vk::AccessFlags::TRANSFER_WRITE;
        let stages = vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER;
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
