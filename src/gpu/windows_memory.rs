//! On WDDM another process may occupy VRAM within our Vulkan budget.
//! Match the dedicated-usage counter by adapter LUID, never by bus order.
use ash::vk;
use std::ptr::{null, null_mut};
use windows_sys::Win32::System::Performance::*;

pub(super) fn dedicated_usage(adapter: &wgpu::hal::vulkan::Adapter) -> Option<u64> {
    let mut id = vk::PhysicalDeviceIDProperties::default();
    let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
    // SAFETY: the caller holds the adapter guard and checked Vulkan 1.1.
    unsafe {
        adapter
            .shared_instance()
            .raw_instance()
            .get_physical_device_properties2(adapter.raw_physical_device(), &mut props);
    }
    if id.device_luid_valid == 0 || !id.device_node_mask.is_power_of_two() {
        return None;
    }
    let luid = u64::from_le_bytes(id.device_luid);
    let path = format!(
        r"\GPU Adapter Memory(luid_0x{:08x}_0x{:08x}_phys_{})\Dedicated Usage",
        luid >> 32,
        luid as u32,
        id.device_node_mask.trailing_zeros()
    );
    let name: Vec<u16> = path.encode_utf16().chain([0]).collect();
    let mut query = null_mut();
    let mut counter = null_mut();
    let mut value = PDH_FMT_COUNTERVALUE::default();
    // SAFETY: all output locations live through the calls, the path is
    // NUL-terminated and closing the query also closes its counter.
    unsafe {
        if PdhOpenQueryW(null(), 0, &mut query) != 0 {
            return None;
        }
        let valid = PdhAddEnglishCounterW(query, name.as_ptr(), 0, &mut counter) == 0
            && PdhCollectQueryData(query) == 0
            && PdhGetFormattedCounterValue(counter, PDH_FMT_LARGE, null_mut(), &mut value) == 0
            && matches!(value.CStatus, PDH_CSTATUS_VALID_DATA | PDH_CSTATUS_NEW_DATA);
        PdhCloseQuery(query);
        if !valid {
            return None;
        }
        value.Anonymous.largeValue.try_into().ok()
    }
}
