param([int]$ParentId, [switch]$Once)
# The sampler runs in its own process so unavailable sensor APIs never interrupt inference.
$ErrorActionPreference = 'SilentlyContinue'
$gpu = Get-CimInstance Win32_VideoController | Where-Object { $_.PNPDeviceID -like 'PCI*' } |
    Sort-Object AdapterRAM -Descending | Select-Object -First 1
$displayKey = 'HKLM:/SYSTEM/CurrentControlSet/Control/Class/{4d36e968-e325-11ce-bfc1-08002be10318}'
$driver = Get-ChildItem $displayKey | Get-ItemProperty | Where-Object { $_.DriverDesc -eq $gpu.Name } |
    Sort-Object 'HardwareInformation.qwMemorySize' -Descending | Select-Object -First 1
$cpu = (Get-CimInstance Win32_Processor | Select-Object -First 1).Name
$os = Get-CimInstance Win32_OperatingSystem
$parent = if ($ParentId) { Get-Process -Id $ParentId }
if ($gpu.Name -match 'Radeon' -and (Test-Path -LiteralPath "$env:WINDIR/System32/atiadlxx.dll")) {
    # AMD ADL SDK, adl_structures.h (AdapterInfo, ADLPMLogDataOutput) and adl_defines.h.
    Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
[assembly: DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
public static class Sensors {
    const string dll = "atiadlxx.dll";
    delegate IntPtr Allocate(int size);
    static Allocate alloc = Marshal.AllocHGlobal;
    static IntPtr context;
    static int adapter = -1;
    [StructLayout(LayoutKind.Sequential, CharSet=CharSet.Ansi)]
    struct Info {
        public int size, index;
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst=256)] public string udid;
        public int bus, device, function, vendor;
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst=256)] public string name;
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst=256)] public string display;
        public int present, exist;
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst=256)] public string path;
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst=256)] public string ext;
        [MarshalAs(UnmanagedType.ByValTStr, SizeConst=256)] public string pnp;
        public int osIndex;
    }
    [DllImport(dll)] static extern int ADL2_Main_Control_Create(Allocate cb, int connected, out IntPtr ctx);
    [DllImport(dll)] static extern int ADL2_Adapter_NumberOfAdapters_Get(IntPtr ctx, out int count);
    [DllImport(dll)] static extern int ADL2_Adapter_AdapterInfo_Get(IntPtr ctx, [Out] Info[] info, int size);
    [DllImport(dll)] static extern int ADL2_New_QueryPMLogData_Get(IntPtr ctx, int id, [In,Out] int[] data);
    public static void Open(string name) {
        int n;
        if (ADL2_Main_Control_Create(alloc, 1, out context)!=0 ||
            ADL2_Adapter_NumberOfAdapters_Get(context, out n)!=0 || n<1 || n>256) return;
        var info=new Info[n];
        if (ADL2_Adapter_AdapterInfo_Get(context, info, n*Marshal.SizeOf(typeof(Info)))!=0) return;
        foreach (var item in info) if (item.name==name) { adapter=item.index; break; }
    }
    public static int?[] Read() {
        if (adapter<0) return null;
        var data = new int[1+2*256];
        data[0] = data.Length*4;
        if (ADL2_New_QueryPMLogData_Get(context, adapter, data)!=0) return null;
        var result = new int?[256];
        for(int i=0; i<256; ++i) if(data[1+2*i]!=0) result[i]=data[2+2*i];
        return result;
    }
}
'@
    try { [Sensors]::Open($gpu.Name) } catch {}
}
do {
    if ($ParentId -and (!$parent -or $parent.HasExited)) { break }
    $vram = Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory |
        Sort-Object DedicatedUsage -Descending | Select-Object -First 1
    $ram = Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory
    $load = Get-CimInstance Win32_PerfFormattedData_PerfOS_Processor -Filter "Name='_Total'"
    $disk = Get-CimInstance Win32_PerfFormattedData_PerfDisk_PhysicalDisk -Filter "Name='_Total'"
    $sensor = @{}
    try { $reading = [Sensors]::Read(); if ($reading) { $sensor = $reading } } catch {}
    $gpuLoad = $sensor[19]
    if ($null -eq $gpuLoad) {
        $gpuLoad = (Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUEngine |
            Where-Object { $_.Name.Contains($vram.Name) } | Measure-Object UtilizationPercentage -Maximum).Maximum
    }
    $watts = $sensor[73]
    if (!$watts) { $watts = $sensor[23] }
    [ordered]@{
        gpu=$gpu.Name; driver=$gpu.DriverVersion; gpu_load=$gpuLoad
        vram=$vram.DedicatedUsage; vram_total=$driver.'HardwareInformation.qwMemorySize'
        shared=$vram.SharedUsage; temperature=$sensor[8]; hotspot=$sensor[27]; power=$watts
        core_clock=$sensor[1]; memory_clock=$sensor[2]; cpu=$cpu; cpu_load=$load.PercentProcessorTime
        ram_free=$ram.AvailableBytes; ram_total=$os.TotalVisibleMemorySize * 1KB
        disk_read=$disk.DiskReadBytesPersec; disk_write=$disk.DiskWriteBytesPersec
    } | ConvertTo-Json -Compress
    if (!$Once) { Start-Sleep -Milliseconds 1500 }
} while (!$Once)
