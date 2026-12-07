# Toolchain for --gpu-stream-vk (2026-12-06, Seven)

Portable, nothing installed, no PATH or registry changes. Lives at
D:\scratch\vk-toolchain-2026-12-06 on TheWorkstation (downloaded 9:57 PM ET with
Invoke-WebRequest; curl's revocation check was offline). Only the build uses it.

| Component | Version | Archive SHA-256 | License |
|---|---|---|---|
| glslang (Khronos), release binaries glslang-16.7.0-windows-x86_64-release.zip (`bin\glslang.exe`, the program formerly named glslangValidator) | 16.7.0 (released 2026-12-01) | 33AC52645145FE2F31F4D7BD451D9B5B8843A38D43EFB8945AAB49CC9FE28AE1 | LICENSE.txt at tag 16.7.0 (SHA-256 17E70C676E1521FF3E4686F04A2053D93A7E28A33BE8DE7EC37AB0FF72FEB677): core under BSD-3-Clause, plus BSD-2-Clause, MIT and Apache-2.0 parts; the preprocessor adds an NVIDIA permissive notice; the file still carries a GPL-3.0 text with the Bison exception for the old Bison grammar, which it says was removed long ago. The release zip has no license file of its own. |
| Vulkan-Headers (Khronos) | vulkan-sdk-1.4.350.0 (VK_HEADER_VERSION 350) | 43441595055FF0F740BD9D417013C1F5B2F5F1F7B0E5CA1D49E3DEEB80777ADA | Apache-2.0 (some files MIT; LICENSE.md, LICENSES/) |
| volk (zeux/volk, Arseny Kapoulkine) | 1.4.350 | DA737C3EA86880A4A9BBEDE7696E46955425D7ED373B7B2225C5BF2F23343E60 | MIT (Copyright (c) 2018-2026 Arseny Kapoulkine) |

What ships: nothing from glslang (it is a build tool; the SPIR-V it emits from our
shader is our own work). volk.c/volk.h and the Vulkan headers are compiled in, so a
public build must carry their notices: volk's MIT text and the Vulkan-Headers
Apache-2.0 notice.

Credit lines (for the Vulkan status and any public README):
- Vulkan loading: volk by Arseny Kapoulkine (zeux/volk), MIT.
- Vulkan API headers: The Khronos Group, Vulkan-Headers, Apache-2.0.
- Shader compiler: glslang by The Khronos Group and contributors (BSD-3-Clause and others, see its LICENSE.txt).
- Direction: JD. Kernel order: Cortana's k_u8dot (3718e9a) on Elfie's engine and pack format. Implementation (CUDA and Vulkan drivers, integer fmaf shader): Seven.