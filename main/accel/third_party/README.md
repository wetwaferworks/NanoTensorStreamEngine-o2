# Third-party code used by the Vulkan streaming driver (accel/src/glimmer_stream_vk.c)

Unmodified copies, pinned to the versions below. Nothing here is built unless the build finds
accel/src/glimmer_stream_vk.c. The Vulkan runtime (vulkan-1.dll) is loaded at run time by volk;
nothing is linked against it.

| Folder | What | Version | Licence | Source archive SHA-256 |
|---|---|---|---|---|
| volk/ | volk, Vulkan function loader by Arseny Kapoulkine (zeux/volk): volk.c, volk.h | 1.4.350 | MIT (volk/LICENSE.md) | DA737C3EA86880A4A9BBEDE7696E46955425D7ED373B7B2225C5BF2F23343E60 |
| Vulkan-Headers/ | Vulkan API headers by The Khronos Group: include/vulkan, include/vk_video | vulkan-sdk-1.4.350.0 | Apache-2.0, some files MIT (Vulkan-Headers/LICENSE.md, LICENSES/) | 43441595055FF0F740BD9D417013C1F5B2F5F1F7B0E5CA1D49E3DEEB80777ADA |

Left out of the copies: volk's CMake, tests and generator; Vulkan-Headers' registry, tests, CMake and
the C++ bindings (*.hpp, *.cppm), none of which the engine uses. Every file kept is byte-for-byte the upstream file.

The shader compiler (glslang, Khronos, BSD-3-Clause and others) is a build tool only and is not part of
this tree; the generated SPIR-V (accel/shaders/glimmer_stream_vk_spv.h) is committed, so the engine build
does not need it.