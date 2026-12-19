#include "compute.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <string.h>

#define MAX_TIMESTAMPS 8192
#define EXTRA_COMMANDS 29  /* modes 2..30, including wide prompt tails */

typedef struct { uint64_t device; uint32_t bytes, host; } TransferSpan;

/* One host-visible storage arena. The caller owns offsets (in 32-bit words)
 * and records its dispatch sequence once, then updates inputs and replays it. */
struct Compute {
    int owns_device, profile_mode, recording_mode, wave32, integrated;
    VkInstance instance;
    VkDevice device;
    VkQueue queue;
    VkPhysicalDevice gpu;
    uint32_t bytes, mapped_bytes, family;
    VkBuffer local_buffer, workspace;
    VkDeviceMemory workspace_memory;
    uint32_t workspace_bytes;
    int owns_workspace, borrows_local;
    uint32_t private_mask, shared_mask;
    VkDeviceMemory local_memory;
    VkBuffer buffer;
    VkDeviceMemory memory;
    void *mapped;
    TransferSpan *spans;
    uint32_t span_count, host_table_bytes, host_table_offset, bindings;
    int invalid_transfer;
    VkDescriptorSetLayout set_layout;
    VkPipelineLayout layout;
    VkPipeline pipelines[256];
    uint32_t pipeline_count;
    VkDescriptorPool descriptors;
    VkDescriptorSet set;
    VkCommandPool commands;
    VkCommandBuffer cmd, decode_cmd, prompt_cmd, extra[EXTRA_COMMANDS];
    // Prompt schedules (mode 1 and extra slots) may continue in more command
    // buffers ("segments"), so a submission can pack them into short GPU jobs.
    VkCommandBuffer *more[1 + EXTRA_COMMANDS];
    uint32_t more_count[1 + EXTRA_COMMANDS];
    // With segment timing, each segment writes start/end timestamps; its last
    // measured duration lets a submission pack segments into jobs of a budget.
    VkQueryPool segment_timers;
    uint32_t segment_queries, open_segment;
    uint32_t *segment_query[1 + EXTRA_COMMANDS];   // first query of segment k
    float *segment_ms[1 + EXTRA_COMMANDS];         // last duration, 0 = unmeasured
    VkQueryPool timers;
    float timestamp_ns;
    uint32_t timed_dispatches;
    char name[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
};

void citron_free(Compute *c) {
    if (!c) return;
    if (c->device) {
        vkDeviceWaitIdle(c->device);
        vkDestroyQueryPool(c->device, c->timers, NULL);
        if (c->segment_timers) vkDestroyQueryPool(c->device, c->segment_timers, NULL);
        vkDestroyCommandPool(c->device, c->commands, NULL);
        vkDestroyDescriptorPool(c->device, c->descriptors, NULL);
        for (uint32_t i = 0; i < c->pipeline_count; ++i)
            vkDestroyPipeline(c->device, c->pipelines[i], NULL);
        vkDestroyPipelineLayout(c->device, c->layout, NULL);
        vkDestroyDescriptorSetLayout(c->device, c->set_layout, NULL);
        if (c->mapped) vkUnmapMemory(c->device, c->memory);
        if (c->owns_workspace) {
            vkDestroyBuffer(c->device, c->workspace, NULL);
            vkFreeMemory(c->device, c->workspace_memory, NULL);
        }
        if (!c->borrows_local) vkDestroyBuffer(c->device, c->local_buffer, NULL);
        vkFreeMemory(c->device, c->local_memory, NULL);
        vkDestroyBuffer(c->device, c->buffer, NULL);
        vkFreeMemory(c->device, c->memory, NULL);
        if (c->owns_device) vkDestroyDevice(c->device, NULL);
    }
    if (c->owns_device && c->instance) vkDestroyInstance(c->instance, NULL);
    for (uint32_t i = 0; i < 1 + EXTRA_COMMANDS; ++i) {
        free(c->more[i]); free(c->segment_query[i]); free(c->segment_ms[i]);
    }
    free(c->spans);
    free(c);
}

void citron_workspace_masks(Compute *c, uint32_t private_mask, uint32_t shared_mask) {
    c->private_mask = private_mask;
    c->shared_mask = shared_mask;
}

// wave: 0 lets the driver pick the subgroup size (it may vary per dispatch);
// 32 or 64 requires that size, which subgroup reductions of that width need.
static int add_pipeline(Compute *c, const uint32_t *code, size_t length, uint32_t count, const uint32_t *values, int wave) {
    // values: constants 0 and 1 (formats), then optionally 4 (a tuned shape).
    if (c->pipeline_count == sizeof(c->pipelines)/sizeof(c->pipelines[0]) || count > 3) return VK_ERROR_TOO_MANY_OBJECTS;
    VkSpecializationMapEntry entries[5] = {{0,0,4},{1,4,4},{4,8,4}};
    uint32_t data[5] = {0};
    if (count) memcpy(data, values, count*sizeof(*data));
    if (c->workspace_bytes) {
        entries[count] = (VkSpecializationMapEntry){2, count*4, 4};
        data[count++] = c->private_mask;
        entries[count] = (VkSpecializationMapEntry){3, count*4, 4};
        data[count++] = c->shared_mask;
    }
    VkSpecializationInfo spec = {count, entries, count*4, data};
    VkShaderModuleCreateInfo sm = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = length, .pCode = code};
    VkShaderModule shader;
    VkResult rc = vkCreateShaderModule(c->device, &sm, NULL, &shader);
    if (rc != VK_SUCCESS) return rc;
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo required = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
        .requiredSubgroupSize = (uint32_t)wave};
    VkComputePipelineCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .layout = c->layout, .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .pNext = wave && c->wave32 ? &required : NULL, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = shader, .pName = "main", .pSpecializationInfo = count ? &spec : NULL}};
    rc = vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &pi, NULL, &c->pipelines[c->pipeline_count]);
    vkDestroyShaderModule(c->device, shader, NULL);
    if (rc == VK_SUCCESS) ++c->pipeline_count;
    return rc;
}

int citron_add_variant(Compute *c, const uint32_t *code, size_t length, uint32_t count, const uint32_t *values) {
    return add_pipeline(c, code, length, count, values, 0);
}

int citron_add_wave32_variant(Compute *c, const uint32_t *code, size_t length, uint32_t count, const uint32_t *values) {
    return add_pipeline(c, code, length, count, values, 32);
}

int citron_add_wave64_variant(Compute *c, const uint32_t *code, size_t length, uint32_t count, const uint32_t *values) {
    return add_pipeline(c, code, length, count, values, 64);
}

int citron_add_matrix_kernel(Compute *c, const uint32_t *code, size_t length, int single_wave) {
    uint32_t size = c->wave32 ? 32 : 64;
    return add_pipeline(c, code, length, single_wave ? 1 : 0, &size, 32);
}

int citron_add_kernel(Compute *c, const uint32_t *code, size_t length) {
    return citron_add_variant(c, code, length, 0, NULL);
}

#define CHECK(call) do { rc = (call); if (rc != VK_SUCCESS) goto fail; } while (0)
// CPU-written arenas and readback spans live in system memory: the arena is
// copied to device memory by citron_upload, so staging it in VRAM would hold a
// second copy there while it loads, and the CPU writes cached memory faster.
static VkResult create_mapped_buffer(Compute *c,uint32_t bytes) {
    VkResult rc;
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = bytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
    CHECK(vkCreateBuffer(c->device, &bi, NULL, &c->buffer));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(c->device, c->buffer, &req);
    VkPhysicalDeviceMemoryProperties mem;
    vkGetPhysicalDeviceMemoryProperties(c->gpu, &mem);
    VkMemoryPropertyFlags flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t i=mem.memoryTypeCount;
    int best=-1;
    for (uint32_t j=0;j<mem.memoryTypeCount;j++) {
        VkMemoryPropertyFlags properties=mem.memoryTypes[j].propertyFlags;
        if (!(req.memoryTypeBits & (1u<<j)) || (properties & flags)!=flags) continue;
        if (mem.memoryHeaps[mem.memoryTypes[j].heapIndex].size < req.size) continue;  /* APU: carve-out too small */
        int local=(properties & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)!=0;
        int cached=(properties & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)!=0;
        int score=2*cached + !local;
        if (score>best) { i=j; best=score; }
    }
    if (i == mem.memoryTypeCount) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
    VkMemoryAllocateInfo alloc = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size, .memoryTypeIndex = i};
    CHECK(vkAllocateMemory(c->device, &alloc, NULL, &c->memory));
    CHECK(vkBindBufferMemory(c->device, c->buffer, c->memory, 0));
    c->mapped_bytes = bytes;
    CHECK(vkMapMemory(c->device, c->memory, 0, bytes, 0, &c->mapped));
    return VK_SUCCESS;
fail:
    return rc;
}

/* APU port: on integrated GPUs (Radeon 880M/860M...) the DEVICE_LOCAL heap is only the BIOS
 * carve-out (often 512 MiB), while the GPU reads system RAM (GTT) at the same speed. Pick a
 * DEVICE_LOCAL type only when its heap can hold the allocation; otherwise any type whose heap can. */
static uint32_t citron_pick_local(const VkPhysicalDeviceMemoryProperties *mem, uint32_t bits, VkDeviceSize size) {
    for (int pass = 0; pass < 2; ++pass)
        for (uint32_t j = 0; j < mem->memoryTypeCount; ++j) {
            if (!(bits & (1u << j))) continue;
            if (mem->memoryHeaps[mem->memoryTypes[j].heapIndex].size < size) continue;
            if (pass == 0 && !(mem->memoryTypes[j].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) continue;
            return j;
        }
    return mem->memoryTypeCount;
}

/* Citron's matrix kernels are written for the RDNA3 fragment layout (RDNA4
 * lays fragments out differently, #5). Product names identify RDNA3 under any
 * driver; RADV also names the chip (NAVI3x, or GFX11xx for integrated GPUs). */
//
// Integrated RDNA3.5 GPUs of Ryzen AI 300 laptops share the layout: RADV names them by
// chip (STRIX for the Radeon 880M/890M and Strix Halo, KRACKAN for the 860M/840M).
// CITRON_ANY_GPU=1 accepts any AMD GPU, for trying others.
static int rdna3(const VkPhysicalDeviceProperties *props) {
    static const char *const names[] = {"RX 7", "PRO W7", "NAVI3", "GFX11", "STRIX", "KRACKAN"};
    if (props->vendorID != 0x1002) return 0;
    const char *any = getenv("CITRON_ANY_GPU");
    if (any && *any && strcmp(any, "0")) return 1;
    for (size_t i = 0; i < sizeof(names)/sizeof(*names); ++i)
        if (strstr(props->deviceName, names[i])) return 1;
    return 0;
}

/* The GPU at index, or else the most preferred RDNA3 Radeon: an RX 7900 XTX
 * (the target), then another discrete GPU, then an integrated one. */
static VkResult select_gpu(VkInstance instance, int index, VkPhysicalDevice *gpu,
                           VkPhysicalDeviceProperties *props, char *error) {
    uint32_t count = 0;
    VkResult rc = vkEnumeratePhysicalDevices(instance, &count, NULL);
    if (rc != VK_SUCCESS) return rc;
    VkPhysicalDevice *devices = calloc(count ? count : 1, sizeof(*devices));
    if (!devices) return VK_ERROR_OUT_OF_HOST_MEMORY;
    rc = vkEnumeratePhysicalDevices(instance, &count, devices);
    if (rc != VK_SUCCESS && rc != VK_INCOMPLETE) { free(devices); return rc; }
    int best = -1, best_rank = 3;
    for (uint32_t i = 0; i < count; ++i) {
        if (index >= 0 && i != (uint32_t)index) continue;
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(devices[i], &p);
        if (!rdna3(&p)) {
            if (index >= 0)
                snprintf(error, VK_MAX_PHYSICAL_DEVICE_NAME_SIZE + 128,
                         "Vulkan GPU %u is %s. Citron requires an RDNA3 Radeon.", i, p.deviceName);
            continue;
        }
        int rank = strstr(p.deviceName, "7900 XTX") ? 0 : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 1 : 2;
        if (rank < best_rank) { best = (int)i; best_rank = rank; *props = p; }
    }
    if (best >= 0) {
        *gpu = devices[best];
        error[0] = 0;
        free(devices);
        return VK_SUCCESS;
    }
    free(devices);
    if (!error[0]) {
        if (index >= 0)
            snprintf(error, VK_MAX_PHYSICAL_DEVICE_NAME_SIZE + 128, "Vulkan GPU index %d was not found", index);
        else
            strcpy(error, "No RDNA3 Radeon is visible to Vulkan (set CITRON_ANY_GPU=1 to try another AMD GPU)");
    }
    return VK_ERROR_INITIALIZATION_FAILED;
}

int citron_create(Compute **out, uint32_t bytes, const uint32_t *code, size_t length, Compute *parent, int gpu_index, char device_error[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE + 128], int profile_decode, uint32_t host_table_bytes, uint32_t shared_buffers, uint32_t workspace_bytes) {
    device_error[0] = 0;
    Compute *c = calloc(1, sizeof(*c));
    if (!c) return VK_ERROR_OUT_OF_HOST_MEMORY;
    VkResult rc;
    VkPhysicalDevice gpu;
    uint32_t family = 0;
    int timestamps = 0;
    VkPhysicalDeviceProperties props;
    c->bytes = bytes;
    c->workspace_bytes = workspace_bytes;
    c->host_table_bytes = host_table_bytes;
    if (parent) {
        c->gpu = gpu = parent->gpu;
        c->device = parent->device;
        c->wave32 = parent->wave32;
        c->integrated = parent->integrated;
        c->queue = parent->queue;
        family = parent->family;
        timestamps = parent->timestamp_ns > 0;
        vkGetPhysicalDeviceProperties(gpu, &props);
        memcpy(c->name, parent->name, sizeof(c->name));
    } else {
        c->owns_device = 1;
        VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3};
        VkInstanceCreateInfo instance = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
        CHECK(vkCreateInstance(&instance, NULL, &c->instance));
        CHECK(select_gpu(c->instance, gpu_index, &gpu, &props, device_error));
        c->gpu = gpu;
        uint32_t n = 0;
        memcpy(c->name, props.deviceName, sizeof(c->name));
        c->integrated = props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
        if (bytes > props.limits.maxStorageBufferRange) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &n, NULL);
        VkQueueFamilyProperties *families = calloc(n, sizeof(*families));
        if (!families) { rc = VK_ERROR_OUT_OF_HOST_MEMORY; goto fail; }
        vkGetPhysicalDeviceQueueFamilyProperties(gpu, &n, families);
        while (family < n && !(families[family].queueFlags & VK_QUEUE_COMPUTE_BIT)) ++family;
        // Integrated GPUs share the GPU with the desktop: they run on a compute-only queue,
        // a separate hardware ring, so the compositor's graphics work is not queued behind
        // Citron's jobs (on the graphics queue the desktop froze for whole prompt batches).
        // CITRON_QUEUE=graphics keeps the graphics queue.
        const char *queue_choice = getenv("CITRON_QUEUE");
        if (c->integrated && !(queue_choice && !strcmp(queue_choice, "graphics")))
            for (uint32_t f = 0; f < n; ++f)
                if ((families[f].queueFlags & VK_QUEUE_COMPUTE_BIT) && !(families[f].queueFlags & VK_QUEUE_GRAPHICS_BIT) &&
                    families[f].timestampValidBits == 64) { family = f; break; }
        timestamps = family < n && families[family].timestampValidBits == 64;
        free(families);
        if (family == n) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
        float priority = 1;
        VkDeviceQueueCreateInfo qi = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            .queueFamilyIndex = family, .queueCount = 1, .pQueuePriorities = &priority};
        // CITRON_QUEUE_PRIORITY=low asks for a low global (system-wide) queue priority.
        // Accepted by RADV, but measured no better for the desktop than the compute queue
        // alone and slower for Citron, so it is not the default.
        const char *priority_choice = getenv("CITRON_QUEUE_PRIORITY");
        const char *priority_extension = NULL;
        if (c->integrated && priority_choice && !strcmp(priority_choice, "low")) {
            uint32_t count = 0;
            vkEnumerateDeviceExtensionProperties(gpu, NULL, &count, NULL);
            VkExtensionProperties *available = calloc(count, sizeof(*available));
            if (available) {
                vkEnumerateDeviceExtensionProperties(gpu, NULL, &count, available);
                for (uint32_t i = 0; i < count && !priority_extension; ++i)
                    if (!strcmp(available[i].extensionName, "VK_KHR_global_priority")) priority_extension = "VK_KHR_global_priority";
                for (uint32_t i = 0; i < count && !priority_extension; ++i)
                    if (!strcmp(available[i].extensionName, "VK_EXT_global_priority")) priority_extension = "VK_EXT_global_priority";
                free(available);
            }
        }
        VkDeviceQueueGlobalPriorityCreateInfoKHR global = {
            .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_KHR,
            .globalPriority = VK_QUEUE_GLOBAL_PRIORITY_LOW_KHR};
        if (priority_extension) qi.pNext = &global;
        VkPhysicalDeviceVulkan13Features v13 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        VkPhysicalDeviceFeatures2 features = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &v13};
        vkGetPhysicalDeviceFeatures2(gpu, &features);
        if (!v13.shaderIntegerDotProduct) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
        VkPhysicalDeviceSubgroupSizeControlProperties subgroup = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
        VkPhysicalDeviceProperties2 props2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &subgroup};
        vkGetPhysicalDeviceProperties2(gpu, &props2);
        c->wave32 = v13.subgroupSizeControl && subgroup.minSubgroupSize <= 32 && subgroup.maxSubgroupSize >= 32 &&
                    (subgroup.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT);
        v13 = (VkPhysicalDeviceVulkan13Features){.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
            .shaderIntegerDotProduct = VK_TRUE, .subgroupSizeControl = c->wave32};
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR matrix = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
        VkPhysicalDeviceVulkan12Features v12 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &matrix};
        VkPhysicalDeviceVulkan11Features v11 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext = &v12};
        features.pNext = &v11;
        vkGetPhysicalDeviceFeatures2(gpu, &features);
        if (workspace_bytes && !v12.shaderStorageBufferArrayNonUniformIndexing) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
        int cooperative = matrix.cooperativeMatrix && v12.shaderFloat16 && v11.storageBuffer16BitAccess;
        matrix.cooperativeMatrixRobustBufferAccess = VK_FALSE;
        v12 = (VkPhysicalDeviceVulkan12Features){.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
            .shaderFloat16 = cooperative, .shaderInt8 = v12.shaderInt8,
            .shaderStorageBufferArrayNonUniformIndexing = workspace_bytes != 0,
            .vulkanMemoryModel = v12.vulkanMemoryModel, .pNext = &matrix};
        v11 = (VkPhysicalDeviceVulkan11Features){.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
            .storageBuffer16BitAccess = cooperative, .pNext = &v12};
        if (!cooperative) v12.pNext = NULL;
        v13.pNext = &v11;
        const char *extensions[2];
        uint32_t extension_count = 0;
        if (cooperative) extensions[extension_count++] = VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME;
        if (priority_extension) extensions[extension_count++] = priority_extension;
        VkDeviceCreateInfo di = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            .queueCreateInfoCount = 1, .pQueueCreateInfos = &qi, .pNext = &v13,
            .enabledExtensionCount = extension_count, .ppEnabledExtensionNames = extensions};
        rc = vkCreateDevice(gpu, &di, NULL, &c->device);
        if (rc != VK_SUCCESS && priority_extension) {
            fprintf(stderr, "citron: low queue priority refused (Vulkan %d); using the default priority\n", rc);
            qi.pNext = NULL;
            di.enabledExtensionCount = cooperative ? 1u : 0u;
            rc = vkCreateDevice(gpu, &di, NULL, &c->device);
        }
        if (rc != VK_SUCCESS) goto fail;
        if (c->integrated)
            fprintf(stderr, "citron: queue family %u%s\n", family, priority_extension ? ", low global priority" : "");
        vkGetDeviceQueue(c->device, family, 0, &c->queue);
    }
    c->family = family;
    if (bytes > props.limits.maxStorageBufferRange) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
    CHECK(create_mapped_buffer(c,bytes));
    if (shared_buffers>6) { rc=VK_ERROR_INITIALIZATION_FAILED; goto fail; }
    uint32_t bindings = c->bindings = (host_table_bytes ? 2 : 1) + shared_buffers;
    VkDescriptorSetLayoutBinding binding[8];
    for (uint32_t i=0; i<bindings; ++i)
        binding[i] = (VkDescriptorSetLayoutBinding){.binding=i, .descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount=1, .stageFlags=VK_SHADER_STAGE_COMPUTE_BIT};
    if (workspace_bytes) binding[0].descriptorCount = 2;
    VkDescriptorSetLayoutCreateInfo sl = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = bindings, .pBindings = binding};
    CHECK(vkCreateDescriptorSetLayout(c->device, &sl, NULL, &c->set_layout));
    VkPushConstantRange push = {.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .size = 64};
    VkPipelineLayoutCreateInfo pl = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1, .pSetLayouts = &c->set_layout, .pushConstantRangeCount = 1, .pPushConstantRanges = &push};
    CHECK(vkCreatePipelineLayout(c->device, &pl, NULL, &c->layout));
    CHECK(citron_add_kernel(c, code, length));
    VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, bindings + (workspace_bytes != 0)};
    VkDescriptorPoolCreateInfo dp = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &ps};
    CHECK(vkCreateDescriptorPool(c->device, &dp, NULL, &c->descriptors));
    VkDescriptorSetAllocateInfo sa = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = c->descriptors, .descriptorSetCount = 1, .pSetLayouts = &c->set_layout};
    CHECK(vkAllocateDescriptorSets(c->device, &sa, &c->set));
    VkDescriptorBufferInfo db = {c->buffer, 0, bytes};
    VkWriteDescriptorSet write = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = c->set, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &db};
    vkUpdateDescriptorSets(c->device, 1, &write, 0, NULL);
    if (workspace_bytes) {
        if (parent) {
            if (parent->workspace_bytes != workspace_bytes) { rc = VK_ERROR_INITIALIZATION_FAILED; goto fail; }
            c->workspace = parent->workspace;
        } else {
            c->owns_workspace = 1;
            VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = workspace_bytes,
                .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT};
            CHECK(vkCreateBuffer(c->device, &bi, NULL, &c->workspace));
            VkMemoryRequirements req;
            VkPhysicalDeviceMemoryProperties mem;
            vkGetBufferMemoryRequirements(c->device, c->workspace, &req);
            vkGetPhysicalDeviceMemoryProperties(c->gpu, &mem);
            uint32_t i = citron_pick_local(&mem, req.memoryTypeBits, req.size);
            if (i == mem.memoryTypeCount) { rc = VK_ERROR_FEATURE_NOT_PRESENT; goto fail; }
            VkMemoryAllocateInfo alloc = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = req.size, .memoryTypeIndex = i};
            CHECK(vkAllocateMemory(c->device, &alloc, NULL, &c->workspace_memory));
            CHECK(vkBindBufferMemory(c->device, c->workspace, c->workspace_memory, 0));
        }
        db = (VkDescriptorBufferInfo){c->workspace, 0, workspace_bytes};
        write.dstArrayElement = 1;
        vkUpdateDescriptorSets(c->device, 1, &write, 0, NULL);
    }
    VkCommandPoolCreateInfo cp = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = family};
    CHECK(vkCreateCommandPool(c->device, &cp, NULL, &c->commands));
    VkCommandBufferAllocateInfo ca = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->commands, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    CHECK(vkAllocateCommandBuffers(c->device, &ca, &c->cmd));
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    CHECK(vkBeginCommandBuffer(c->cmd, &begin));
    c->profile_mode = getenv("CITRON_PROFILE_PROMPT") ? 1 : 0;
    // Time one extra prompt schedule instead, e.g. a PrefillPacer width (mode 25-29).
    const char *schedule = getenv("CITRON_PROFILE_PROMPT_MODE");
    if (schedule) c->profile_mode = atoi(schedule);
    const char *width = getenv("CITRON_PROFILE_VERIFY_WIDTH");
    if (width) {
        // Match Qwen4VerifierGraph::WIDTH_MODES for the recorded windows.
        static const uint8_t modes[] = {2,16,3,17,18,19,4};
        if (width[0] < '2' || width[0] > '8' || width[1]) { rc = VK_ERROR_INITIALIZATION_FAILED; goto fail; }
        c->profile_mode = modes[width[0] - '2'];
    }
    c->timestamp_ns = timestamps ? props.limits.timestampPeriod : 0;
    if (timestamps && (profile_decode || getenv("CITRON_PROFILE") || c->profile_mode)) {
        VkQueryPoolCreateInfo query = {.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = MAX_TIMESTAMPS};
        CHECK(vkCreateQueryPool(c->device, &query, NULL, &c->timers));
        if (c->profile_mode == 0) vkCmdResetQueryPool(c->cmd, c->timers, 0, MAX_TIMESTAMPS);
    }
    vkCmdBindPipeline(c->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipelines[0]);
    *out = c;
    return VK_SUCCESS;
fail:
    citron_free(c);
    return rc;
}

uint32_t citron_mapped_bytes(Compute *c) { return c->mapped_bytes; }
void *citron_mapped(Compute *c) { return c->mapped; }
const char *citron_device_name(Compute *c) { return c->name; }
int citron_integrated(Compute *c) { return c->integrated; }

/* Whether the GPU citron_create would pick for gpu_index is integrated (1) or not
 * (0), or -1 if none can be picked: graphs choose what to record before any context. */
int citron_probe_integrated(int gpu_index) {
    VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_3};
    VkInstanceCreateInfo info = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
    VkInstance instance;
    if (vkCreateInstance(&info, NULL, &instance) != VK_SUCCESS) return -1;
    VkPhysicalDevice gpu;
    VkPhysicalDeviceProperties props;
    char error[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE + 128] = {0};
    VkResult rc = select_gpu(instance, gpu_index, &gpu, &props, error);
    vkDestroyInstance(instance, NULL);
    return rc == VK_SUCCESS ? props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU : -1;
}

static void barrier(Compute *c, VkPipelineStageFlags dst, VkAccessFlags access) {
    VkMemoryBarrier b = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = access};
    vkCmdPipelineBarrier(c->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, dst, 0, 1, &b, 0, NULL, 0, NULL);
}

void citron_dispatch(Compute *c, const uint32_t params[4], uint32_t groups) {
    vkCmdBindDescriptorSets(c->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->layout, 0, 1, &c->set, 0, NULL);
    vkCmdPushConstants(c->cmd, c->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, params);
    vkCmdDispatch(c->cmd, groups, 1, 1);
    barrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
}

static void record_grid(Compute *c, uint32_t kernel, const uint32_t params[16], uint32_t groups, uint32_t batch, uint32_t depth, int join) {
    int timed = c->profile_mode == c->recording_mode && c->timers && c->timed_dispatches < MAX_TIMESTAMPS / 2;
    if (timed) vkCmdWriteTimestamp(c->cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, c->timers, 2*c->timed_dispatches);
    vkCmdBindPipeline(c->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->pipelines[kernel]);
    vkCmdBindDescriptorSets(c->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c->layout, 0, 1, &c->set, 0, NULL);
    vkCmdPushConstants(c->cmd, c->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 64, params);
    vkCmdDispatch(c->cmd, groups, batch, depth);
    if (join) barrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    if (timed) vkCmdWriteTimestamp(c->cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, c->timers, 2*c->timed_dispatches++ + 1);
}

void citron_record_grid(Compute *c, uint32_t kernel, const uint32_t params[16], uint32_t groups, uint32_t batch, uint32_t depth) {
    record_grid(c,kernel,params,groups,batch,depth,1);
}

// The following independent dispatch provides the barrier for both grids.
void citron_record_grid_unjoined(Compute *c, uint32_t kernel, const uint32_t params[16], uint32_t groups, uint32_t batch, uint32_t depth) {
    record_grid(c,kernel,params,groups,batch,depth,0);
}

void citron_record(Compute *c, uint32_t kernel, const uint32_t params[16], uint32_t groups) {
    citron_record_grid(c, kernel, params, groups, 1, 1);
}

static void memory_barrier(VkCommandBuffer cmd, VkPipelineStageFlags src, VkAccessFlags src_access,
                           VkPipelineStageFlags dst, VkAccessFlags dst_access) {
    VkMemoryBarrier b = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = src_access,
        .dstAccessMask = dst_access};
    vkCmdPipelineBarrier(cmd, src, dst, 0, 1, &b, 0, NULL, 0, NULL);
}

// Upload the initialized arena once. Only the per-token input and output ranges
// cross the host bus on replay. The other callers can still use a mapped arena.
static int allocate_local(Compute *c) {
    VkResult rc;
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = c->bytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    CHECK(vkCreateBuffer(c->device, &bi, NULL, &c->local_buffer));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(c->device, c->local_buffer, &req);
    VkPhysicalDeviceMemoryProperties mem;
    vkGetPhysicalDeviceMemoryProperties(c->gpu, &mem);
    uint32_t i = citron_pick_local(&mem, req.memoryTypeBits, req.size);
    if (i == mem.memoryTypeCount) return VK_ERROR_FEATURE_NOT_PRESENT;
    VkMemoryAllocateInfo alloc = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size, .memoryTypeIndex = i};
    CHECK(vkAllocateMemory(c->device, &alloc, NULL, &c->local_memory));
    CHECK(vkBindBufferMemory(c->device, c->local_buffer, c->local_memory, 0));
    return VK_SUCCESS;
fail:
    return rc;
}

// Recurrent-depth passes share weights in the owner's buffer. Each pass
// initializes only its disjoint region for state, parameters, and scratch.
int citron_upload_region(Compute *c, Compute *owner, uint32_t offset) {
    VkResult rc;
    if (offset >= c->bytes || c->local_buffer) return VK_ERROR_INITIALIZATION_FAILED;
    if (owner) {
        if (!owner->local_buffer || owner->device != c->device || c->bytes > owner->bytes)
            return VK_ERROR_INITIALIZATION_FAILED;
        c->local_buffer = owner->local_buffer;
        c->borrows_local = 1;
    } else {
        CHECK(allocate_local(c));
    }
    VkDescriptorBufferInfo db = {c->local_buffer, 0, c->bytes};
    VkWriteDescriptorSet write = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = c->set, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &db};
    vkUpdateDescriptorSets(c->device, 1, &write, 0, NULL);
    VkCommandBuffer tmp;
    VkCommandBufferAllocateInfo ca = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->commands, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    CHECK(vkAllocateCommandBuffers(c->device, &ca, &tmp));
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    CHECK(vkBeginCommandBuffer(tmp, &begin));
    VkBufferCopy copy = {offset, offset, c->bytes-offset};
    vkCmdCopyBuffer(tmp, c->buffer, c->local_buffer, 1, &copy);
    memory_barrier(tmp, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    CHECK(vkEndCommandBuffer(tmp));
    VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &tmp};
    CHECK(vkQueueSubmit(c->queue, 1, &submit, VK_NULL_HANDLE));
    CHECK(vkQueueWaitIdle(c->queue));
    vkFreeCommandBuffers(c->device, c->commands, 1, &tmp);
    return VK_SUCCESS;
fail:
    return rc;
}

int citron_upload(Compute *c) { return citron_upload_region(c, NULL, 0); }

// Once the device copy is ready, replace the upload allocation with just
// the host-visible ranges used by the recorded command buffers.
int citron_compact_staging(Compute *c,const uint64_t *ranges,uint32_t count) {
    if (!count || !c->local_buffer || c->spans) return VK_ERROR_INITIALIZATION_FAILED;
    TransferSpan *spans=calloc(count,sizeof(*spans));
    if (!spans) return VK_ERROR_OUT_OF_HOST_MEMORY;
    c->spans=spans;
    uint32_t bytes=0;
    for (uint32_t i=0;i<count;i++) {
        uint64_t start=ranges[2*i],length=ranges[2*i+1];
        uint32_t limit=start>>32 ? c->workspace_bytes : c->bytes;
        uint32_t offset=(uint32_t)start;
        if (start>>33 || !length || offset>limit || length>limit-offset || length>UINT32_MAX-bytes ||
            (i && start<spans[i-1].device+spans[i-1].bytes)) return VK_ERROR_INITIALIZATION_FAILED;
        spans[i]=(TransferSpan){start,length,bytes};
        bytes+=length;
    }
    if (c->host_table_bytes > UINT32_MAX-bytes) return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    c->host_table_offset=bytes;
    VkBuffer upload=c->buffer;
    VkDeviceMemory allocation=c->memory;
    void *mapped=c->mapped;
    c->buffer=VK_NULL_HANDLE;
    c->memory=VK_NULL_HANDLE;
    c->mapped=NULL;
    VkResult rc=create_mapped_buffer(c,bytes+c->host_table_bytes);
    if (rc==VK_SUCCESS)
        for (uint32_t i=0;i<count;i++)
            if (!(spans[i].device>>32))
                memcpy((char *)c->mapped+spans[i].host,(char *)mapped+spans[i].device,spans[i].bytes);
    vkUnmapMemory(c->device,allocation);
    vkDestroyBuffer(c->device,upload,NULL);
    vkFreeMemory(c->device,allocation,NULL);
    if (rc==VK_SUCCESS && c->host_table_bytes) {
        VkDescriptorBufferInfo db={c->buffer,0,bytes+c->host_table_bytes};
        VkWriteDescriptorSet write={.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,.dstSet=c->set,.dstBinding=1,
            .descriptorCount=1,.descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,.pBufferInfo=&db};
        vkUpdateDescriptorSets(c->device,1,&write,0,NULL);
    }
    c->span_count=count;
    return rc;
}

uint32_t citron_host_table_offset(Compute *c) { return c->host_table_offset; }

static uint32_t transfer_offset(Compute *c,uint64_t offset,uint32_t bytes) {
    if (!c->spans) return offset;
    for (uint32_t i=0;i<c->span_count;i++) {
        TransferSpan r=c->spans[i];
        uint64_t delta=offset-r.device;
        if (delta<=r.bytes && bytes<=r.bytes-delta) return r.host+delta;
    }
    return UINT32_MAX;
}

void *citron_transfer_address(Compute *c,uint64_t offset,uint32_t bytes) {
    if (!c->spans && (offset > c->mapped_bytes || bytes > c->mapped_bytes - offset)) return NULL;
    uint32_t host=transfer_offset(c,offset,bytes);
    return host==UINT32_MAX ? NULL : (char *)c->mapped+host;
}

// Copy one chunk of occupied KV rows between the device and mapped staging.
int citron_transfer_kv(Compute *c, uint32_t offset, uint32_t scratch, uint32_t n, int upload) {
    uint32_t host = transfer_offset(c, scratch, n);
    if (host == UINT32_MAX || !n || ((n | offset) & 3) ||
        offset > c->bytes || n > c->bytes - offset) return VK_ERROR_INITIALIZATION_FAILED;
    VkCommandBuffer cmd;
    VkCommandBufferAllocateInfo alloc = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->commands, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    VkResult rc = vkAllocateCommandBuffers(c->device, &alloc, &cmd);
    if (rc != VK_SUCCESS) return rc;
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    rc = vkBeginCommandBuffer(cmd, &begin);
    if (rc == VK_SUCCESS) {
        memory_barrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                       VK_ACCESS_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
        VkBufferCopy copy = {upload ? host : offset, upload ? offset : host, n};
        vkCmdCopyBuffer(cmd, upload ? c->buffer : c->local_buffer, upload ? c->local_buffer : c->buffer, 1, &copy);
        memory_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_MEMORY_READ_BIT);
        rc = vkEndCommandBuffer(cmd);
    }
    VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd};
    if (rc == VK_SUCCESS) rc = vkQueueSubmit(c->queue, 1, &submit, VK_NULL_HANDLE);
    if (rc == VK_SUCCESS) rc = vkQueueWaitIdle(c->queue);
    vkFreeCommandBuffers(c->device, c->commands, 1, &cmd);
    return rc;
}

// Upload n input ranges with one barrier on each side, rather than one per
// range: a run's inputs (tokens, positions, PLE rows, rotary positions...)
// are recorded together.
void citron_inputs(Compute *c, const uint64_t *offsets, const uint32_t *bytes, unsigned n) {
    VkBufferCopy local[16], shared[16];
    unsigned nlocal = 0, nshared = 0;
    if (n > 16) { c->invalid_transfer=1; return; }
    for (unsigned i = 0; i < n; ++i) {
        uint32_t host=transfer_offset(c,offsets[i],bytes[i]);
        if (host==UINT32_MAX) { c->invalid_transfer=1; return; }
        VkBufferCopy copy = {host, (uint32_t)offsets[i], bytes[i]};
        if (offsets[i] >> 32) shared[nshared++] = copy; else local[nlocal++] = copy;
    }
    // A shared input may reuse bytes just read by the preceding group's
    // compute dispatches or residual copy. Order the overwrite after both.
    if (nshared)
        memory_barrier(c->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    if (nlocal) vkCmdCopyBuffer(c->cmd, c->buffer, c->local_buffer, nlocal, local);
    if (nshared) vkCmdCopyBuffer(c->cmd, c->buffer, c->workspace, nshared, shared);
    memory_barrier(c->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
}

void citron_input(Compute *c, uint64_t offset, uint32_t bytes) { citron_inputs(c, &offset, &bytes, 1); }

void citron_output(Compute *c, uint64_t offset, uint32_t bytes) {
    uint32_t host=transfer_offset(c,offset,bytes);
    if (host==UINT32_MAX) { c->invalid_transfer=1; return; }
    VkBufferCopy copy = {(uint32_t)offset, host, bytes};
    memory_barrier(c->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                   VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    vkCmdCopyBuffer(c->cmd, offset>>32 ? c->workspace : c->local_buffer, c->buffer, 1, &copy);
    memory_barrier(c->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
}

#define SEGMENT_QUERIES 16384
static void start_segment(Compute *c);
static void end_segment(Compute *c);

int citron_finish(Compute *c) {
    if (c->invalid_transfer) return VK_ERROR_INITIALIZATION_FAILED;
    end_segment(c);
    barrier(c, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    return vkEndCommandBuffer(c->cmd);
}

int citron_run(Compute *c) {
    VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &c->cmd};
    VkResult rc = vkQueueSubmit(c->queue, 1, &submit, VK_NULL_HANDLE);
    return rc == VK_SUCCESS ? vkQueueWaitIdle(c->queue) : rc;
}

int citron_last_times(Compute *c, double *ms, uint32_t capacity) {
    uint64_t ticks[MAX_TIMESTAMPS];
    uint32_t n = c->timed_dispatches;
    if (!n || n > capacity) return 0;
    if (vkGetQueryPoolResults(c->device, c->timers, 0, 2*n, sizeof(ticks), ticks, sizeof(*ticks),
                              VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) return 0;
    for (uint32_t i = 0; i < n; ++i) ms[i] = (ticks[2*i+1]-ticks[2*i]) * (double)c->timestamp_ns / 1e6;
    return n;
}

// Absolute device times in ns: start and end of each timed dispatch.
int citron_last_ticks(Compute *c, double *ns, uint32_t capacity) {
    uint64_t ticks[MAX_TIMESTAMPS];
    uint32_t n = c->timed_dispatches;
    if (!n || n > capacity) return 0;
    if (vkGetQueryPoolResults(c->device, c->timers, 0, 2*n, sizeof(ticks), ticks, sizeof(*ticks),
                              VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) return 0;
    for (uint32_t i = 0; i < 2*n; ++i) ns[i] = ticks[i] * (double)c->timestamp_ns;
    return n;
}

// Bind another arena on the same device for read-only shader access.
int citron_bind_shared_buffer(Compute *dst, uint32_t binding, Compute *src) {
    if (binding < (dst->host_table_bytes ? 2u : 1u) || binding >= dst->bindings ||
        dst->device != src->device || !src->local_buffer) return VK_ERROR_INITIALIZATION_FAILED;
    VkDescriptorBufferInfo db = {src->local_buffer, 0, src->bytes};
    VkWriteDescriptorSet write = {.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet=dst->set,
        .dstBinding=binding, .descriptorCount=1, .descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo=&db};
    vkUpdateDescriptorSets(dst->device,1,&write,0,NULL);
    return VK_SUCCESS;
}

void citron_link(Compute *dst, Compute *src, uint64_t input, uint64_t output, uint32_t bytes) {
    memory_barrier(dst->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                   VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    VkBuffer source = output >> 32 ? src->workspace : src->local_buffer;
    VkBuffer target = input >> 32 ? dst->workspace : dst->local_buffer;
    uint32_t from=(uint32_t)output, to=(uint32_t)input;
    if (source == target && from == to) {
        memory_barrier(dst->cmd,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_WRITE_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        return;
    }
    // Overlapping tensor lifetimes are packed independently in adjacent
    // groups. Vulkan copies may not overlap, so move toward the free end.
    uint32_t step = source != target ? bytes : (from > to ? from-to : to-from);
    for (uint32_t done=0; done<bytes;) {
        uint32_t count=bytes-done < step ? bytes-done : step;
        uint32_t offset=to>from ? bytes-done-count : done;
        VkBufferCopy copy = {from+offset,to+offset,count};
        vkCmdCopyBuffer(dst->cmd, source, target, 1, &copy);
        done+=count;
        if (done<bytes)
            memory_barrier(dst->cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT,VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    }
    memory_barrier(dst->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
}

// Record a second schedule against the same resident weights and recurrent state.
int citron_begin_prompt(Compute *c) {
    c->decode_cmd = c->cmd;
    VkCommandBufferAllocateInfo ca = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->commands, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    VkResult rc = vkAllocateCommandBuffers(c->device, &ca, &c->prompt_cmd);
    if (rc != VK_SUCCESS) return rc;
    c->cmd = c->prompt_cmd;
    c->recording_mode = 1;
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    rc = vkBeginCommandBuffer(c->cmd, &begin);
    if (rc == VK_SUCCESS && c->profile_mode == 1 && c->timers) vkCmdResetQueryPool(c->cmd, c->timers, 0, MAX_TIMESTAMPS);
    if (rc == VK_SUCCESS) start_segment(c);
    return rc;
}

// Extra reusable schedules share the resident arena (verification widths and
// state copies). Each chain submission selects the same slot in every group.
int citron_begin_extra(Compute *c, unsigned slot) {
    if (slot >= EXTRA_COMMANDS || c->extra[slot]) return VK_ERROR_INITIALIZATION_FAILED;
    if (!c->decode_cmd) c->decode_cmd = c->cmd;
    VkCommandBufferAllocateInfo ca = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->commands, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    VkResult rc = vkAllocateCommandBuffers(c->device, &ca, &c->extra[slot]);
    if (rc != VK_SUCCESS) return rc;
    c->cmd = c->extra[slot];
    c->recording_mode = (int)slot + 2;
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    rc = vkBeginCommandBuffer(c->cmd, &begin);
    if (rc == VK_SUCCESS && c->profile_mode == c->recording_mode && c->timers)
        vkCmdResetQueryPool(c->cmd, c->timers, 0, MAX_TIMESTAMPS);
    if (rc == VK_SUCCESS) start_segment(c);
    return rc;
}

// Time every segment recorded from now on (prompt schedules of integrated GPUs).
int citron_time_segments(Compute *c) {
    if (c->segment_timers || !c->timestamp_ns) return VK_SUCCESS;
    VkQueryPoolCreateInfo qp = {.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = SEGMENT_QUERIES};
    return vkCreateQueryPool(c->device, &qp, NULL, &c->segment_timers);
}

static void start_segment(Compute *c) {
    if (!c->segment_timers || c->recording_mode < 1 || c->segment_queries + 2 > SEGMENT_QUERIES) return;
    uint32_t slot = (uint32_t)c->recording_mode - 1, k = c->more_count[slot];
    uint32_t *queries = realloc(c->segment_query[slot], (k + 1) * sizeof(*queries));
    float *ms = realloc(c->segment_ms[slot], (k + 1) * sizeof(*ms));
    if (queries) c->segment_query[slot] = queries;
    if (ms) c->segment_ms[slot] = ms;
    if (!queries || !ms) return;
    uint32_t q = c->segment_queries;
    c->segment_queries += 2;
    queries[k] = q + 1;   // 0 marks an untimed segment
    ms[k] = 0;
    vkCmdResetQueryPool(c->cmd, c->segment_timers, q, 2);
    vkCmdWriteTimestamp(c->cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, c->segment_timers, q);
    c->open_segment = q + 1;
}

static void end_segment(Compute *c) {
    if (!c->open_segment) return;
    vkCmdWriteTimestamp(c->cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, c->segment_timers, c->open_segment);
    c->open_segment = 0;
}

// The longest last-measured segment of a schedule across these groups, 0 if none.
double citron_longest_segment(Compute *c, int mode) {
    if (mode < 1 || mode >= 2 + EXTRA_COMMANDS || !c->segment_ms[mode-1]) return 0;
    double longest = 0;
    for (uint32_t k = 0; k <= c->more_count[mode-1]; ++k)
        if (c->segment_ms[mode-1][k] > longest) longest = c->segment_ms[mode-1][k];
    return longest;
}

// End the current segment of the schedule being recorded and continue it in a new
// command buffer. Barriers order commands across command buffers and submissions
// on one queue; a full one starts the segment so a split can go anywhere.
int citron_split(Compute *c) {
    if (c->recording_mode < 1) return VK_ERROR_INITIALIZATION_FAILED;
    uint32_t slot = (uint32_t)c->recording_mode - 1;
    end_segment(c);
    VkResult rc = vkEndCommandBuffer(c->cmd);
    if (rc != VK_SUCCESS) return rc;
    VkCommandBuffer *grown = realloc(c->more[slot], (c->more_count[slot] + 1) * sizeof(*grown));
    if (!grown) return VK_ERROR_OUT_OF_HOST_MEMORY;
    c->more[slot] = grown;
    VkCommandBufferAllocateInfo ca = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = c->commands, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    rc = vkAllocateCommandBuffers(c->device, &ca, &grown[c->more_count[slot]]);
    if (rc != VK_SUCCESS) return rc;
    c->cmd = grown[c->more_count[slot]++];
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    rc = vkBeginCommandBuffer(c->cmd, &begin);
    if (rc == VK_SUCCESS) {
        memory_barrier(c->cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT,
                       VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
        start_segment(c);
    }
    return rc;
}

// Segments of a schedule including its first command buffer.
uint32_t citron_segments(Compute *c, int mode) {
    if (mode < 1 || mode >= 2 + EXTRA_COMMANDS) return 1;
    return 1 + c->more_count[mode - 1];
}

// CITRON_DEBUG_JOB_TIMES: wait for every job and record its duration (serializes jobs).
static double segment_duration(Compute *c, uint32_t where) {
    uint32_t mode = where >> 16, k = where & 0xffff;
    if (mode < 1 || !c->segment_ms[mode-1] || k > c->more_count[mode-1]) return 0;
    return c->segment_ms[mode-1][k];
}

static void record_duration(Compute *c, uint32_t where) {
    uint32_t mode = where >> 16, k = where & 0xffff;
    if (mode < 1 || !c->segment_query[mode-1] || k > c->more_count[mode-1] || !c->segment_query[mode-1][k]) return;
    uint64_t ticks[2];
    if (vkGetQueryPoolResults(c->device, c->segment_timers, c->segment_query[mode-1][k] - 1, 2, sizeof(ticks), ticks,
                              sizeof(*ticks), VK_QUERY_RESULT_64_BIT) != VK_SUCCESS || ticks[1] < ticks[0]) return;
    c->segment_ms[mode-1][k] = (float)((ticks[1] - ticks[0]) * (double)c->timestamp_ns / 1e6);
}

static double job_max_ms, job_total_ms;
static uint32_t job_count;
void citron_job_stats(double out[3]) {
    out[0] = job_count; out[1] = job_max_ms; out[2] = job_total_ms;
    job_count = 0; job_max_ms = job_total_ms = 0;
}

// The verifier copies disjoint live/saved state ranges under one dependency.
void citron_local_copies(Compute *c, const VkBufferCopy *copies, uint32_t count) {
    if (!count) return;
    memory_barrier(c->cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT,
                   VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
    vkCmdCopyBuffer(c->cmd, c->local_buffer, c->local_buffer, count, copies);
    memory_barrier(c->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
}

// Submit complete device-side schedules in order, with a single host wait for
// the result. A speculative round can restore, checkpoint and verify here.
// jobs: 0 submits everything as one kernel job; -1 one job per layer group (all
// its segments); n > 0 jobs of at most n command buffers. The kernel's GPU
// timeout (2 s by default on amdgpu) and the compositor's wait for the GPU
// apply per job, so long prompt batches go out as several. Each job is its own
// vkQueueSubmit call (Mesa may merge the VkSubmitInfos of one call).
static int run_sequence(Compute **groups, uint32_t count, const uint32_t *steps, uint32_t n, int jobs) {
    if (!count || !n || n > 3) return VK_ERROR_INITIALIZATION_FAILED;
    uint32_t capacity = 0;
    for (uint32_t s = 0; s < n; ++s) {
        uint32_t length = steps[2*s], mode = steps[2*s+1];
        if (!length || length > count || mode >= 2 + EXTRA_COMMANDS) return VK_ERROR_INITIALIZATION_FAILED;
        for (uint32_t i = 0; i < length; ++i) capacity += citron_segments(groups[i], (int)mode);
    }
    VkCommandBuffer *cmds = malloc(capacity * sizeof(*cmds));
    uint32_t *group_end = malloc(capacity * sizeof(*group_end));
    Compute **owner = malloc(capacity * sizeof(*owner));
    uint32_t *where = malloc(capacity * sizeof(*where));   // (mode << 16) | segment
    if (!cmds || !group_end || !owner || !where) { free(cmds); free(group_end); free(owner); free(where); return VK_ERROR_OUT_OF_HOST_MEMORY; }
    uint32_t total = 0;
    for (uint32_t s = 0; s < n; ++s) {
        uint32_t length = steps[2*s], mode = steps[2*s+1];
        for (uint32_t i = 0; i < length; ++i) {
            Compute *c = groups[i];
            VkCommandBuffer cmd = mode >= 2 ? c->extra[mode-2] :
                                  mode == 1 ? c->prompt_cmd : (c->decode_cmd ? c->decode_cmd : c->cmd);
            if (!cmd) { free(cmds); free(group_end); free(owner); free(where); return VK_ERROR_INITIALIZATION_FAILED; }
            owner[total] = c; where[total] = mode << 16; group_end[total] = 0;
            cmds[total++] = cmd;
            if (mode >= 1)
                for (uint32_t k = 0; k < c->more_count[mode-1]; ++k) {
                    owner[total] = c; where[total] = (mode << 16) | (k + 1); group_end[total] = 0;
                    cmds[total++] = c->more[mode-1][k];
                }
            group_end[total-1] = 1;
        }
    }
    static int timed = -1;
    if (timed < 0) { const char *e = getenv("CITRON_DEBUG_JOB_TIMES"); timed = e && *e && strcmp(e, "0"); }
    VkResult rc = VK_SUCCESS;
    for (uint32_t start = 0; rc == VK_SUCCESS && start < total;) {
        uint32_t end = start + 1;
        if (jobs == 0) end = total;
        else if (jobs < 0) while (end < total && !group_end[end-1]) ++end;
        else {
            // Pack measured segments up to the budget (ms); unmeasured ones go alone.
            double sum = segment_duration(owner[start], where[start]);
            if (sum > 0)
                while (end < total) {
                    double next = segment_duration(owner[end], where[end]);
                    if (next <= 0 || sum + next > jobs) break;
                    sum += next;
                    ++end;
                }
        }
        VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = end - start, .pCommandBuffers = cmds + start};
        struct timespec t0, t1;
        if (timed && jobs) clock_gettime(CLOCK_MONOTONIC, &t0);
        rc = vkQueueSubmit(groups[0]->queue, 1, &submit, VK_NULL_HANDLE);
        if (timed && jobs && rc == VK_SUCCESS) {
            rc = vkQueueWaitIdle(groups[0]->queue);
            clock_gettime(CLOCK_MONOTONIC, &t1);
            double ms = (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6;
            job_total_ms += ms; ++job_count;
            if (ms > job_max_ms) job_max_ms = ms;
            if (ms > 100) fprintf(stderr, "citron: long GPU job %.1f ms: mode %u, command buffers %u-%u of %u (call %u)\n",
                                  ms, steps[2*n-1], start, end-1, total, job_count);
        }
        start = end;
    }
    // Wait even after a failed submit: earlier jobs may still be running.
    VkResult idle = vkQueueWaitIdle(groups[0]->queue);
    if (rc == VK_SUCCESS && idle == VK_SUCCESS)
        for (uint32_t i = 0; i < total; ++i) record_duration(owner[i], where[i]);
    free(cmds); free(group_end); free(owner); free(where);
    return rc == VK_SUCCESS ? idle : rc;
}

int citron_run_chain(Compute **groups, uint32_t count, int mode, int separate) {
    uint32_t step[] = {count,(uint32_t)mode};
    return run_sequence(groups,count,step,1,separate);
}

// Feature injection writes committed K/V. Queue it immediately before the
// forecast, so the CPU only waits for the completed candidate lattice.
int citron_run_draft(Compute *c, uint32_t inject_mode) {
    if (inject_mode!=2 && inject_mode!=3) return VK_ERROR_INITIALIZATION_FAILED;
    uint32_t steps[]={1,inject_mode,1,0};
    return run_sequence(&c,1,steps,2,0);
}

// Prefix restoration is optional and belongs to the next target read. The
// selected experts themselves are discovered entirely inside the FFN shaders.
int citron_run_target(Compute **groups, uint32_t count, int head, uint32_t mode, int restore, int checkpoint, int separate) {
    if (count < 2 || restore < -1 || (restore > 13 && restore != 24)) return VK_ERROR_INITIALIZATION_FAILED;
    uint32_t steps[6], n = 0, trunk = count-1;
    if (restore >= 0) { steps[2*n] = trunk; steps[2*n+1] = (uint32_t)restore; ++n; }
    if (checkpoint) { steps[2*n] = trunk; steps[2*n+1] = 5; ++n; }
    steps[2*n] = head ? count : trunk;
    steps[2*n+1] = mode;
    return run_sequence(groups,count,steps,n+1,separate);
}
