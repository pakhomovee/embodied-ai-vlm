#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

typedef void (*VkFunction)(void);
typedef VkFunction (*GetProc)(void *, const char *);
typedef struct {
    int32_t type;
    const void *next;
    uint32_t flags;
    uint32_t queue_count;
    const void *queues;
    uint32_t layer_count;
    const char *const *layers;
    uint32_t extension_count;
    const char *const *extensions;
    const void *features;
} DeviceCreateInfo;

typedef int32_t (*CreateDevice)(void *, const DeviceCreateInfo *, const void *, void **);
static CreateDevice create_device;

static int32_t create_software_device(void *physical, const DeviceCreateInfo *info,
                                      const void *allocator, void **device) {
    DeviceCreateInfo copy = *info;
    const char **extensions = calloc(info->extension_count, sizeof(*extensions));
    copy.extension_count = 0;
    copy.extensions = extensions;
    for (uint32_t i = 0; i < info->extension_count; i++) {
        if (strcmp(info->extensions[i], "VK_KHR_portability_subset") != 0)
            extensions[copy.extension_count++] = info->extensions[i];
    }
    fprintf(stderr, "SwiftShader forwarding %u device extensions\n", copy.extension_count);
    int32_t result = create_device(physical, &copy, allocator, device);
    free(extensions);
    return result;
}


typedef struct { char name[256]; uint32_t version; } Extension;
typedef int32_t (*EnumerateExtensions)(void *, const char *, uint32_t *, Extension *);
static EnumerateExtensions enumerate_extensions;
static void *get_driver(void) {
    static void *driver;
    if (!driver) driver = dlopen(getenv("FINAL_SWIFTSHADER_DRIVER"), RTLD_NOW | RTLD_LOCAL);
    return driver;
}

static int32_t list_extensions(void *physical, const char *layer, uint32_t *count, Extension *properties) {
    if (layer) return enumerate_extensions(physical, layer, count, properties);
    if (!properties) {
        int32_t result = enumerate_extensions(physical, NULL, count, NULL);
        if (result == 0) (*count)++;
        return result;
    }
    uint32_t capacity = *count;
    int32_t result = enumerate_extensions(physical, NULL, count, properties);
    if (result != 0) return result;
    if (*count == capacity) return 5;
    strcpy(properties[*count].name, "VK_KHR_portability_subset");
    properties[(*count)++].version = 1;
    return 0;
}

VkFunction vk_icdGetInstanceProcAddr(void *instance, const char *name) {
    GetProc get_proc = (GetProc)dlsym(get_driver(), "vk_icdGetInstanceProcAddr");
    VkFunction function = get_proc(instance, name);
    if (function && strcmp(name, "vkEnumerateDeviceExtensionProperties") == 0) {
        enumerate_extensions = (EnumerateExtensions)function;
        return (VkFunction)list_extensions;
    }
    if (function && strcmp(name, "vkCreateDevice") == 0) {
        create_device = (CreateDevice)function;
        return (VkFunction)create_software_device;
    }
    return function;
}

VkFunction vk_icdGetPhysicalDeviceProcAddr(void *instance, const char *name) {
    GetProc get_proc = (GetProc)dlsym(get_driver(), "vk_icdGetPhysicalDeviceProcAddr");
    return get_proc(instance, name);
}

int32_t vk_icdNegotiateLoaderICDInterfaceVersion(uint32_t *version) {
    int32_t (*negotiate)(uint32_t *) =
        (int32_t (*)(uint32_t *))dlsym(get_driver(), "vk_icdNegotiateLoaderICDInterfaceVersion");
    return negotiate(version);
}
