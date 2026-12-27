// Optional offscreen SwiftShader adapter for macOS SAPIEN. Its macOS build
// always requests the MoltenVK portability subset. SwiftShader implements
// standard Vulkan, so consume that request here for this renderer only.
#include <dlfcn.h>
#include <string.h>
#include <vulkan/vulkan_core.h>

static void *library;
static PFN_vkGetInstanceProcAddr lookup;
static PFN_vkCreateDevice create;
static PFN_vkEnumerateDeviceExtensionProperties enumerate;
static const char subset[] = "VK_KHR_portability_subset";

__attribute__((constructor)) static void setup(void) {
    library = dlopen("/Applications/Google Chrome.app/Contents/Frameworks/"
                     "Google Chrome Framework.framework/Versions/Current/"
                     "Libraries/libvk_swiftshader.dylib", RTLD_LOCAL | RTLD_NOW);
    if (library)
        lookup = dlsym(library, "vk_icdGetInstanceProcAddr");
}

VkResult vk_icdNegotiateLoaderICDInterfaceVersion(uint32_t *version) {
    if (!lookup)
        return VK_ERROR_INCOMPATIBLE_DRIVER;
    VkResult (*negotiate)(uint32_t *) =
        dlsym(library, "vk_icdNegotiateLoaderICDInterfaceVersion");
    return negotiate ? negotiate(version) : VK_ERROR_INCOMPATIBLE_DRIVER;
}

static VkResult device(VkPhysicalDevice gpu, const VkDeviceCreateInfo *in,
                       const VkAllocationCallbacks *allocator, VkDevice *out) {
    VkDeviceCreateInfo info = *in;
    const char *names[in->enabledExtensionCount + 1];
    info.enabledExtensionCount = 0;
    for (uint32_t i = 0; i < in->enabledExtensionCount; i++) {
        const char *name = in->ppEnabledExtensionNames[i];
        if (strcmp(name, subset))
            names[info.enabledExtensionCount++] = name;
    }
    info.ppEnabledExtensionNames = names;
    return create(gpu, &info, allocator, out);
}

static VkResult extensions(VkPhysicalDevice gpu, const char *layer,
                           uint32_t *count, VkExtensionProperties *props) {
    uint32_t capacity = props ? *count : 0;
    VkResult result = enumerate(gpu, layer, count, props);
    if (result != VK_SUCCESS || layer)
        return result;
    if (props) {
        if (capacity <= *count)
            return VK_INCOMPLETE;
        props[*count] = (VkExtensionProperties){"VK_KHR_portability_subset", 1};
    }
    (*count)++;
    return result;
}

PFN_vkVoidFunction vk_icdGetInstanceProcAddr(VkInstance instance, const char *name) {
    PFN_vkVoidFunction fn = lookup ? lookup(instance, name) : NULL;
    if (fn && !strcmp(name, "vkEnumerateDeviceExtensionProperties")) {
        enumerate = (PFN_vkEnumerateDeviceExtensionProperties)fn;
        return (PFN_vkVoidFunction)extensions;
    }
    if (fn && !strcmp(name, "vkCreateDevice")) {
        create = (PFN_vkCreateDevice)fn;
        return (PFN_vkVoidFunction)device;
    }
    return fn;
}
