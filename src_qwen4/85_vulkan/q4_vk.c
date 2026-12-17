/* SPDX-License-Identifier: Apache-2.0 */
/* Optional whole-prefill Vulkan backend for Qwen4. */
#include "q4.h"
#include "q4_vk.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#ifdef Q4_ENABLE_VK

#include <vulkan/vulkan.h>
#include "gemm_spv.h"
#include "gemm_q4k_spv.h"
#include "gemm_q5k_spv.h"
#include "gemm_q6k_spv.h"
#include "gemm_101_spv.h"
#include "gemm_q8_spv.h"
#include "gemm_bf16_spv.h"
#include "gemm_f32_spv.h"
#include "gemm_i8_101_spv.h"
#include "gemm_i8_q8_spv.h"
#include "gemm_i8_q4k_spv.h"
#include "gemm_i8_q5k_spv.h"
#include "gemm_i8_q6k_spv.h"
#include "act_pack_spv.h"
#include "embed_spv.h"
#include "rmsnorm_spv.h"
#include "hc_act_spv.h"
#include "hc_gate_spv.h"
#include "hc_combine_spv.h"
#include "silu_mul_spv.h"
#include "moe_sh_gate_spv.h"
#include "gdn_conv_spv.h"
#include "gdn_qknorm_spv.h"
#include "gdn_recur_spv.h"
#include "sa_prep_spv.h"
#include "sa_pool_spv.h"
#include "sa_index_spv.h"
#include "sa_attend_spv.h"
#include "moe_router_spv.h"
#include "moe_clear_spv.h"
#include "moe_count_spv.h"
#include "moe_prefix_spv.h"
#include "moe_scatter_spv.h"
#include "moe_gather_spv.h"
#include "moe_combine_spv.h"
#include "ple_select_spv.h"
#include "ple_decode_spv.h"
#include "ple_post_spv.h"
#include "ple_conv_spv.h"
#include "ple_hist_spv.h"

#define VK_NBUF 16
#define VK_PLE_CHUNK_ROWS (32u * 1024u * 1024u)
#define VK_PLE_CHUNKS 5

enum {
    P_GEMM, P_GEMM_Q4K, P_GEMM_Q5K, P_GEMM_Q6K, P_GEMM_101,
    P_GEMM_Q8, P_GEMM_BF16, P_GEMM_F32,
    P_GEMM_I8_101, P_GEMM_I8_Q8, P_GEMM_I8_Q4K, P_GEMM_I8_Q5K, P_GEMM_I8_Q6K,
    P_ACT_PACK, P_EMBED, P_RMSNORM, P_HC_ACT, P_HC_GATE, P_HC_COMBINE,
    P_SILU_MUL, P_MOE_SH_GATE, P_GDN_CONV, P_GDN_QKNORM, P_GDN_RECUR,
    P_SA_PREP, P_SA_POOL, P_SA_INDEX, P_SA_ATTEND, P_MOE_ROUTER,
    P_MOE_CLEAR, P_MOE_COUNT, P_MOE_PREFIX, P_MOE_SCATTER, P_MOE_GATHER,
    P_MOE_COMBINE, P_PLE_SELECT, P_PLE_DECODE, P_PLE_POST, P_PLE_CONV, P_PLE_HIST,
    P_COUNT
};

typedef struct {
    VkBuffer buf;
    VkDeviceSize off;
    VkDeviceSize range;
} Q4Bind;

typedef struct { uint32_t a[24]; } Q4PC;

typedef struct {
    const void *ptr;
    size_t bytes;
    size_t off;
} Q4CEnt;

typedef struct {
    const void *ptr;
    size_t bytes;
    VkBuffer buf;
    uint32_t off;
    VkDeviceSize range;
} Q4Bound;

typedef struct {
    VkBuffer buf;
    VkDeviceMemory mem;
} Q4Region;

struct q4_vk {
    const q4_model *m;
    int ctx, max_batch;

    VkInstance inst;
    VkPhysicalDevice phys;
    VkDevice dev;
    VkQueue queue;
    uint32_t qfam;
    VkPhysicalDeviceMemoryProperties mp;
    VkDeviceSize import_align;
    VkDeviceSize max_sb_range;
    PFN_vkGetMemoryHostPointerPropertiesEXT get_host_props;
    char devname[256];
    int use_i8;

    VkCommandPool cpool;
    VkCommandBuffer cmd;
    VkFence fence;
    VkDescriptorSetLayout dsl;
    VkDescriptorPool dpool;
    VkPipelineLayout pl;
    VkPipeline pipe[P_COUNT];

    VkBuffer arena;
    VkDeviceMemory arena_mem;
    unsigned char *amap;
    size_t arena_size;

    VkBuffer stg_buf;
    VkDeviceMemory stg_mem;
    unsigned char *stg_map;
    size_t stg_cap, stg_off;

    Q4CEnt *consts;
    int nconsts, capconsts;

    Q4Region *regions;
    int nreg, capreg;
    Q4Bound *bounds;
    int nbound, capbound;

    size_t off_res, off_xn, off_inject, off_xn_hc, off_hc_lo, off_hc_gate;
    size_t off_ple_emb, off_ple_k, off_ple_v, off_ple_n, off_ple_g, off_ple_hist;
    size_t off_gqk, off_gv, off_gz, off_ga, off_gb, off_gout, off_proj;
    size_t off_so, off_sqg, off_sk, off_sv, off_sidx_q, off_sidx_k;
    size_t off_moe_out, off_router, off_sh_gate, off_sh_up;
    size_t off_top_e, off_top_w, off_counts, off_offsets, off_cursor;
    size_t off_ass_tok, off_ass_w, off_slot_pos;
    size_t off_exp_x, off_exp_g, off_exp_u, off_exp_d;
    size_t off_selblk, off_heap_s, off_heap_i, off_ple_rows;
    size_t off_logits, off_hist, off_invfreq, off_ple_meta;
    size_t off_xq, off_xsc, off_xfs;
    int max_cols;
    int act_valid;
    size_t act_xbase;
    uint32_t act_xoff, act_xstride, act_cols;
    int act_ntok;
    size_t *off_gdn_s, *off_gdn_conv;
    size_t *off_sa_k, *off_sa_v, *off_sa_idxk, *off_sa_pool, *off_sa_ok;
};

static void pcu(Q4PC *p, int i, uint32_t v) { p->a[i] = v; }
static void pcf(Q4PC *p, int i, float f) { memcpy(&p->a[i], &f, 4); }

static size_t aoff(size_t *total, size_t bytes)
{
    size_t off = (*total + 255u) & ~(size_t)255u;
    if (bytes == 0) bytes = 4;
    *total = off + bytes;
    return off;
}

static uint32_t pick_mem_type(const VkPhysicalDeviceMemoryProperties *mp,
                              uint32_t allowed)
{
    static const VkMemoryPropertyFlags first =
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
        VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    static const VkMemoryPropertyFlags second =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
        VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    for (int pass = 0; pass < 2; pass++) {
        VkMemoryPropertyFlags want = pass == 0 ? first : second;
        for (uint32_t i = 0; i < mp->memoryTypeCount; i++) {
            if (!(allowed & (1u << i))) continue;
            if ((mp->memoryTypes[i].propertyFlags & want) == want) return i;
        }
    }
    return UINT32_MAX;
}

static int ext_supported(VkPhysicalDevice phys, const char *name)
{
    uint32_t n = 0;
    if (vkEnumerateDeviceExtensionProperties(phys, NULL, &n, NULL) != VK_SUCCESS)
        return 0;
    VkExtensionProperties *e = calloc(n, sizeof(*e));
    if (!e) return 0;
    int found = 0;
    if (vkEnumerateDeviceExtensionProperties(phys, NULL, &n, e) == VK_SUCCESS)
        for (uint32_t i = 0; i < n; i++)
            if (!strcmp(e[i].extensionName, name)) { found = 1; break; }
    free(e);
    return found;
}

static int vk_open(q4_vk *v, char *err, size_t errlen)
{
    VkApplicationInfo app;
    memset(&app, 0, sizeof app);
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "qwen4 prefill";
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici;
    memset(&ici, 0, sizeof ici);
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    if (vkCreateInstance(&ici, NULL, &v->inst) != VK_SUCCESS) {
        snprintf(err, errlen, "vkCreateInstance failed");
        return -1;
    }
    uint32_t np = 0;
    if (vkEnumeratePhysicalDevices(v->inst, &np, NULL) != VK_SUCCESS || !np) {
        snprintf(err, errlen, "no Vulkan physical device");
        return -1;
    }
    VkPhysicalDevice *pd = calloc(np, sizeof(*pd));
    if (!pd) return -1;
    if (vkEnumeratePhysicalDevices(v->inst, &np, pd) != VK_SUCCESS) np = 0;
    int want_i8 = 1;
    { const char *e = getenv("QW4_VK_INT8"); if (e && e[0] == '0') want_i8 = 0; }
    int found = 0;
    for (uint32_t i = 0; i < np && !found; i++) {
        if (!ext_supported(pd[i], VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME))
            continue;
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(pd[i], &props);
        VkPhysicalDeviceFeatures pfeat;
        vkGetPhysicalDeviceFeatures(pd[i], &pfeat);
        if (!pfeat.shaderInt64) continue;
        VkPhysicalDeviceMemoryProperties mp;
        vkGetPhysicalDeviceMemoryProperties(pd[i], &mp);
        if (pick_mem_type(&mp, UINT32_MAX) == UINT32_MAX) continue;
        VkPhysicalDeviceExternalMemoryHostPropertiesEXT hp;
        memset(&hp, 0, sizeof hp);
        hp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT;
        VkPhysicalDeviceProperties2 p2;
        memset(&p2, 0, sizeof p2);
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &hp;
        vkGetPhysicalDeviceProperties2(pd[i], &p2);
        if (!hp.minImportedHostPointerAlignment) continue;
        uint32_t nq = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(pd[i], &nq, NULL);
        VkQueueFamilyProperties *qf = calloc(nq, sizeof(*qf));
        if (!qf) continue;
        vkGetPhysicalDeviceQueueFamilyProperties(pd[i], &nq, qf);
        uint32_t qfam = UINT32_MAX;
        for (uint32_t q = 0; q < nq; q++)
            if (qf[q].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfam = q; break; }
        free(qf);
        if (qfam == UINT32_MAX) continue;
        int have_i8 = 0;
        if (want_i8 && ext_supported(pd[i], VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME)) {
            VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR idf;
            memset(&idf, 0, sizeof idf);
            idf.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES_KHR;
            VkPhysicalDeviceFeatures2 f2;
            memset(&f2, 0, sizeof f2);
            f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
            f2.pNext = &idf;
            vkGetPhysicalDeviceFeatures2(pd[i], &f2);
            VkPhysicalDeviceShaderIntegerDotProductPropertiesKHR idp;
            memset(&idp, 0, sizeof idp);
            idp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES_KHR;
            VkPhysicalDeviceProperties2 p2i;
            memset(&p2i, 0, sizeof p2i);
            p2i.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            p2i.pNext = &idp;
            vkGetPhysicalDeviceProperties2(pd[i], &p2i);
            if (idf.shaderIntegerDotProduct &&
                idp.integerDotProduct4x8BitPackedSignedAccelerated)
                have_i8 = 1;
        }
        const char *exts[2];
        uint32_t next_ext = 0;
        exts[next_ext++] = VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME;
        if (have_i8) exts[next_ext++] = VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME;
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci;
        memset(&qci, 0, sizeof qci);
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = qfam;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkPhysicalDeviceFeatures feat;
        memset(&feat, 0, sizeof feat);
        feat.shaderInt64 = VK_TRUE;
        VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR idf2;
        memset(&idf2, 0, sizeof idf2);
        idf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES_KHR;
        idf2.shaderIntegerDotProduct = VK_TRUE;
        VkPhysicalDeviceFeatures2 feat2;
        memset(&feat2, 0, sizeof feat2);
        feat2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        feat2.features = feat;
        VkDeviceCreateInfo dci;
        memset(&dci, 0, sizeof dci);
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = next_ext;
        dci.ppEnabledExtensionNames = exts;
        if (have_i8) {
            feat2.pNext = &idf2;
            dci.pNext = &feat2;
        } else {
            dci.pEnabledFeatures = &feat;
        }
        if (vkCreateDevice(pd[i], &dci, NULL, &v->dev) != VK_SUCCESS) continue;
        v->get_host_props = (PFN_vkGetMemoryHostPointerPropertiesEXT)
            vkGetDeviceProcAddr(v->dev, "vkGetMemoryHostPointerPropertiesEXT");
        if (!v->get_host_props) {
            vkDestroyDevice(v->dev, NULL);
            v->dev = VK_NULL_HANDLE;
            continue;
        }
        v->phys = pd[i];
        v->qfam = qfam;
        v->mp = mp;
        v->import_align = hp.minImportedHostPointerAlignment;
        v->max_sb_range = props.limits.maxStorageBufferRange;
        v->use_i8 = have_i8;
        snprintf(v->devname, sizeof(v->devname), "%s", props.deviceName);
        vkGetDeviceQueue(v->dev, qfam, 0, &v->queue);
        found = 1;
    }
    free(pd);
    if (!found) {
        snprintf(err, errlen, "no Vulkan device with host import, compute and int64");
        return -1;
    }
    return 0;
}

static int make_mapped(q4_vk *v, VkDeviceSize bytes, VkBuffer *buf,
                       VkDeviceMemory *mem, void **map)
{
    VkBufferCreateInfo bi;
    memset(&bi, 0, sizeof bi);
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = bytes;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(v->dev, &bi, NULL, buf) != VK_SUCCESS) return -1;
    VkMemoryRequirements rq;
    vkGetBufferMemoryRequirements(v->dev, *buf, &rq);
    VkMemoryAllocateInfo ai;
    memset(&ai, 0, sizeof ai);
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = rq.size;
    ai.memoryTypeIndex = pick_mem_type(&v->mp, rq.memoryTypeBits);
    if (ai.memoryTypeIndex == UINT32_MAX ||
        vkAllocateMemory(v->dev, &ai, NULL, mem) != VK_SUCCESS) return -1;
    if (vkBindBufferMemory(v->dev, *buf, *mem, 0) != VK_SUCCESS) return -1;
    if (vkMapMemory(v->dev, *mem, 0, VK_WHOLE_SIZE, 0, map) != VK_SUCCESS)
        return -1;
    return 0;
}

static int make_pipeline(q4_vk *v, const uint32_t *code, size_t len,
                         VkPipeline *out)
{
    VkShaderModuleCreateInfo smi;
    memset(&smi, 0, sizeof smi);
    smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smi.codeSize = len;
    smi.pCode = code;
    VkShaderModule mod;
    if (vkCreateShaderModule(v->dev, &smi, NULL, &mod) != VK_SUCCESS) return -1;
    VkComputePipelineCreateInfo cpi;
    memset(&cpi, 0, sizeof cpi);
    cpi.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = mod;
    cpi.stage.pName = "main";
    cpi.layout = v->pl;
    VkResult r = vkCreateComputePipelines(v->dev, VK_NULL_HANDLE, 1, &cpi, NULL, out);
    vkDestroyShaderModule(v->dev, mod, NULL);
    return r == VK_SUCCESS ? 0 : -1;
}

static int vk_setup(q4_vk *v, char *err, size_t errlen)
{
    VkCommandPoolCreateInfo pci;
    memset(&pci, 0, sizeof pci);
    pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = v->qfam;
    if (vkCreateCommandPool(v->dev, &pci, NULL, &v->cpool) != VK_SUCCESS) {
        snprintf(err, errlen, "command pool failed"); return -1;
    }
    VkCommandBufferAllocateInfo cbi;
    memset(&cbi, 0, sizeof cbi);
    cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbi.commandPool = v->cpool;
    cbi.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbi.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(v->dev, &cbi, &v->cmd) != VK_SUCCESS) {
        snprintf(err, errlen, "command buffer failed"); return -1;
    }
    VkFenceCreateInfo fci;
    memset(&fci, 0, sizeof fci);
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vkCreateFence(v->dev, &fci, NULL, &v->fence) != VK_SUCCESS) {
        snprintf(err, errlen, "fence failed"); return -1;
    }
    VkDescriptorSetLayoutBinding b[VK_NBUF];
    memset(b, 0, sizeof b);
    for (int i = 0; i < VK_NBUF; i++) {
        b[i].binding = (uint32_t)i;
        b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b[i].descriptorCount = 1;
        b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dli;
    memset(&dli, 0, sizeof dli);
    dli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dli.bindingCount = VK_NBUF;
    dli.pBindings = b;
    if (vkCreateDescriptorSetLayout(v->dev, &dli, NULL, &v->dsl) != VK_SUCCESS) {
        snprintf(err, errlen, "descriptor layout failed"); return -1;
    }
    VkPushConstantRange pcr;
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = sizeof(Q4PC);
    VkPipelineLayoutCreateInfo pli;
    memset(&pli, 0, sizeof pli);
    pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &v->dsl;
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pcr;
    if (vkCreatePipelineLayout(v->dev, &pli, NULL, &v->pl) != VK_SUCCESS) {
        snprintf(err, errlen, "pipeline layout failed"); return -1;
    }
    const int maxsets = 4096;
    VkDescriptorPoolSize psz;
    psz.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    psz.descriptorCount = maxsets * VK_NBUF;
    VkDescriptorPoolCreateInfo dpi;
    memset(&dpi, 0, sizeof dpi);
    dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpi.maxSets = maxsets;
    dpi.poolSizeCount = 1;
    dpi.pPoolSizes = &psz;
    if (vkCreateDescriptorPool(v->dev, &dpi, NULL, &v->dpool) != VK_SUCCESS) {
        snprintf(err, errlen, "descriptor pool failed"); return -1;
    }
    struct { const uint32_t *c; size_t n; } sh[P_COUNT];
    memset(sh, 0, sizeof sh);
    sh[P_GEMM] = (typeof(sh[0])){ q4vk_gemm_spv, q4vk_gemm_spv_len };
    sh[P_GEMM_Q4K] = (typeof(sh[0])){ q4vk_gemm_q4k_spv, q4vk_gemm_q4k_spv_len };
    sh[P_GEMM_Q5K] = (typeof(sh[0])){ q4vk_gemm_q5k_spv, q4vk_gemm_q5k_spv_len };
    sh[P_GEMM_Q6K] = (typeof(sh[0])){ q4vk_gemm_q6k_spv, q4vk_gemm_q6k_spv_len };
    sh[P_GEMM_101] = (typeof(sh[0])){ q4vk_gemm_101_spv, q4vk_gemm_101_spv_len };
    sh[P_GEMM_Q8] = (typeof(sh[0])){ q4vk_gemm_q8_spv, q4vk_gemm_q8_spv_len };
    sh[P_GEMM_BF16] = (typeof(sh[0])){ q4vk_gemm_bf16_spv, q4vk_gemm_bf16_spv_len };
    sh[P_GEMM_F32] = (typeof(sh[0])){ q4vk_gemm_f32_spv, q4vk_gemm_f32_spv_len };
    if (v->use_i8) {
        sh[P_GEMM_I8_101] = (typeof(sh[0])){ q4vk_gemm_i8_101_spv, q4vk_gemm_i8_101_spv_len };
        sh[P_GEMM_I8_Q8] = (typeof(sh[0])){ q4vk_gemm_i8_q8_spv, q4vk_gemm_i8_q8_spv_len };
        sh[P_GEMM_I8_Q4K] = (typeof(sh[0])){ q4vk_gemm_i8_q4k_spv, q4vk_gemm_i8_q4k_spv_len };
        sh[P_GEMM_I8_Q5K] = (typeof(sh[0])){ q4vk_gemm_i8_q5k_spv, q4vk_gemm_i8_q5k_spv_len };
        sh[P_GEMM_I8_Q6K] = (typeof(sh[0])){ q4vk_gemm_i8_q6k_spv, q4vk_gemm_i8_q6k_spv_len };
        sh[P_ACT_PACK] = (typeof(sh[0])){ q4vk_act_pack_spv, q4vk_act_pack_spv_len };
    }
    sh[P_EMBED] = (typeof(sh[0])){ q4vk_embed_spv, q4vk_embed_spv_len };
    sh[P_RMSNORM] = (typeof(sh[0])){ q4vk_rmsnorm_spv, q4vk_rmsnorm_spv_len };
    sh[P_HC_ACT] = (typeof(sh[0])){ q4vk_hc_act_spv, q4vk_hc_act_spv_len };
    sh[P_HC_GATE] = (typeof(sh[0])){ q4vk_hc_gate_spv, q4vk_hc_gate_spv_len };
    sh[P_HC_COMBINE] = (typeof(sh[0])){ q4vk_hc_combine_spv, q4vk_hc_combine_spv_len };
    sh[P_SILU_MUL] = (typeof(sh[0])){ q4vk_silu_mul_spv, q4vk_silu_mul_spv_len };
    sh[P_MOE_SH_GATE] = (typeof(sh[0])){ q4vk_moe_sh_gate_spv, q4vk_moe_sh_gate_spv_len };
    sh[P_GDN_CONV] = (typeof(sh[0])){ q4vk_gdn_conv_spv, q4vk_gdn_conv_spv_len };
    sh[P_GDN_QKNORM] = (typeof(sh[0])){ q4vk_gdn_qknorm_spv, q4vk_gdn_qknorm_spv_len };
    sh[P_GDN_RECUR] = (typeof(sh[0])){ q4vk_gdn_recur_spv, q4vk_gdn_recur_spv_len };
    sh[P_SA_PREP] = (typeof(sh[0])){ q4vk_sa_prep_spv, q4vk_sa_prep_spv_len };
    sh[P_SA_POOL] = (typeof(sh[0])){ q4vk_sa_pool_spv, q4vk_sa_pool_spv_len };
    sh[P_SA_INDEX] = (typeof(sh[0])){ q4vk_sa_index_spv, q4vk_sa_index_spv_len };
    sh[P_SA_ATTEND] = (typeof(sh[0])){ q4vk_sa_attend_spv, q4vk_sa_attend_spv_len };
    sh[P_MOE_ROUTER] = (typeof(sh[0])){ q4vk_moe_router_spv, q4vk_moe_router_spv_len };
    sh[P_MOE_CLEAR] = (typeof(sh[0])){ q4vk_moe_clear_spv, q4vk_moe_clear_spv_len };
    sh[P_MOE_COUNT] = (typeof(sh[0])){ q4vk_moe_count_spv, q4vk_moe_count_spv_len };
    sh[P_MOE_PREFIX] = (typeof(sh[0])){ q4vk_moe_prefix_spv, q4vk_moe_prefix_spv_len };
    sh[P_MOE_SCATTER] = (typeof(sh[0])){ q4vk_moe_scatter_spv, q4vk_moe_scatter_spv_len };
    sh[P_MOE_GATHER] = (typeof(sh[0])){ q4vk_moe_gather_spv, q4vk_moe_gather_spv_len };
    sh[P_MOE_COMBINE] = (typeof(sh[0])){ q4vk_moe_combine_spv, q4vk_moe_combine_spv_len };
    sh[P_PLE_SELECT] = (typeof(sh[0])){ q4vk_ple_select_spv, q4vk_ple_select_spv_len };
    sh[P_PLE_DECODE] = (typeof(sh[0])){ q4vk_ple_decode_spv, q4vk_ple_decode_spv_len };
    sh[P_PLE_POST] = (typeof(sh[0])){ q4vk_ple_post_spv, q4vk_ple_post_spv_len };
    sh[P_PLE_CONV] = (typeof(sh[0])){ q4vk_ple_conv_spv, q4vk_ple_conv_spv_len };
    sh[P_PLE_HIST] = (typeof(sh[0])){ q4vk_ple_hist_spv, q4vk_ple_hist_spv_len };
    for (int i = 0; i < P_COUNT; i++) {
        if (!sh[i].c) continue;
        if (make_pipeline(v, sh[i].c, sh[i].n, &v->pipe[i]) != 0) {
            snprintf(err, errlen, "pipeline %d failed", i); return -1;
        }
    }
    return 0;
}

static int map_contains(const q4_vk *v, const void *ptr)
{
    const unsigned char *p = ptr;
    for (int i = 0; i < v->m->n_maps; i++) {
        const unsigned char *b = v->m->maps[i];
        if (p >= b && p < b + v->m->map_sizes[i]) return 1;
    }
    return 0;
}

static int find_const(const q4_vk *v, const void *ptr)
{
    for (int i = 0; i < v->nconsts; i++)
        if (v->consts[i].ptr == ptr) return i;
    return -1;
}

static int add_const(q4_vk *v, size_t *total, const void *ptr, size_t bytes)
{
    if (!ptr || !bytes) return 0;
    for (int i = 0; i < v->nconsts; i++)
        if (v->consts[i].ptr == ptr) return 0;
    if (v->nconsts == v->capconsts) {
        int cap = v->capconsts ? v->capconsts * 2 : 64;
        Q4CEnt *n = realloc(v->consts, (size_t)cap * sizeof(*n));
        if (!n) return -1;
        v->consts = n;
        v->capconsts = cap;
    }
    Q4CEnt *e = &v->consts[v->nconsts++];
    e->ptr = ptr;
    e->bytes = bytes;
    e->off = aoff(total, bytes);
    return 0;
}

static void add_vec(q4_vk *v, size_t *total, const void *ptr, size_t floats)
{
    if (ptr) add_const(v, total, ptr, floats * sizeof(float));
}

static void collect_mat(q4_vk *v, size_t *total, const q4_mat *m)
{
    if (!m || !m->p || map_contains(v, m->p)) return;
    uint64_t rb = q4_row_bytes(m->type, m->cols);
    if (!rb) return;
    add_const(v, total, m->p, (size_t)m->rows * (size_t)rb);
}

static Q4Bind bind_arena(const q4_vk *v, size_t off)
{
    Q4Bind b;
    b.buf = v->arena;
    b.off = (VkDeviceSize)off;
    size_t rem = v->arena_size > off ? v->arena_size - off : 0;
    if ((VkDeviceSize)rem > v->max_sb_range) rem = (size_t)v->max_sb_range;
    b.range = (VkDeviceSize)rem;
    return b;
}

static Q4Bind bind_dummy(const q4_vk *v)
{
    Q4Bind b = bind_arena(v, 0);
    b.range = v->arena_size < v->max_sb_range
            ? (VkDeviceSize)v->arena_size : v->max_sb_range;
    return b;
}

static int bind_const_ptr(const q4_vk *v, const void *ptr, Q4Bind *b, int *ok)
{
    int i = ptr ? find_const(v, ptr) : -1;
    if (i < 0) { *b = bind_dummy(v); *ok = 0; return 0; }
    *b = bind_arena(v, v->consts[i].off);
    *ok = 1;
    return 0;
}

static Q4Bind bind_stg(const q4_vk *v, size_t off, size_t bytes)
{
    Q4Bind b;
    b.buf = v->stg_buf;
    b.off = (VkDeviceSize)off;
    b.range = (VkDeviceSize)(bytes ? bytes : 1);
    return b;
}

static int bind_weight(q4_vk *v, const q4_mat *m, Q4Bind *b, uint32_t *woff)
{
    size_t bytes = (size_t)m->rows * (size_t)q4_row_bytes(m->type, m->cols);
    int ci = find_const(v, m->p);
    if (ci >= 0) {
        *b = bind_arena(v, v->consts[ci].off);
        *woff = 0;
        return 0;
    }
    for (int i = 0; i < v->nbound; i++) {
        if (v->bounds[i].ptr == m->p && v->bounds[i].bytes == bytes) {
            b->buf = v->bounds[i].buf;
            b->off = v->bounds[i].off;
            b->range = v->bounds[i].range;
            *woff = 0;
            return 0;
        }
    }
    size_t off = (v->stg_off + 255u) & ~(size_t)255u;
    if (off + bytes > v->stg_cap) {
        fprintf(stderr, "vk: staging overflow need=%zu cap=%zu\n", off + bytes, v->stg_cap);
        return -1;
    }
    memcpy(v->stg_map + off, m->p, bytes);
    if (v->nbound == v->capbound) {
        int cap = v->capbound ? v->capbound * 2 : 64;
        Q4Bound *nb = realloc(v->bounds, (size_t)cap * sizeof(*nb));
        if (!nb) return -1;
        v->bounds = nb;
        v->capbound = cap;
    }
    Q4Bound *e = &v->bounds[v->nbound++];
    e->ptr = m->p; e->bytes = bytes; e->buf = v->stg_buf;
    e->off = off; e->range = (VkDeviceSize)bytes;
    b->buf = v->stg_buf; b->off = (VkDeviceSize)off; b->range = (VkDeviceSize)bytes;
    *woff = 0;
    v->stg_off = off + bytes;
    return 0;
}

static void layer_cleanup(q4_vk *v)
{
    for (int i = 0; i < v->nreg; i++) {
        vkDestroyBuffer(v->dev, v->regions[i].buf, NULL);
        vkFreeMemory(v->dev, v->regions[i].mem, NULL);
    }
    v->nreg = 0;
    v->nbound = 0;
    v->stg_off = 0;
}

static int cmd_begin(q4_vk *v)
{
    if (vkResetCommandBuffer(v->cmd, 0) != VK_SUCCESS) return -1;
    if (vkResetDescriptorPool(v->dev, v->dpool, 0) != VK_SUCCESS) return -1;
    VkCommandBufferBeginInfo bi;
    memset(&bi, 0, sizeof bi);
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(v->cmd, &bi) != VK_SUCCESS) return -1;
    VkMemoryBarrier mb;
    memset(&mb, 0, sizeof mb);
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(v->cmd, VK_PIPELINE_STAGE_HOST_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb,
                         0, NULL, 0, NULL);
    VkMemoryBarrier mb2;
    memset(&mb2, 0, sizeof mb2);
    mb2.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb2.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb2.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(v->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb2,
                         0, NULL, 0, NULL);
    return 0;
}

static int cmd_submit_wait(q4_vk *v)
{
    if (vkEndCommandBuffer(v->cmd) != VK_SUCCESS) return -1;
    if (vkResetFences(v->dev, 1, &v->fence) != VK_SUCCESS) return -1;
    VkSubmitInfo si;
    memset(&si, 0, sizeof si);
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &v->cmd;
    if (vkQueueSubmit(v->queue, 1, &si, v->fence) != VK_SUCCESS) return -1;
    VkResult rc = vkWaitForFences(v->dev, 1, &v->fence, VK_TRUE, UINT64_MAX);
    return rc == VK_SUCCESS ? 0 : -1;
}

static int dispatch(q4_vk *v, int pipe, const Q4Bind in[VK_NBUF], Q4PC pc,
                    uint32_t gx, uint32_t gy, uint32_t gz)
{
    if (!(pipe >= P_GEMM_I8_101 && pipe <= P_GEMM_I8_Q6K))
        v->act_valid = 0;
    VkDescriptorSetAllocateInfo ai;
    memset(&ai, 0, sizeof ai);
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = v->dpool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &v->dsl;
    VkDescriptorSet set;
    if (vkAllocateDescriptorSets(v->dev, &ai, &set) != VK_SUCCESS) return -1;
    Q4Bind def = bind_dummy(v);
    VkDescriptorBufferInfo bi[VK_NBUF];
    VkWriteDescriptorSet wr[VK_NBUF];
    memset(wr, 0, sizeof wr);
    for (int i = 0; i < VK_NBUF; i++) {
        Q4Bind b = in && in[i].buf ? in[i] : def;
        bi[i].buffer = b.buf;
        bi[i].offset = b.off;
        bi[i].range = b.range;
        wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wr[i].dstSet = set;
        wr[i].dstBinding = (uint32_t)i;
        wr[i].descriptorCount = 1;
        wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wr[i].pBufferInfo = &bi[i];
    }
    vkUpdateDescriptorSets(v->dev, VK_NBUF, wr, 0, NULL);
    vkCmdBindPipeline(v->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, v->pipe[pipe]);
    vkCmdBindDescriptorSets(v->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, v->pl,
                            0, 1, &set, 0, NULL);
    vkCmdPushConstants(v->cmd, v->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                       sizeof pc, &pc);
    vkCmdDispatch(v->cmd, gx, gy, gz);
    VkMemoryBarrier mb;
    memset(&mb, 0, sizeof mb);
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(v->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb,
                         0, NULL, 0, NULL);
    return 0;
}

static uint32_t cdiv32(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

static int layout_arena(q4_vk *v, size_t *total)
{
    const q4_cfg *c = &v->m->cfg;
    int B = v->max_batch;
    int ctx = v->ctx;
    int hc = c->hc, nembd = c->n_embd, hc_dim = hc * nembd;
    int rank = c->hc_rank, lo_stride = rank + hc;
    int nqk = c->gdn_qk_heads, nv = c->gdn_v_heads, dk = c->gdn_head_dim;
    int qk_dim = 2 * nqk * dk, v_dim = nv * dk, ch = qk_dim + v_dim;
    int clen = c->gdn_conv;
    int q_heads = c->q_heads, kv_heads = c->kv_heads, hd = c->head_dim;
    int kvd = kv_heads * hd, sq_dim = q_heads * hd;
    int idx_heads = c->idx_heads, idim = c->idx_head_dim;
    int idx_q_dim = idx_heads * idim;
    int block = c->idx_kpool > 0 ? c->idx_kpool : 4;
    int budget_blocks = c->sparse_budget / block;
    if (budget_blocks < 1) budget_blocks = 1;
    int nblk = ctx / block + 2;
    int ple_dim = c->ple_nheads * c->ple_head_dim;
    int ne = c->n_expert;
    int k = c->expert_used > 32 ? 32 : c->expert_used;
    if (k < 1) k = 1;
    int ff = c->moe_ff;
    int total_assign = B * k;
    int max_cols = nembd;
    if (hc_dim > max_cols) max_cols = hc_dim;
    if (qk_dim > max_cols) max_cols = qk_dim;
    if (v_dim > max_cols) max_cols = v_dim;
    if (sq_dim > max_cols) max_cols = sq_dim;
    if (idx_q_dim > max_cols) max_cols = idx_q_dim;
    if (ple_dim > max_cols) max_cols = ple_dim;
    if (ff > max_cols) max_cols = ff;
    if (lo_stride > max_cols) max_cols = lo_stride;
    if (idim > max_cols) max_cols = idim;
    max_cols = (max_cols + 31) & ~31;
    v->max_cols = max_cols;
    size_t t = 0;

#define AF(field, count) v->field = aoff(&t, (size_t)(count) * sizeof(float))
#define AU(field, count) v->field = aoff(&t, (size_t)(count) * sizeof(uint32_t))
    AF(off_res, (size_t)B * hc_dim);
    AF(off_xn, (size_t)B * nembd);
    AF(off_inject, (size_t)B * hc);
    AF(off_xn_hc, (size_t)B * hc_dim);
    AF(off_hc_lo, (size_t)B * lo_stride);
    AF(off_hc_gate, (size_t)B * hc_dim);
    AF(off_ple_emb, (size_t)B * ple_dim);
    AF(off_ple_k, (size_t)B * hc_dim);
    AF(off_ple_v, (size_t)B * nembd);
    AF(off_ple_n, (size_t)B * hc_dim);
    AF(off_ple_g, (size_t)B * hc_dim);
    AF(off_ple_hist, (size_t)Q4_PLE_HIST * hc_dim);
    AF(off_gqk, (size_t)B * qk_dim);
    AF(off_gv, (size_t)B * v_dim);
    AF(off_gz, (size_t)B * v_dim);
    AF(off_ga, (size_t)B * nv);
    AF(off_gb, (size_t)B * nv);
    AF(off_gout, (size_t)B * v_dim);
    AF(off_proj, (size_t)B * nembd);
    AF(off_so, (size_t)B * sq_dim);
    AF(off_sqg, (size_t)B * 2 * sq_dim);
    AF(off_sk, (size_t)B * kvd);
    AF(off_sv, (size_t)B * kvd);
    AF(off_sidx_q, (size_t)B * idx_q_dim);
    AF(off_sidx_k, (size_t)B * idim);
    AF(off_moe_out, (size_t)B * nembd);
    AF(off_router, (size_t)B * ne);
    AF(off_sh_gate, (size_t)B * ff);
    AF(off_sh_up, (size_t)B * ff);
    AU(off_top_e, total_assign);
    AF(off_top_w, total_assign);
    AU(off_counts, (size_t)ne + 2);
    AU(off_offsets, (size_t)ne + 2);
    AU(off_cursor, (size_t)ne + 2);
    AU(off_ass_tok, total_assign);
    AF(off_ass_w, total_assign);
    AU(off_slot_pos, total_assign);
    AF(off_exp_x, (size_t)total_assign * nembd);
    AF(off_exp_g, (size_t)total_assign * ff);
    AF(off_exp_u, (size_t)total_assign * ff);
    AF(off_exp_d, (size_t)total_assign * nembd);
    AU(off_selblk, (size_t)B * budget_blocks);
    AF(off_heap_s, (size_t)B * (budget_blocks + 4));
    AU(off_heap_i, (size_t)B * (budget_blocks + 4));
    AU(off_ple_rows, (size_t)B * c->ple_nheads);
    AF(off_logits, v->m->lm_head.rows);
    AU(off_hist, ctx);
    AF(off_invfreq, c->rope_dim / 2 + 2);
    AU(off_ple_meta, 272);
    v->off_xq = aoff(&t, (size_t)B * (size_t)max_cols);
    v->off_xsc = aoff(&t, (size_t)B * (size_t)(max_cols / 32) * sizeof(float));
    v->off_xfs = aoff(&t, (size_t)B * (size_t)(max_cols / 32) * sizeof(float));

    v->off_gdn_s = calloc((size_t)c->n_layer, sizeof(size_t));
    v->off_gdn_conv = calloc((size_t)c->n_layer, sizeof(size_t));
    v->off_sa_k = calloc((size_t)c->n_layer, sizeof(size_t));
    v->off_sa_v = calloc((size_t)c->n_layer, sizeof(size_t));
    v->off_sa_idxk = calloc((size_t)c->n_layer, sizeof(size_t));
    v->off_sa_pool = calloc((size_t)c->n_layer, sizeof(size_t));
    v->off_sa_ok = calloc((size_t)c->n_layer, sizeof(size_t));
    if (!v->off_gdn_s || !v->off_gdn_conv || !v->off_sa_k || !v->off_sa_v ||
        !v->off_sa_idxk || !v->off_sa_pool || !v->off_sa_ok) return -1;
    for (int l = 0; l < c->n_layer; l++) {
        if (v->m->layers[l].is_linear) {
            v->off_gdn_s[l] = aoff(&t, (size_t)nv * dk * dk * sizeof(float));
            v->off_gdn_conv[l] = aoff(&t, (size_t)ch * clen * sizeof(float));
        } else {
            v->off_sa_k[l] = aoff(&t, (size_t)ctx * kvd * sizeof(float));
            v->off_sa_v[l] = aoff(&t, (size_t)ctx * kvd * sizeof(float));
            v->off_sa_idxk[l] = aoff(&t, (size_t)ctx * idim * sizeof(float));
            v->off_sa_pool[l] = aoff(&t, (size_t)nblk * idim * sizeof(float));
            v->off_sa_ok[l] = aoff(&t, (size_t)nblk * sizeof(uint32_t));
        }
    }
#undef AF
#undef AU

    /* Constant vectors and runtime-quantized matrices are copied once. */
    add_vec(v, &t, v->m->hc_head.norm, (size_t)hc * nembd);
    collect_mat(v, &t, &v->m->tok_embd);
    collect_mat(v, &t, &v->m->lm_head);
    collect_mat(v, &t, &v->m->hc_head.up);
    collect_mat(v, &t, &v->m->hc_head.down);
    for (int l = 0; l < c->n_layer; l++) {
        const q4_layer *L = &v->m->layers[l];
        add_vec(v, &t, L->hc_attn.norm, (size_t)hc * nembd);
        add_vec(v, &t, L->hc_ffn.norm, (size_t)hc * nembd);
        collect_mat(v, &t, &L->hc_attn.up); collect_mat(v, &t, &L->hc_attn.down);
        collect_mat(v, &t, &L->hc_ffn.up); collect_mat(v, &t, &L->hc_ffn.down);
        if (L->is_linear) {
            collect_mat(v, &t, &L->qk); collect_mat(v, &t, &L->v);
            collect_mat(v, &t, &L->z); collect_mat(v, &t, &L->a);
            collect_mat(v, &t, &L->b); collect_mat(v, &t, &L->out);
            add_vec(v, &t, L->conv_w, (size_t)ch * clen);
            add_vec(v, &t, L->dt_bias, (size_t)nv);
            add_vec(v, &t, L->alog, (size_t)nv);
            add_vec(v, &t, L->gdn_norm, (size_t)dk);
        } else {
            collect_mat(v, &t, &L->wq); collect_mat(v, &t, &L->wk);
            collect_mat(v, &t, &L->wv); collect_mat(v, &t, &L->wo);
            collect_mat(v, &t, &L->idx_q); collect_mat(v, &t, &L->idx_k);
            add_vec(v, &t, L->sa_qnorm, (size_t)hd);
            add_vec(v, &t, L->sa_knorm, (size_t)hd);
            add_vec(v, &t, L->idx_qnorm, (size_t)idim);
            add_vec(v, &t, L->idx_knorm, (size_t)idim);
        }
        collect_mat(v, &t, &L->router); collect_mat(v, &t, &L->sh_gate);
        collect_mat(v, &t, &L->sh_up); collect_mat(v, &t, &L->sh_down);
        collect_mat(v, &t, &L->e_gate); collect_mat(v, &t, &L->e_up);
        collect_mat(v, &t, &L->e_down);
        add_vec(v, &t, L->sh_gate_inp, (size_t)nembd);
        if (l == c->ple_layer) {
            collect_mat(v, &t, &L->ple_key); collect_mat(v, &t, &L->ple_value);
            add_vec(v, &t, L->ple_norm_key, (size_t)hc * nembd);
            add_vec(v, &t, L->ple_norm_query, (size_t)hc * nembd);
            add_vec(v, &t, L->ple_norm_conv, (size_t)hc * nembd);
            add_vec(v, &t, L->ple_conv1d, (size_t)hc * nembd * 4);
        }
    }
    {
        size_t tot = (t + 255u) & ~(size_t)255u;
        if (tot < t) return -1;
        *total = tot;
    }
    return 0;
}

int q4_vk_init(q4_vk **out, const q4_model *m, int ctx, int max_batch,
               char *err, size_t errlen)
{
    if (!out || !m) return -1;
    *out = NULL;
    q4_vk *v = calloc(1, sizeof(*v));
    if (!v) return -1;
    v->m = m;
    v->ctx = ctx;
    v->max_batch = max_batch > 0 ? max_batch : 1024;
    if (err && errlen) err[0] = 0;
    if (vk_open(v, err, errlen) != 0) goto fail;
    if (vk_setup(v, err, errlen) != 0) goto fail;
    size_t total = 0;
    if (layout_arena(v, &total) != 0) {
        snprintf(err, errlen, "arena layout failed"); goto fail;
    }
    v->arena_size = total;
    if (make_mapped(v, (VkDeviceSize)total, &v->arena, &v->arena_mem,
                    (void **)&v->amap) != 0) {
        snprintf(err, errlen, "arena allocation failed (%zu bytes)", total);
        goto fail;
    }
    for (int i = 0; i < v->nconsts; i++)
        memcpy(v->amap + v->consts[i].off, v->consts[i].ptr, v->consts[i].bytes);
    {
        int nfreq = m->cfg.rope_dim / 2;
        float *freq = (float *)(v->amap + v->off_invfreq);
        for (int i = 0; i < nfreq + 1; i++)
            freq[i] = i < nfreq ? (float)pow((double)m->cfg.rope_theta,
                -2.0 * (double)i / (double)m->cfg.rope_dim) : 0.0f;
        unsigned char *pm = v->amap + v->off_ple_meta;
        memcpy(pm, m->ple_mult, sizeof(uint64_t) * 8);
        memcpy(pm + 64, m->ple_off, sizeof(uint64_t) * 64);
        memcpy(pm + 64 + 512, m->ple_size, sizeof(uint64_t) * 64);
    }
    {
        const q4_cfg *c = &m->cfg;
        size_t maxlayer = 0, cur = 0;
        size_t rb = (size_t)q4_row_bytes(m->ple_table.type, m->ple_table.cols);
        cur = (size_t)m->tok_embd.rows * (size_t)q4_row_bytes(m->tok_embd.type, m->tok_embd.cols);
        if (cur > maxlayer) maxlayer = cur;
        cur = (size_t)m->lm_head.rows * (size_t)q4_row_bytes(m->lm_head.type, m->lm_head.cols);
        if (cur > maxlayer) maxlayer = cur;
        for (int l = 0; l < c->n_layer; l++) {
            const q4_layer *L = &m->layers[l];
            cur = 0;
#define ADDM(mat) do { if ((mat).p && map_contains(v, (mat).p)) cur += (size_t)(mat).rows * (size_t)q4_row_bytes((mat).type, (mat).cols); } while (0)
            ADDM(L->hc_attn.up); ADDM(L->hc_attn.down);
            ADDM(L->hc_ffn.up); ADDM(L->hc_ffn.down);
            if (L->is_linear) {
                ADDM(L->qk); ADDM(L->v); ADDM(L->z); ADDM(L->a);
                ADDM(L->b); ADDM(L->out);
            } else {
                ADDM(L->wq); ADDM(L->wk); ADDM(L->wv); ADDM(L->wo);
                ADDM(L->idx_q); ADDM(L->idx_k);
            }
            ADDM(L->router); ADDM(L->sh_gate); ADDM(L->sh_up); ADDM(L->sh_down);
            ADDM(L->e_gate); ADDM(L->e_up); ADDM(L->e_down);
            if (l == c->ple_layer) { ADDM(L->ple_key); ADDM(L->ple_value); }
#undef ADDM
            if (cur > maxlayer) maxlayer = cur;
        }
        maxlayer += (size_t)v->max_batch * (size_t)c->ple_nheads * rb;
        maxlayer += 1024u * 1024u;
        if (maxlayer < 64u * 1024u * 1024u) maxlayer = 64u * 1024u * 1024u;
        v->stg_cap = maxlayer;
        if (make_mapped(v, (VkDeviceSize)maxlayer, &v->stg_buf, &v->stg_mem,
                        (void **)&v->stg_map) != 0) {
            snprintf(err, errlen, "staging allocation failed (%zu bytes)", maxlayer);
            goto fail;
        }
    }
    *out = v;
    return 0;
fail:
    q4_vk_free(v);
    return -1;
}

void q4_vk_free(q4_vk *v)
{
    if (!v) return;
    if (v->dev) vkDeviceWaitIdle(v->dev);
    layer_cleanup(v);
    for (int i = 0; i < P_COUNT; i++)
        if (v->pipe[i]) vkDestroyPipeline(v->dev, v->pipe[i], NULL);
    if (v->pl) vkDestroyPipelineLayout(v->dev, v->pl, NULL);
    if (v->dsl) vkDestroyDescriptorSetLayout(v->dev, v->dsl, NULL);
    if (v->dpool) vkDestroyDescriptorPool(v->dev, v->dpool, NULL);
    if (v->cpool) vkDestroyCommandPool(v->dev, v->cpool, NULL);
    if (v->fence) vkDestroyFence(v->dev, v->fence, NULL);
    if (v->arena) vkDestroyBuffer(v->dev, v->arena, NULL);
    if (v->arena_mem) vkFreeMemory(v->dev, v->arena_mem, NULL);
    if (v->stg_buf) vkDestroyBuffer(v->dev, v->stg_buf, NULL);
    if (v->stg_mem) vkFreeMemory(v->dev, v->stg_mem, NULL);
    if (v->dev) vkDestroyDevice(v->dev, NULL);
    if (v->inst) vkDestroyInstance(v->inst, NULL);
    free(v->consts); free(v->regions); free(v->bounds);
    free(v->off_gdn_s); free(v->off_gdn_conv);
    free(v->off_sa_k); free(v->off_sa_v); free(v->off_sa_idxk);
    free(v->off_sa_pool); free(v->off_sa_ok);
    free(v);
}

static int bind_vec(const q4_vk *v, const void *ptr, Q4Bind *b)
{
    int ok = 0;
    return bind_const_ptr(v, ptr, b, &ok);
}

static int q4_type_i8_ok(int type, int cols)
{
    if (cols <= 0 || (cols & 31)) return 0;
    switch (type) {
    case Q4_D32: case Q4_Q8_0: return 1;
    case Q4_Q4_K: case Q4_Q5_K: case Q4_Q6_K: return (cols & 255) == 0;
    default: return 0;
    }
}

static int rec_pack_act(q4_vk *v, size_t xbase, uint32_t xoff,
                        uint32_t xstride, int n_tok, uint32_t cols)
{
    if (v->act_valid && v->act_xbase == xbase && v->act_xoff == xoff &&
        v->act_xstride == xstride && v->act_cols == cols && v->act_ntok == n_tok)
        return 0;
    Q4PC pc = {{0}};
    Q4Bind in[VK_NBUF];
    memset(in, 0, sizeof(in));
    in[1] = bind_arena(v, xbase);
    in[2] = bind_arena(v, v->off_xq);
    in[3] = bind_arena(v, v->off_xsc);
    in[4] = bind_arena(v, v->off_xfs);
    pcu(&pc, 0, (uint32_t)n_tok);
    pcu(&pc, 1, cols);
    pcu(&pc, 2, xoff);
    pcu(&pc, 3, xstride);
    uint32_t blocks = (uint32_t)n_tok * (cols >> 5u);
    if (dispatch(v, P_ACT_PACK, in, pc, cdiv32(blocks, 8), 1, 1) != 0)
        return -1;
    v->act_valid = 1;
    v->act_xbase = xbase;
    v->act_xoff = xoff;
    v->act_xstride = xstride;
    v->act_cols = cols;
    v->act_ntok = n_tok;
    return 0;
}

static int rec_gemm(q4_vk *v, const q4_mat *m, uint32_t rows,
                    size_t xbase, uint32_t xoff, uint32_t xstride,
                    size_t ybase, uint32_t yoff, uint32_t ystride,
                    int n_tok, uint32_t wrow0)
{
    Q4PC pc = {{0}};
    Q4Bind in[VK_NBUF];
    memset(in, 0, sizeof(in));
    uint32_t woff = 0;
    int use_i8 = v->use_i8 && n_tok > 0 && n_tok <= v->max_batch &&
                 m->cols > 0 && m->cols <= v->max_cols &&
                 q4_type_i8_ok(m->type, m->cols);
    if (use_i8) {
        if (bind_weight(v, m, &in[0], &woff) != 0) return -1;
        if (rec_pack_act(v, xbase, xoff, xstride, n_tok,
                         (uint32_t)m->cols) != 0) return -1;
        in[1] = bind_arena(v, v->off_xq);
        in[2] = bind_arena(v, ybase);
        in[3] = bind_arena(v, v->off_xsc);
        in[4] = bind_arena(v, v->off_xfs);
        pcu(&pc, 0, rows);
        pcu(&pc, 1, (uint32_t)m->cols);
        pcu(&pc, 2, (uint32_t)n_tok);
        pcu(&pc, 3, (uint32_t)m->type);
        pcu(&pc, 4, woff);
        pcu(&pc, 5, wrow0);
        pcu(&pc, 6, ystride);
        pcu(&pc, 7, yoff);
        int pipe;
        switch (m->type) {
        case Q4_D32: pipe = P_GEMM_I8_101; break;
        case Q4_Q8_0: pipe = P_GEMM_I8_Q8; break;
        case Q4_Q4_K: pipe = P_GEMM_I8_Q4K; break;
        case Q4_Q5_K: pipe = P_GEMM_I8_Q5K; break;
        default: pipe = P_GEMM_I8_Q6K; break;
        }
        uint32_t rpt = (m->type == Q4_D32 || m->type == Q4_Q8_0) ? 64u : 32u;
        if (dispatch(v, pipe, in, pc, cdiv32((uint32_t)n_tok, 64),
                     cdiv32(rows, rpt), 1) != 0) return -1;
        if (v->act_valid && ybase == v->act_xbase) v->act_valid = 0;
        return 0;
    }
    if (bind_weight(v, m, &in[0], &woff) != 0) return -1;
    in[1] = bind_arena(v, xbase);
    in[2] = bind_arena(v, ybase);
    pcu(&pc, 0, rows);
    pcu(&pc, 1, (uint32_t)m->cols);
    pcu(&pc, 2, (uint32_t)n_tok);
    pcu(&pc, 3, (uint32_t)m->type);
    pcu(&pc, 4, woff);
    pcu(&pc, 5, wrow0);
    pcu(&pc, 6, xstride);
    pcu(&pc, 7, ystride);
    pcu(&pc, 8, xoff);
    pcu(&pc, 9, yoff);
    int pipe = P_GEMM;
    switch (m->type) {
    case Q4_Q4_K: pipe = P_GEMM_Q4K; break;
    case Q4_Q5_K: pipe = P_GEMM_Q5K; break;
    case Q4_Q6_K: pipe = P_GEMM_Q6K; break;
    case Q4_D32: pipe = P_GEMM_101; break;
    case Q4_Q8_0: pipe = P_GEMM_Q8; break;
    case Q4_BF16: pipe = P_GEMM_BF16; break;
    case Q4_F32: pipe = P_GEMM_F32; break;
    default: break;
    }
    return dispatch(v, pipe, in, pc, cdiv32((uint32_t)n_tok, 64),
                    cdiv32(rows, 32), 1);
}

static int rec_rmsnorm(q4_vk *v, size_t inbase, uint32_t inoff,
                       const float *weight, int w_mod, size_t outbase,
                       uint32_t outoff, int n_rows, int len, float eps)
{
    Q4PC pc = {{0}};
    Q4Bind in[VK_NBUF];
    memset(in, 0, sizeof(in));
    in[1] = bind_arena(v, inbase);
    int has_w = 0;
    bind_const_ptr(v, weight, &in[2], &has_w);
    in[3] = bind_arena(v, outbase);
    pcu(&pc, 0, (uint32_t)len);
    pcf(&pc, 1, eps);
    pcu(&pc, 2, inoff);
    pcu(&pc, 3, outoff);
    pcu(&pc, 4, (uint32_t)has_w);
    pcu(&pc, 5, (uint32_t)w_mod);
    return dispatch(v, P_RMSNORM, in, pc, (uint32_t)n_rows, 1, 1);
}

static int rec_hc_mix(q4_vk *v, const q4_hc *h, int n_tok)
{
    const q4_cfg *c = &v->m->cfg;
    int nembd = c->n_embd, hc = c->hc, hc_dim = hc * nembd;
    int rank = h->up.cols;
    int lo_stride = rank + hc;
    float inv = 1.0f / (float)hc;
    if (rec_rmsnorm(v, v->off_res, 0, h->norm, hc, v->off_xn_hc, 0,
                    n_tok * hc, nembd, c->rms_eps) != 0) return -1;
    if (rec_gemm(v, &h->down, (uint32_t)h->down.rows,
                 v->off_xn_hc, 0, (uint32_t)hc_dim,
                 v->off_hc_lo, 0, (uint32_t)lo_stride, n_tok, 0) != 0) return -1;
    {
        Q4PC pc = {{0}};
        Q4Bind in[VK_NBUF];
        memset(in, 0, sizeof(in));
        in[1] = bind_arena(v, v->off_hc_lo);
        in[2] = bind_arena(v, v->off_inject);
        pcu(&pc, 0, (uint32_t)n_tok);
        pcu(&pc, 1, (uint32_t)rank);
        pcu(&pc, 2, (uint32_t)hc);
        pcf(&pc, 3, inv);
        if (dispatch(v, P_HC_ACT, in, pc,
                     cdiv32((uint32_t)(n_tok * lo_stride), 256), 1, 1) != 0)
            return -1;
    }
    if (rec_gemm(v, &h->up, (uint32_t)h->up.rows,
                 v->off_hc_lo, 0, (uint32_t)lo_stride,
                 v->off_hc_gate, 0, (uint32_t)hc_dim, n_tok, 0) != 0) return -1;
    {
        Q4PC pc = {{0}};
        Q4Bind in[VK_NBUF];
        memset(in, 0, sizeof(in));
        in[1] = bind_arena(v, v->off_xn_hc);
        in[2] = bind_arena(v, v->off_hc_gate);
        in[3] = bind_arena(v, v->off_xn);
        pcu(&pc, 0, (uint32_t)n_tok);
        pcu(&pc, 1, (uint32_t)nembd);
        pcu(&pc, 2, (uint32_t)hc);
        pcf(&pc, 3, inv);
        if (dispatch(v, P_HC_GATE, in, pc,
                     cdiv32((uint32_t)(n_tok * nembd), 256), 1, 1) != 0)
            return -1;
    }
    return 0;
}

static int rec_hc_combine(q4_vk *v, size_t deltab, int n_tok)
{
    const q4_cfg *c = &v->m->cfg;
    int nembd = c->n_embd, hc = c->hc;
    Q4PC pc = {{0}};
    Q4Bind in[VK_NBUF];
    memset(in, 0, sizeof(in));
    in[1] = bind_arena(v, v->off_res);
    in[2] = bind_arena(v, deltab);
    in[3] = bind_arena(v, v->off_inject);
    pcu(&pc, 0, (uint32_t)n_tok);
    pcu(&pc, 1, (uint32_t)nembd);
    pcu(&pc, 2, (uint32_t)hc);
    pcu(&pc, 3, 1u);
    return dispatch(v, P_HC_COMBINE, in, pc,
                    cdiv32((uint32_t)(n_tok * hc * nembd), 256), 1, 1);
}

static int rec_silu_mul(q4_vk *v, size_t gbase, size_t ubase,
                        uint32_t count, uint32_t off)
{
    Q4PC pc = {{0}};
    Q4Bind in[VK_NBUF];
    memset(in, 0, sizeof(in));
    in[1] = bind_arena(v, gbase);
    in[2] = bind_arena(v, ubase);
    pcu(&pc, 0, count);
    pcu(&pc, 1, off);
    return dispatch(v, P_SILU_MUL, in, pc, cdiv32(count, 256), 1, 1);
}

static int rec_gdn(q4_vk *v, int l, int n_tok)
{
    const q4_cfg *c = &v->m->cfg;
    const q4_layer *L = &v->m->layers[l];
    int nqk = c->gdn_qk_heads, nv = c->gdn_v_heads, dk = c->gdn_head_dim;
    int qk_dim = 2 * nqk * dk, v_dim = nv * dk, ch = qk_dim + v_dim;
    int clen = c->gdn_conv;
    Q4PC pc;
    Q4Bind in[VK_NBUF];
    if (rec_gemm(v, &L->qk, (uint32_t)L->qk.rows, v->off_xn, 0, (uint32_t)c->n_embd,
                 v->off_gqk, 0, (uint32_t)qk_dim, n_tok, 0) != 0 ||
        rec_gemm(v, &L->v, (uint32_t)L->v.rows, v->off_xn, 0, (uint32_t)c->n_embd,
                 v->off_gv, 0, (uint32_t)v_dim, n_tok, 0) != 0 ||
        rec_gemm(v, &L->z, (uint32_t)L->z.rows, v->off_xn, 0, (uint32_t)c->n_embd,
                 v->off_gz, 0, (uint32_t)v_dim, n_tok, 0) != 0 ||
        rec_gemm(v, &L->a, (uint32_t)L->a.rows, v->off_xn, 0, (uint32_t)c->n_embd,
                 v->off_ga, 0, (uint32_t)nv, n_tok, 0) != 0 ||
        rec_gemm(v, &L->b, (uint32_t)L->b.rows, v->off_xn, 0, (uint32_t)c->n_embd,
                 v->off_gb, 0, (uint32_t)nv, n_tok, 0) != 0)
        return -1;
    memset(&pc, 0, sizeof(pc));
    memset(in, 0, sizeof(in));
    in[1] = bind_arena(v, v->off_gqk);
    in[2] = bind_arena(v, v->off_gv);
    bind_vec(v, L->conv_w, &in[3]);
    in[4] = bind_arena(v, v->off_gdn_conv[l]);
    pcu(&pc, 0, (uint32_t)qk_dim); pcu(&pc, 1, (uint32_t)v_dim);
    pcu(&pc, 2, (uint32_t)ch); pcu(&pc, 3, (uint32_t)clen);
    pcu(&pc, 4, (uint32_t)n_tok);
    if (dispatch(v, P_GDN_CONV, in, pc, cdiv32((uint32_t)ch, 256), 1, 1) != 0)
        return -1;
    memset(&pc, 0, sizeof(pc));
    memset(in, 0, sizeof(in));
    in[1] = bind_arena(v, v->off_gqk);
    pcu(&pc, 0, (uint32_t)n_tok); pcu(&pc, 1, (uint32_t)nqk);
    pcu(&pc, 2, (uint32_t)dk); pcu(&pc, 3, (uint32_t)qk_dim);
    pcf(&pc, 4, 1.0f / sqrtf((float)dk)); pcf(&pc, 5, c->rms_eps);
    if (dispatch(v, P_GDN_QKNORM, in, pc, (uint32_t)n_tok, 1, 1) != 0)
        return -1;
    memset(&pc, 0, sizeof(pc));
    memset(in, 0, sizeof(in));
    in[1] = bind_arena(v, v->off_gqk);
    in[2] = bind_arena(v, v->off_gv);
    in[3] = bind_arena(v, v->off_gz);
    in[4] = bind_arena(v, v->off_ga);
    in[5] = bind_arena(v, v->off_gb);
    bind_vec(v, L->dt_bias, &in[6]);
    bind_vec(v, L->alog, &in[7]);
    bind_vec(v, L->gdn_norm, &in[8]);
    in[9] = bind_arena(v, v->off_gdn_s[l]);
    in[10] = bind_arena(v, v->off_gout);
    pcu(&pc, 0, (uint32_t)n_tok); pcu(&pc, 1, (uint32_t)nqk);
    pcu(&pc, 2, (uint32_t)nv); pcu(&pc, 3, (uint32_t)dk);
    pcf(&pc, 4, c->rms_eps); pcu(&pc, 5, (uint32_t)qk_dim);
    pcu(&pc, 6, (uint32_t)v_dim);
    if (dispatch(v, P_GDN_RECUR, in, pc, (uint32_t)nv, 1, 1) != 0) return -1;
    return rec_gemm(v, &L->out, (uint32_t)L->out.rows, v->off_gout, 0,
                    (uint32_t)v_dim, v->off_proj, 0, (uint32_t)c->n_embd, n_tok, 0);
}

static int rec_sa(q4_vk *v, int l, int n_tok, int pos0)
{
    const q4_cfg *c = &v->m->cfg;
    const q4_layer *L = &v->m->layers[l];
    int hd = c->head_dim, kvd = c->kv_heads * hd;
    int q_heads = c->q_heads, kv_heads = c->kv_heads;
    int sq_dim = q_heads * hd;
    int idx_heads = c->idx_heads, idim = c->idx_head_dim;
    int idx_q_dim = idx_heads * idim;
    int block = c->idx_kpool > 0 ? c->idx_kpool : 4;
    int budget_blocks = c->sparse_budget / block;
    int closed_nb = (pos0 + n_tok) / block;
    int group = q_heads / (kv_heads ? kv_heads : 1);
    Q4PC pc;
    Q4Bind in[VK_NBUF];
    if (rec_gemm(v, &L->wq, (uint32_t)L->wq.rows, v->off_xn, 0, (uint32_t)c->n_embd,
                 v->off_sqg, 0, (uint32_t)(2 * sq_dim), n_tok, 0) != 0 ||
        rec_gemm(v, &L->wk, (uint32_t)L->wk.rows, v->off_xn, 0, (uint32_t)c->n_embd,
                 v->off_sk, 0, (uint32_t)kvd, n_tok, 0) != 0 ||
        rec_gemm(v, &L->wv, (uint32_t)L->wv.rows, v->off_xn, 0, (uint32_t)c->n_embd,
                 v->off_sv, 0, (uint32_t)kvd, n_tok, 0) != 0 ||
        rec_gemm(v, &L->idx_q, (uint32_t)L->idx_q.rows, v->off_xn, 0, (uint32_t)c->n_embd,
                 v->off_sidx_q, 0, (uint32_t)idx_q_dim, n_tok, 0) != 0 ||
        rec_gemm(v, &L->idx_k, (uint32_t)L->idx_k.rows, v->off_xn, 0, (uint32_t)c->n_embd,
                 v->off_sidx_k, 0, (uint32_t)idim, n_tok, 0) != 0)
        return -1;
    memset(&pc, 0, sizeof(pc));
    memset(in, 0, sizeof(in));
    in[1] = bind_arena(v, v->off_sqg);
    in[2] = bind_arena(v, v->off_sk);
    in[3] = bind_arena(v, v->off_sv);
    in[4] = bind_arena(v, v->off_sidx_q);
    in[5] = bind_arena(v, v->off_sidx_k);
    bind_vec(v, L->sa_qnorm, &in[6]);
    bind_vec(v, L->sa_knorm, &in[7]);
    bind_vec(v, L->idx_qnorm, &in[8]);
    bind_vec(v, L->idx_knorm, &in[9]);
    in[10] = bind_arena(v, v->off_sa_k[l]);
    in[11] = bind_arena(v, v->off_sa_v[l]);
    in[12] = bind_arena(v, v->off_sa_idxk[l]);
    in[13] = bind_arena(v, v->off_invfreq);
    pcu(&pc, 0, (uint32_t)pos0); pcu(&pc, 1, (uint32_t)n_tok);
    pcu(&pc, 2, (uint32_t)hd); pcu(&pc, 3, (uint32_t)kvd);
    pcu(&pc, 4, (uint32_t)q_heads); pcu(&pc, 5, (uint32_t)kv_heads);
    pcu(&pc, 6, (uint32_t)idx_heads); pcu(&pc, 7, (uint32_t)idim);
    pcu(&pc, 8, (uint32_t)c->rope_dim); pcf(&pc, 9, c->rms_eps);
    if (dispatch(v, P_SA_PREP, in, pc, (uint32_t)n_tok, 1, 1) != 0) return -1;
    if (closed_nb > 0) {
        memset(&pc, 0, sizeof(pc));
        memset(in, 0, sizeof(in));
        in[1] = bind_arena(v, v->off_sa_idxk[l]);
        in[2] = bind_arena(v, v->off_sa_pool[l]);
        in[3] = bind_arena(v, v->off_sa_ok[l]);
        bind_vec(v, L->idx_knorm, &in[4]);
        in[5] = bind_arena(v, v->off_invfreq);
        pcu(&pc, 0, (uint32_t)closed_nb); pcu(&pc, 1, (uint32_t)idim);
        pcu(&pc, 2, (uint32_t)block); pcu(&pc, 3, (uint32_t)c->rope_dim);
        pcf(&pc, 4, c->rms_eps);
        if (dispatch(v, P_SA_POOL, in, pc, (uint32_t)closed_nb, 1, 1) != 0)
            return -1;
    }
    memset(&pc, 0, sizeof(pc));
    memset(in, 0, sizeof(in));
    in[1] = bind_arena(v, v->off_sidx_q);
    in[2] = bind_arena(v, v->off_sa_pool[l]);
    in[3] = bind_arena(v, v->off_selblk);
    in[4] = bind_arena(v, v->off_heap_s);
    in[5] = bind_arena(v, v->off_heap_i);
    pcu(&pc, 0, (uint32_t)pos0); pcu(&pc, 1, (uint32_t)n_tok);
    pcu(&pc, 2, (uint32_t)idx_heads); pcu(&pc, 3, (uint32_t)idim);
    pcu(&pc, 4, (uint32_t)block); pcu(&pc, 5, (uint32_t)budget_blocks);
    pcf(&pc, 6, 1.0f / sqrtf((float)idim));
    if (dispatch(v, P_SA_INDEX, in, pc, (uint32_t)n_tok, 1, 1) != 0)
        return -1;
    memset(&pc, 0, sizeof(pc));
    memset(in, 0, sizeof(in));
    in[1] = bind_arena(v, v->off_sqg);
    in[2] = bind_arena(v, v->off_sa_k[l]);
    in[3] = bind_arena(v, v->off_sa_v[l]);
    in[4] = bind_arena(v, v->off_selblk);
    in[5] = bind_arena(v, v->off_so);
    pcu(&pc, 0, (uint32_t)pos0); pcu(&pc, 1, (uint32_t)n_tok);
    pcu(&pc, 2, (uint32_t)hd); pcu(&pc, 3, (uint32_t)kvd);
    pcu(&pc, 4, (uint32_t)q_heads); pcu(&pc, 5, (uint32_t)kv_heads);
    pcu(&pc, 6, (uint32_t)group); pcu(&pc, 7, (uint32_t)block);
    pcu(&pc, 8, (uint32_t)budget_blocks);
    pcf(&pc, 9, 1.0f / sqrtf((float)hd));
    if (dispatch(v, P_SA_ATTEND, in, pc, (uint32_t)n_tok,
                 (uint32_t)kv_heads, 1) != 0)
        return -1;
    return rec_gemm(v, &L->wo, (uint32_t)L->wo.rows, v->off_so, 0,
                    (uint32_t)sq_dim, v->off_proj, 0, (uint32_t)c->n_embd, n_tok, 0);
}

static int rec_ple_select(q4_vk *v, int n_tok, int pos0)
{
    const q4_model *m = v->m;
    const q4_cfg *c = &m->cfg;
    int ngram = c->ple_ngram > 1 ? c->ple_ngram : 3;
    Q4PC pc = {{0}};
    Q4Bind in[VK_NBUF];
    memset(in, 0, sizeof(in));
    in[6] = bind_arena(v, v->off_ple_meta);
    in[7] = bind_arena(v, v->off_hist);
    in[8] = bind_arena(v, v->off_ple_rows);
    pcu(&pc, 0, (uint32_t)pos0); pcu(&pc, 1, (uint32_t)n_tok);
    pcu(&pc, 2, (uint32_t)ngram); pcu(&pc, 3, (uint32_t)c->ple_per);
    pcu(&pc, 4, (uint32_t)c->ple_head_dim); pcu(&pc, 5, (uint32_t)c->ple_nheads);
    pcu(&pc, 8, (uint32_t)c->token_eos); pcu(&pc, 9, (uint32_t)m->ple_table.rows);
    return dispatch(v, P_PLE_SELECT, in, pc, (uint32_t)n_tok, 1, 1);
}

static int rec_ple(q4_vk *v, int l, int n_tok, int pos0,
                   size_t compact_off, size_t compact_bytes)
{
    const q4_model *m = v->m;
    const q4_cfg *c = &m->cfg;
    const q4_layer *L = &m->layers[l];
    int hc = c->hc, nembd = c->n_embd, hcd = hc * nembd;
    int head_dim = c->ple_head_dim, nheads = c->ple_nheads;
    int ple_dim = nheads * head_dim;
    int ngram = c->ple_ngram > 1 ? c->ple_ngram : 3;
    uint32_t rb = (uint32_t)q4_row_bytes(m->ple_table.type, m->ple_table.cols);
    Q4PC pc;
    Q4Bind in[VK_NBUF];
    if (!m->ple_table.p || !L->ple_key.p) return 0;
    if (m->ple_table.type != Q4_IQ4_NL || m->ple_table.cols != head_dim) return -1;
    memset(&pc, 0, sizeof(pc));
    memset(in, 0, sizeof(in));
    in[0] = bind_stg(v, compact_off, compact_bytes);
    in[1] = bind_arena(v, v->off_ple_emb);
    pcu(&pc, 0, (uint32_t)n_tok); pcu(&pc, 1, (uint32_t)nheads);
    pcu(&pc, 2, (uint32_t)head_dim); pcu(&pc, 3, rb);
    if (dispatch(v, P_PLE_DECODE, in, pc, (uint32_t)n_tok, 1, 1) != 0)
        return -1;
    if (rec_gemm(v, &L->ple_key, (uint32_t)L->ple_key.rows,
                 v->off_ple_emb, 0, (uint32_t)ple_dim,
                 v->off_ple_k, 0, (uint32_t)hcd, n_tok, 0) != 0) return -1;
    if (rec_gemm(v, &L->ple_value, (uint32_t)L->ple_value.rows,
                 v->off_ple_emb, 0, (uint32_t)ple_dim,
                 v->off_ple_v, 0, (uint32_t)nembd, n_tok, 0) != 0) return -1;
    memset(&pc, 0, sizeof(pc));
    memset(in, 0, sizeof(in));
    in[1] = bind_arena(v, v->off_ple_k);
    in[2] = bind_arena(v, v->off_ple_v);
    in[3] = bind_arena(v, v->off_res);
    bind_vec(v, L->ple_norm_key, &in[4]);
    bind_vec(v, L->ple_norm_query, &in[5]);
    bind_vec(v, L->ple_norm_conv, &in[6]);
    in[7] = bind_arena(v, v->off_ple_n);
    in[8] = bind_arena(v, v->off_ple_g);
    pcu(&pc, 0, (uint32_t)nembd); pcu(&pc, 1, (uint32_t)hc);
    pcf(&pc, 2, c->rms_eps); pcu(&pc, 3, (uint32_t)n_tok);
    if (dispatch(v, P_PLE_POST, in, pc, (uint32_t)n_tok, 1, 1) != 0)
        return -1;
    memset(&pc, 0, sizeof(pc));
    memset(in, 0, sizeof(in));
    in[1] = bind_arena(v, v->off_ple_g);
    in[2] = bind_arena(v, v->off_ple_n);
    bind_vec(v, L->ple_conv1d, &in[3]);
    in[4] = bind_arena(v, v->off_ple_hist);
    in[5] = bind_arena(v, v->off_res);
    pcu(&pc, 0, (uint32_t)n_tok); pcu(&pc, 1, (uint32_t)pos0);
    pcu(&pc, 2, (uint32_t)hcd); pcu(&pc, 3, (uint32_t)ngram);
    if (dispatch(v, P_PLE_CONV, in, pc,
                 cdiv32((uint32_t)(n_tok * hcd), 256), 1, 1) != 0) return -1;
    memset(&pc, 0, sizeof(pc));
    memset(in, 0, sizeof(in));
    in[1] = bind_arena(v, v->off_ple_hist);
    in[2] = bind_arena(v, v->off_ple_n);
    pcu(&pc, 0, (uint32_t)n_tok); pcu(&pc, 1, (uint32_t)hcd);
    pcu(&pc, 2, Q4_PLE_HIST);
    if (dispatch(v, P_PLE_HIST, in, pc, cdiv32((uint32_t)hcd, 256), 1, 1) != 0)
        return -1;
    return 0;
}

static int rec_moe_part1(q4_vk *v, int l, int n_tok)
{
    const q4_cfg *c = &v->m->cfg;
    const q4_layer *L = &v->m->layers[l];
    int ne = c->n_expert, k = c->expert_used > 32 ? 32 : c->expert_used;
    int nembd = c->n_embd, ff = c->moe_ff;
    int total = n_tok * k;
    Q4PC pc;
    Q4Bind in[VK_NBUF];
    if (rec_gemm(v, &L->router, (uint32_t)L->router.rows, v->off_xn, 0,
                 (uint32_t)nembd, v->off_router, 0, (uint32_t)ne, n_tok, 0) != 0)
        return -1;
    memset(&pc, 0, sizeof(pc));
    memset(in, 0, sizeof(in));
    in[1] = bind_arena(v, v->off_router);
    in[2] = bind_arena(v, v->off_top_e);
    in[3] = bind_arena(v, v->off_top_w);
    pcu(&pc, 0, (uint32_t)n_tok); pcu(&pc, 1, (uint32_t)ne); pcu(&pc, 2, (uint32_t)k);
    if (dispatch(v, P_MOE_ROUTER, in, pc, cdiv32((uint32_t)n_tok, 64), 1, 1) != 0)
        return -1;
    memset(&pc, 0, sizeof(pc));
    memset(in, 0, sizeof(in));
    in[1] = bind_arena(v, v->off_counts);
    pcu(&pc, 0, (uint32_t)(ne + 2));
    if (dispatch(v, P_MOE_CLEAR, in, pc, cdiv32((uint32_t)(ne + 2), 64), 1, 1) != 0)
        return -1;
    memset(&pc, 0, sizeof(pc));
    memset(in, 0, sizeof(in));
    in[1] = bind_arena(v, v->off_top_e);
    in[2] = bind_arena(v, v->off_counts);
    pcu(&pc, 0, (uint32_t)total);
    if (dispatch(v, P_MOE_COUNT, in, pc, cdiv32((uint32_t)total, 64), 1, 1) != 0)
        return -1;
    memset(&pc, 0, sizeof(pc));
    memset(in, 0, sizeof(in));
    in[1] = bind_arena(v, v->off_counts);
    in[2] = bind_arena(v, v->off_offsets);
    in[3] = bind_arena(v, v->off_cursor);
    pcu(&pc, 0, (uint32_t)ne);
    if (dispatch(v, P_MOE_PREFIX, in, pc, 1, 1, 1) != 0) return -1;
    memset(&pc, 0, sizeof(pc));
    memset(in, 0, sizeof(in));
    in[1] = bind_arena(v, v->off_top_e);
    in[2] = bind_arena(v, v->off_top_w);
    in[3] = bind_arena(v, v->off_cursor);
    in[4] = bind_arena(v, v->off_ass_tok);
    in[5] = bind_arena(v, v->off_ass_w);
    in[6] = bind_arena(v, v->off_slot_pos);
    pcu(&pc, 0, (uint32_t)total); pcu(&pc, 1, (uint32_t)k);
    if (dispatch(v, P_MOE_SCATTER, in, pc, cdiv32((uint32_t)total, 64), 1, 1) != 0)
        return -1;
    if (rec_gemm(v, &L->sh_gate, (uint32_t)L->sh_gate.rows, v->off_xn, 0,
                 (uint32_t)nembd, v->off_sh_gate, 0, (uint32_t)ff, n_tok, 0) != 0 ||
        rec_gemm(v, &L->sh_up, (uint32_t)L->sh_up.rows, v->off_xn, 0,
                 (uint32_t)nembd, v->off_sh_up, 0, (uint32_t)ff, n_tok, 0) != 0)
        return -1;
    if (rec_silu_mul(v, v->off_sh_gate, v->off_sh_up,
                     (uint32_t)(n_tok * ff), 0) != 0) return -1;
    if (rec_gemm(v, &L->sh_down, (uint32_t)L->sh_down.rows, v->off_sh_gate, 0,
                 (uint32_t)ff, v->off_moe_out, 0, (uint32_t)nembd, n_tok, 0) != 0)
        return -1;
    memset(&pc, 0, sizeof(pc));
    memset(in, 0, sizeof(in));
    in[1] = bind_arena(v, v->off_xn);
    bind_vec(v, L->sh_gate_inp, &in[2]);
    in[3] = bind_arena(v, v->off_moe_out);
    pcu(&pc, 0, (uint32_t)n_tok); pcu(&pc, 1, (uint32_t)nembd);
    if (dispatch(v, P_MOE_SH_GATE, in, pc, (uint32_t)n_tok, 1, 1) != 0)
        return -1;
    return 0;
}

static int rec_moe_part2(q4_vk *v, int l, int n_tok)
{
    const q4_cfg *c = &v->m->cfg;
    const q4_layer *L = &v->m->layers[l];
    int ne = c->n_expert, k = c->expert_used > 32 ? 32 : c->expert_used;
    int nembd = c->n_embd, ff = c->moe_ff;
    int total = n_tok * k;
    uint32_t offsets[257];
    Q4PC pc;
    Q4Bind in[VK_NBUF];
    if (ne > 256) return -1;
    memcpy(offsets, v->amap + v->off_offsets, (size_t)(ne + 1) * sizeof(uint32_t));
    memset(&pc, 0, sizeof(pc));
    memset(in, 0, sizeof(in));
    in[1] = bind_arena(v, v->off_xn);
    in[2] = bind_arena(v, v->off_ass_tok);
    in[3] = bind_arena(v, v->off_exp_x);
    pcu(&pc, 0, (uint32_t)total); pcu(&pc, 1, (uint32_t)nembd);
    if (dispatch(v, P_MOE_GATHER, in, pc,
                 cdiv32((uint32_t)((size_t)total * nembd), 256), 1, 1) != 0)
        return -1;
    for (int e = 0; e < ne; e++) {
        uint32_t start = offsets[e], end = offsets[e + 1];
        if (end <= start) continue;
        uint32_t cnt = end - start;
        q4_mat wg = L->e_gate, wu = L->e_up, wd = L->e_down;
        uint64_t rb_g = q4_row_bytes(wg.type, wg.cols);
        uint64_t rb_d = q4_row_bytes(wd.type, wd.cols);
        wg.p = L->e_gate.p + (size_t)e * (size_t)ff * (size_t)rb_g;
        wg.rows = ff;
        wu.p = L->e_up.p + (size_t)e * (size_t)ff * (size_t)rb_g;
        wu.rows = ff;
        wd.p = L->e_down.p + (size_t)e * (size_t)nembd * (size_t)rb_d;
        wd.rows = nembd;
        if (rec_gemm(v, &wg, (uint32_t)ff,
                     v->off_exp_x, start * (uint32_t)nembd, (uint32_t)nembd,
                     v->off_exp_g, start * (uint32_t)ff, (uint32_t)ff,
                     (int)cnt, 0) != 0 ||
            rec_gemm(v, &wu, (uint32_t)ff,
                     v->off_exp_x, start * (uint32_t)nembd, (uint32_t)nembd,
                     v->off_exp_u, start * (uint32_t)ff, (uint32_t)ff,
                     (int)cnt, 0) != 0)
            return -1;
        if (rec_silu_mul(v, v->off_exp_g, v->off_exp_u,
                         cnt * (uint32_t)ff, start * (uint32_t)ff) != 0)
            return -1;
        if (rec_gemm(v, &wd, (uint32_t)nembd,
                     v->off_exp_g, start * (uint32_t)ff, (uint32_t)ff,
                     v->off_exp_d, start * (uint32_t)nembd, (uint32_t)nembd,
                     (int)cnt, 0) != 0)
            return -1;
    }
    memset(&pc, 0, sizeof(pc));
    memset(in, 0, sizeof(in));
    in[1] = bind_arena(v, v->off_moe_out);
    in[2] = bind_arena(v, v->off_exp_d);
    in[3] = bind_arena(v, v->off_top_w);
    in[4] = bind_arena(v, v->off_slot_pos);
    pcu(&pc, 0, (uint32_t)n_tok); pcu(&pc, 1, (uint32_t)nembd);
    pcu(&pc, 2, (uint32_t)k);
    if (dispatch(v, P_MOE_COMBINE, in, pc,
                 cdiv32((uint32_t)(n_tok * nembd), 256), 1, 1) != 0)
        return -1;
    return 0;
}

static void copy_state_in(q4_vk *v, q4_state *s, int pos_end)
{
    const q4_cfg *c = &v->m->cfg;
    int nqk = c->gdn_qk_heads, nv = c->gdn_v_heads, dk = c->gdn_head_dim;
    int qk_dim = 2 * nqk * dk, v_dim = nv * dk, ch = qk_dim + v_dim;
    int clen = c->gdn_conv, kvd = c->kv_heads * c->head_dim;
    int idim = c->idx_head_dim;
    int block = c->idx_kpool > 0 ? c->idx_kpool : 4;
    int hc_dim = c->hc * c->n_embd;
    memcpy(v->amap + v->off_hist, s->hist, (size_t)v->ctx * sizeof(int));
    for (int l = 0; l < c->n_layer; l++) {
        if (v->m->layers[l].is_linear) {
            size_t sb = (size_t)nv * dk * dk * sizeof(float);
            size_t cb = (size_t)ch * clen * sizeof(float);
            memcpy(v->amap + v->off_gdn_s[l], s->gdn[l].S, sb);
            memcpy(v->amap + v->off_gdn_conv[l], s->gdn[l].conv, cb);
        } else {
            int nblk = s->sa[l].idxpool_nblk;
            int nb_used = pos_end / block + 1;
            if (nb_used > nblk) nb_used = nblk;
            memcpy(v->amap + v->off_sa_k[l], s->sa[l].k,
                   (size_t)pos_end * kvd * sizeof(float));
            memcpy(v->amap + v->off_sa_v[l], s->sa[l].v,
                   (size_t)pos_end * kvd * sizeof(float));
            memcpy(v->amap + v->off_sa_idxk[l], s->sa[l].idxk,
                   (size_t)pos_end * idim * sizeof(float));
            memcpy(v->amap + v->off_sa_pool[l], s->sa[l].idxpool,
                   (size_t)nb_used * idim * sizeof(float));
            uint32_t *ok = (uint32_t *)(v->amap + v->off_sa_ok[l]);
            for (int b = 0; b < nb_used; b++) ok[b] = s->sa[l].idxpool_ok[b] ? 1u : 0u;
        }
    }
    if (s->ple_hist)
        memcpy(v->amap + v->off_ple_hist, s->ple_hist,
               (size_t)Q4_PLE_HIST * hc_dim * sizeof(float));
}

static void copy_state_out(q4_vk *v, q4_state *s, int pos_end)
{
    const q4_cfg *c = &v->m->cfg;
    int nqk = c->gdn_qk_heads, nv = c->gdn_v_heads, dk = c->gdn_head_dim;
    int qk_dim = 2 * nqk * dk, v_dim = nv * dk, ch = qk_dim + v_dim;
    int clen = c->gdn_conv, kvd = c->kv_heads * c->head_dim;
    int idim = c->idx_head_dim;
    int block = c->idx_kpool > 0 ? c->idx_kpool : 4;
    int hc_dim = c->hc * c->n_embd;
    for (int l = 0; l < c->n_layer; l++) {
        if (v->m->layers[l].is_linear) {
            size_t sb = (size_t)nv * dk * dk * sizeof(float);
            size_t cb = (size_t)ch * clen * sizeof(float);
            memcpy(s->gdn[l].S, v->amap + v->off_gdn_s[l], sb);
            memcpy(s->gdn[l].conv, v->amap + v->off_gdn_conv[l], cb);
        } else {
            int nblk = s->sa[l].idxpool_nblk;
            int nb_used = pos_end / block + 1;
            if (nb_used > nblk) nb_used = nblk;
            memcpy(s->sa[l].k, v->amap + v->off_sa_k[l],
                   (size_t)pos_end * kvd * sizeof(float));
            memcpy(s->sa[l].v, v->amap + v->off_sa_v[l],
                   (size_t)pos_end * kvd * sizeof(float));
            memcpy(s->sa[l].idxk, v->amap + v->off_sa_idxk[l],
                   (size_t)pos_end * idim * sizeof(float));
            memcpy(s->sa[l].idxpool, v->amap + v->off_sa_pool[l],
                   (size_t)nb_used * idim * sizeof(float));
            uint32_t *ok = (uint32_t *)(v->amap + v->off_sa_ok[l]);
            for (int b = 0; b < nb_used; b++) s->sa[l].idxpool_ok[b] = (uint8_t)(ok[b] != 0u);
        }
    }
    if (s->ple_hist)
        memcpy(s->ple_hist, v->amap + v->off_ple_hist,
               (size_t)Q4_PLE_HIST * hc_dim * sizeof(float));
}

static int rec_final(q4_vk *v, int n_tok)
{
    const q4_cfg *c = &v->m->cfg;
    const q4_hc *h = &v->m->hc_head;
    int hc = c->hc, nembd = c->n_embd, hc_dim = hc * nembd;
    int rank = h->up.cols, lo_stride = rank + hc;
    Q4PC pc;
    Q4Bind in[VK_NBUF];
    if (rec_rmsnorm(v, v->off_res, (uint32_t)((n_tok - 1) * hc_dim),
                    h->norm, hc, v->off_xn_hc, 0, hc, nembd, c->rms_eps) != 0)
        return -1;
    if (rec_gemm(v, &h->down, (uint32_t)h->down.rows, v->off_xn_hc, 0,
                 (uint32_t)hc_dim, v->off_hc_lo, 0, (uint32_t)lo_stride,
                 1, 0) != 0) return -1;
    memset(&pc, 0, sizeof(pc));
    memset(in, 0, sizeof(in));
    in[1] = bind_arena(v, v->off_hc_lo);
    in[2] = bind_arena(v, v->off_inject);
    pcu(&pc, 0, 1); pcu(&pc, 1, (uint32_t)rank); pcu(&pc, 2, (uint32_t)hc);
    pcf(&pc, 3, 1.0f / (float)hc);
    if (dispatch(v, P_HC_ACT, in, pc, cdiv32((uint32_t)lo_stride, 256), 1, 1) != 0)
        return -1;
    if (rec_gemm(v, &h->up, (uint32_t)h->up.rows, v->off_hc_lo, 0,
                 (uint32_t)lo_stride, v->off_hc_gate, 0, (uint32_t)hc_dim,
                 1, 0) != 0) return -1;
    memset(&pc, 0, sizeof(pc));
    memset(in, 0, sizeof(in));
    in[1] = bind_arena(v, v->off_xn_hc);
    in[2] = bind_arena(v, v->off_hc_gate);
    in[3] = bind_arena(v, v->off_xn);
    pcu(&pc, 0, 1); pcu(&pc, 1, (uint32_t)nembd); pcu(&pc, 2, (uint32_t)hc);
    pcf(&pc, 3, 1.0f / (float)hc);
    if (dispatch(v, P_HC_GATE, in, pc, cdiv32((uint32_t)nembd, 256), 1, 1) != 0)
        return -1;
    return rec_gemm(v, &v->m->lm_head, (uint32_t)v->m->lm_head.rows,
                    v->off_xn, 0, (uint32_t)nembd,
                    v->off_logits, 0, (uint32_t)v->m->lm_head.rows, 1, 0);
}

int q4_vk_prefill_chunk(q4_vk *v, q4_state *s, const int *tokens, int n_tok,
                        int want_logits, q4_prefill_progress_fn progress,
                        void *progress_user)
{
    if (!v || !s || !tokens || n_tok <= 0) return -2;
    const q4_model *m = v->m;
    const q4_cfg *c = &m->cfg;
    int pos0 = s->pos, pos_end;
    if (pos0 + n_tok > s->ctx) return -1;
    if (n_tok > v->max_batch) return -3;
    pos_end = pos0 + n_tok;
    for (int t = 0; t < n_tok; t++) {
        if (tokens[t] < 0 || tokens[t] >= c->vocab) return -2;
        s->hist[pos0 + t] = tokens[t];
    }
    copy_state_in(v, s, pos_end);
    if (cmd_begin(v) != 0) return -1;
    {
        Q4PC pc = {{0}};
        Q4Bind in[VK_NBUF];
        memset(in, 0, sizeof(in));
        uint32_t woff = 0;
        if (bind_weight(v, &m->tok_embd, &in[0], &woff) != 0) return -1;
        in[1] = bind_arena(v, v->off_hist);
        in[2] = bind_arena(v, v->off_res);
        pcu(&pc, 0, (uint32_t)n_tok);
        pcu(&pc, 1, (uint32_t)c->n_embd);
        pcu(&pc, 2, (uint32_t)c->hc);
        pcu(&pc, 3, (uint32_t)m->tok_embd.type);
        pcu(&pc, 4, woff);
        pcu(&pc, 5, (uint32_t)pos0);
        if (dispatch(v, P_EMBED, in, pc, (uint32_t)n_tok, 1, 1) != 0)
            return -1;
    }
    if (cmd_submit_wait(v) != 0) return -1;
    layer_cleanup(v);

    for (int l = 0; l < c->n_layer; l++) {
        const q4_layer *L = &m->layers[l];
        if (l == c->ple_layer) {
            if (cmd_begin(v) != 0) return -1;
            if (rec_ple_select(v, n_tok, pos0) != 0) return -1;
            if (cmd_submit_wait(v) != 0) return -1;
            size_t rb = (size_t)q4_row_bytes(m->ple_table.type, m->ple_table.cols);
            size_t compact_bytes = (size_t)n_tok * (size_t)c->ple_nheads * rb;
            size_t compact_off = (v->stg_off + 255u) & ~(size_t)255u;
            if (compact_off + compact_bytes > v->stg_cap) return -1;
            uint32_t *rows = (uint32_t *)(v->amap + v->off_ple_rows);
            unsigned char *dst = v->stg_map + compact_off;
            for (int t = 0; t < n_tok; t++) {
                for (int hi = 0; hi < c->ple_nheads; hi++) {
                    uint32_t row = rows[(size_t)t * c->ple_nheads + hi];
                    unsigned char *d = dst + ((size_t)t * c->ple_nheads + hi) * rb;
                    if (row < (uint32_t)m->ple_table.rows)
                        memcpy(d, m->ple_table.p + (size_t)row * rb, rb);
                    else
                        memset(d, 0, rb);
                }
            }
            v->stg_off = compact_off + compact_bytes;
            if (cmd_begin(v) != 0) return -1;
            if (rec_ple(v, l, n_tok, pos0, compact_off, compact_bytes) != 0) return -1;
        } else {
            if (cmd_begin(v) != 0) return -1;
        }
        if (rec_hc_mix(v, &L->hc_attn, n_tok) != 0) return -1;
        if (L->is_linear) {
            if (rec_gdn(v, l, n_tok) != 0) return -1;
        } else {
            if (rec_sa(v, l, n_tok, pos0) != 0) return -1;
        }
        if (rec_hc_combine(v, v->off_proj, n_tok) != 0) return -1;
        if (rec_hc_mix(v, &L->hc_ffn, n_tok) != 0) return -1;
        if (rec_moe_part1(v, l, n_tok) != 0) return -1;
        if (cmd_submit_wait(v) != 0) return -1;
        if (cmd_begin(v) != 0) return -1;
        if (rec_moe_part2(v, l, n_tok) != 0) return -1;
        if (rec_hc_combine(v, v->off_moe_out, n_tok) != 0) return -1;
        if (cmd_submit_wait(v) != 0) return -1;
        layer_cleanup(v);
        if (progress) {
            int done = (int)((long long)n_tok * (l + 1) / c->n_layer);
            progress(progress_user, l + 1, c->n_layer, done, n_tok);
        }
    }
    if (want_logits) {
        if (cmd_begin(v) != 0) return -1;
        if (rec_final(v, n_tok) != 0) return -1;
        if (cmd_submit_wait(v) != 0) return -1;
        layer_cleanup(v);
        memcpy(s->logits, v->amap + v->off_logits,
               (size_t)m->lm_head.rows * sizeof(float));
    }
    copy_state_out(v, s, pos_end);
    s->pos = pos_end;
    return 0;
}

#else

int q4_vk_init(q4_vk **out, const q4_model *m, int ctx, int max_batch,
               char *err, size_t errlen)
{
    (void)out; (void)m; (void)ctx; (void)max_batch;
    if (err && errlen) snprintf(err, errlen, "qwen4 was built without Vulkan (use qwen4-vk)");
    return -1;
}
void q4_vk_free(q4_vk *v) { (void)v; }
int q4_vk_prefill_chunk(q4_vk *v, q4_state *s, const int *tokens, int n_tok,
                        int want_logits, q4_prefill_progress_fn progress,
                        void *progress_user)
{
    (void)v; (void)s; (void)tokens; (void)n_tok; (void)want_logits;
    (void)progress; (void)progress_user;
    return -2;
}

#endif
