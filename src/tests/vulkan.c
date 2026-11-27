#include <vulkan/vulkan.h>

#include "gpu_tests.h"
#include "vulkan/command.h"
#include "vulkan/gpu.h"

#include <libplacebo/renderer.h>
#include <libplacebo/vulkan.h>
#include <libplacebo/shaders/sampling.h>

#ifdef VK_KHR_cooperative_matrix
static bool vulkan_has_extension(pl_vulkan vk, const char *name)
{
    for (int i = 0; i < vk->num_extensions; i++) {
        if (strcmp(vk->extensions[i], name) == 0)
            return true;
    }
    return false;
}

static const VkPhysicalDeviceCooperativeMatrixFeaturesKHR *
cooperative_matrix_features(pl_vulkan vk)
{
    for (const VkBaseInStructure *feature = (const void *) vk->features;
         feature; feature = feature->pNext)
    {
        if (feature->sType ==
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR)
            return (const void *) feature;
    }
    return NULL;
}

static void cooperative_matrix_tests(pl_vulkan vk)
{
    const VkPhysicalDeviceCooperativeMatrixFeaturesKHR *features =
        cooperative_matrix_features(vk);
    const bool enabled = vulkan_has_extension(
        vk, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) &&
        features && features->cooperativeMatrix;

    if (!enabled) {
        REQUIRE(!vk->cooperative_matrices);
        REQUIRE(!vk->num_cooperative_matrices);
        return;
    }

    REQUIRE(vk->cooperative_matrices);
    REQUIRE(vk->num_cooperative_matrices > 0);
    for (int i = 0; i < vk->num_cooperative_matrices; i++) {
        const struct pl_vulkan_cooperative_matrix *matrix =
            &vk->cooperative_matrices[i];
        REQUIRE(matrix->m > 0);
        REQUIRE(matrix->n > 0);
        REQUIRE(matrix->k > 0);
        REQUIRE(matrix->stages != 0);
    }
}
#endif

// Exercise producer-complete imports without requiring a capture device. The
// producer uses the same GPU allocation but explicitly hands ownership away;
// this proves buffer data and ownership transitions, not V4L2 driver interop.
static void vulkan_buffer_import_tests(pl_vulkan vk,
                                      enum pl_handle_type handle_type,
                                      uint32_t external_qf)
{
    pl_gpu gpu = vk->gpu;
    if (handle_type != PL_HANDLE_DMA_BUF) {
        printf("skipping buffer import 0x%x: allocator has no implementation\n",
               handle_type);
        return;
    }
    if (!(gpu->export_caps.buf & handle_type) ||
        !(gpu->import_caps.buf & handle_type)) {
        printf("skipping buffer import 0x%x: device capability unavailable\n",
               handle_type);
        return;
    }

    if (external_qf == VK_QUEUE_FAMILY_FOREIGN_EXT) {
        bool enabled = false;
        for (int i = 0; i < vk->num_extensions; i++)
            enabled |= strcmp(vk->extensions[i], VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME) == 0;
        if (!enabled) {
            printf("skipping FOREIGN ownership: extension not enabled\n");
            return;
        }
    }

    printf("testing externally owned buffer 0x%x, owner 0x%x\n",
           handle_type, external_qf);
    uint32_t expected[256], actual[256];
    pl_buf source = pl_buf_create(gpu, pl_buf_params(
        .size = sizeof(expected),
        .storable = true,
        .host_writable = true,
        .export_handle = handle_type,
    ));
    REQUIRE(source);
    struct pl_buf_vk *source_vk = PL_PRIV(source);
    REQUIRE_CMP(source_vk->external_qf, ==, VK_QUEUE_FAMILY_EXTERNAL, "u");
    source_vk->external_qf = external_qf;

    struct pl_buf_params params = *pl_buf_params(
        .size = sizeof(expected),
        .storable = true,
        .import_handle = handle_type,
        .shared_mem = source->shared_mem,
    );
    pl_buf imported = pl_vulkan_buf_import(gpu, &params, external_qf);
    REQUIRE(imported);
    struct pl_buf_vk *imported_vk = PL_PRIV(imported);
    REQUIRE(imported_vk->exported); // first use must acquire, too
    REQUIRE_CMP(imported_vk->external_qf, ==, external_qf, "u");

    pl_buf readback = pl_buf_create(gpu, pl_buf_params(
        .size = sizeof(expected),
        .host_readable = true,
    ));
    REQUIRE(readback);
    for (int cycle = 0; cycle < 4; cycle++) {
        for (int i = 0; i < PL_ARRAY_SIZE(expected); i++)
            expected[i] = 0x12345678u ^ (cycle * 333 + i * 113);

        pl_buf_write(gpu, source, 0, expected, sizeof(expected));
        REQUIRE(pl_buf_export(gpu, source));
        pl_gpu_finish(gpu); // synchronous producer-complete test fixture only
        REQUIRE(!pl_buf_poll(gpu, source, 0));

        // A partial first read still acquires ownership for the full buffer.
        pl_buf_copy(gpu, readback, 16, imported, 16, 100);
        REQUIRE(!imported_vk->exported);
        pl_buf_copy(gpu, readback, 0, imported, 0, sizeof(expected));
        REQUIRE(pl_buf_export(gpu, imported));
        REQUIRE(pl_buf_export(gpu, imported)); // harmless repeated export
        REQUIRE(imported_vk->exported);
        pl_gpu_finish(gpu);
        REQUIRE(!pl_buf_poll(gpu, imported, 0));
        REQUIRE(pl_buf_read(gpu, readback, 0, actual, sizeof(actual)));
        REQUIRE(memcmp(actual, expected, sizeof(actual)) == 0);
    }

    pl_buf_destroy(gpu, &readback);
    pl_buf_destroy(gpu, &imported);
    pl_buf_destroy(gpu, &source);
    REQUIRE(!pl_gpu_is_failed(gpu));
}

static void vulkan_buffer_import_rejections(pl_vulkan vk)
{
    pl_gpu gpu = vk->gpu;
    struct pl_buf_params params = *pl_buf_params(.size = 64);
    REQUIRE(!pl_vulkan_buf_import(gpu, &params, VK_QUEUE_FAMILY_EXTERNAL));
    params.import_handle = PL_HANDLE_HOST_PTR;
    REQUIRE(!pl_vulkan_buf_import(gpu, &params, VK_QUEUE_FAMILY_EXTERNAL));
    params.import_handle = PL_HANDLE_FD;
    REQUIRE(!pl_vulkan_buf_import(gpu, &params, VK_QUEUE_FAMILY_EXTERNAL));
    params.import_handle = PL_HANDLE_DMA_BUF;
    REQUIRE(!pl_vulkan_buf_import(gpu, &params, VK_QUEUE_FAMILY_IGNORED));
    params.initial_data = &params;
    REQUIRE(!pl_vulkan_buf_import(gpu, &params, VK_QUEUE_FAMILY_EXTERNAL));
    params.initial_data = NULL;
    params.export_handle = PL_HANDLE_FD;
    REQUIRE(!pl_vulkan_buf_import(gpu, &params, VK_QUEUE_FAMILY_EXTERNAL));
    params.export_handle = 0;
    params.import_handle = PL_HANDLE_FD | PL_HANDLE_DMA_BUF;
    REQUIRE(!pl_vulkan_buf_import(gpu, &params, VK_QUEUE_FAMILY_EXTERNAL));
    REQUIRE(!pl_vulkan_buf_import(NULL, &params, VK_QUEUE_FAMILY_EXTERNAL));
    REQUIRE(!pl_vulkan_buf_import(gpu, NULL, VK_QUEUE_FAMILY_EXTERNAL));
}

static void vulkan_interop_tests(pl_vulkan pl_vk,
                                 enum pl_handle_type handle_type,
                                 bool buffer_only)
{
    pl_gpu gpu = pl_vk->gpu;
    printf("testing vulkan interop for handle type 0x%x\n", handle_type);
    vulkan_buffer_import_tests(pl_vk, handle_type, VK_QUEUE_FAMILY_EXTERNAL);
    vulkan_buffer_import_tests(pl_vk, handle_type, VK_QUEUE_FAMILY_FOREIGN_EXT);
    if (buffer_only)
        return;

    if (gpu->export_caps.buf & handle_type) {
        pl_buf buf = pl_buf_create(gpu, pl_buf_params(
            .size = 1024,
            .export_handle = handle_type,
        ));

        REQUIRE(buf);
        REQUIRE_HANDLE(buf->shared_mem, handle_type);
        REQUIRE_CMP(buf->shared_mem.size, >=, buf->params.size, "zu");
        REQUIRE(pl_buf_export(gpu, buf));
        pl_buf_destroy(gpu, &buf);
    }

    pl_fmt fmt = pl_find_fmt(gpu, PL_FMT_UNORM, 1, 0, 0, PL_FMT_CAP_BLITTABLE);
    if (!fmt)
        return;

    if (handle_type == PL_HANDLE_DMA_BUF && !fmt->num_modifiers)
        return;

    // Test interop API
    if (gpu->export_caps.tex & handle_type) {
        VkSemaphore sem = pl_vulkan_sem_create(gpu, pl_vulkan_sem_params(
            .type           = VK_SEMAPHORE_TYPE_TIMELINE,
            .initial_value  = 0,
        ));

        pl_tex tex = pl_tex_create(gpu, pl_tex_params(
            .w              = 32,
            .h              = 32,
            .format         = fmt,
            .blit_dst       = true,
            .export_handle  = handle_type,
        ));

        REQUIRE(sem);
        REQUIRE(tex);

        REQUIRE(pl_vulkan_hold_ex(gpu, pl_vulkan_hold_params(
            .tex            = tex,
            .layout         = VK_IMAGE_LAYOUT_GENERAL,
            .qf             = VK_QUEUE_FAMILY_EXTERNAL,
            .semaphore      = { sem, 1 },
        )));

        pl_vulkan_release_ex(gpu, pl_vulkan_release_params(
            .tex            = tex,
            .layout         = VK_IMAGE_LAYOUT_GENERAL,
            .qf             = VK_QUEUE_FAMILY_EXTERNAL,
            .semaphore      = { sem, 1 },
        ));

        pl_tex_clear(gpu, tex, (float[4]){0});
        pl_gpu_finish(gpu);
        REQUIRE(!pl_tex_poll(gpu, tex, 0));

        pl_vulkan_sem_destroy(gpu, &sem);
        pl_tex_destroy(gpu, &tex);
    }
}

static void vulkan_swapchain_tests(pl_vulkan vk, VkSurfaceKHR surf)
{
    if (!surf)
        return;

    printf("testing vulkan swapchain\n");
    pl_gpu gpu = vk->gpu;
    pl_swapchain sw;
    sw = pl_vulkan_create_swapchain(vk, pl_vulkan_swapchain_params(
        .surface = surf,
    ));
    REQUIRE(sw);

#ifndef _WIN32
    REQUIRE(pl_vulkan_swapchain_set_exclusive_target(sw, NULL) ==
            VK_ERROR_EXTENSION_NOT_PRESENT);
#endif

    // Attempt actually initializing the swapchain
    int w = 640, h = 480;
    REQUIRE(pl_swapchain_resize(sw, &w, &h));

    if (pl_swapchain_can_cancel_frame(sw)) {
        REQUIRE(pl_swapchain_cancel_frame(sw) == PL_SWAPCHAIN_CANCEL_NO_FRAME);
        for (int i = 0; i < 12; i++) {
            struct pl_swapchain_frame frame;
            REQUIRE(pl_swapchain_start_frame(sw, &frame));
            if (i % 2 && frame.fbo->params.blit_dst)
                pl_tex_clear(gpu, frame.fbo, (float[4]){0});
            REQUIRE(pl_swapchain_cancel_frame(sw) == PL_SWAPCHAIN_CANCELLED);
            REQUIRE(pl_swapchain_cancel_frame(sw) == PL_SWAPCHAIN_CANCEL_NO_FRAME);
        }
        REQUIRE(pl_swapchain_resize(sw, &w, &h));
    }

    uint32_t feedback_caps = pl_swapchain_get_present_feedback_capabilities(sw);
    REQUIRE(!(feedback_caps & ~PL_SWAPCHAIN_PRESENT_STAGE_FIRST_PIXEL_OUT));

    for (int i = 0; i < 10; i++) {
        struct pl_swapchain_frame frame;
        REQUIRE(pl_swapchain_start_frame(sw, &frame));
        if (frame.fbo->params.blit_dst)
            pl_tex_clear(gpu, frame.fbo, (float[4]){0});

        // TODO: test this with an actual pl_renderer instance
        struct pl_frame target;
        pl_frame_from_swapchain(&target, &frame);

        if (i == 0) {
            enum pl_swapchain_submit_result result = pl_swapchain_submit_frame_ex(sw,
                &(struct pl_swapchain_submit_params) {
                    .token = 42,
                    .feedback_stages = PL_SWAPCHAIN_PRESENT_STAGE_FIRST_PIXEL_OUT,
                });
            if (feedback_caps & PL_SWAPCHAIN_PRESENT_STAGE_FIRST_PIXEL_OUT)
                REQUIRE_CMP(result, ==, PL_SWAPCHAIN_SUBMITTED_TRACKED, "d");
            else
                REQUIRE_CMP(result, ==, PL_SWAPCHAIN_SUBMITTED_UNTRACKED, "d");
        } else {
            REQUIRE(pl_swapchain_submit_frame(sw));
        }
        pl_swapchain_swap_buffers(sw);

        struct pl_swapchain_present_feedback feedback[2];
        int num_feedback = pl_swapchain_poll_present_feedback(sw, feedback,
                                                               PL_ARRAY_SIZE(feedback));
        REQUIRE_CMP(num_feedback, >=, 0, "d");
        for (int n = 0; n < num_feedback; n++)
            REQUIRE_CMP(feedback[n].status, ==,
                        PL_SWAPCHAIN_PRESENT_FEEDBACK_COMPLETED, "d");
        if (!(feedback_caps & PL_SWAPCHAIN_PRESENT_STAGE_FIRST_PIXEL_OUT))
            REQUIRE_CMP(num_feedback, ==, 0, "d");

        // Try resizing the swapchain in the middle of rendering
        if (i == 5) {
            w = 320;
            h = 240;
            REQUIRE(pl_swapchain_resize(sw, &w, &h));
        }
    }

    pl_swapchain_destroy(&sw);
}

// Queue submissions made through the context, counted to prove that a path
// never splits the command stream.
static PFN_vkQueueSubmit counted_submit;
static PFN_vkQueueSubmit2KHR counted_submit2;
static int submissions;

static VKAPI_ATTR VkResult VKAPI_CALL count_submit(VkQueue queue, uint32_t count,
    const VkSubmitInfo *info, VkFence fence)
{
    submissions++;
    return counted_submit(queue, count, info, fence);
}

static VKAPI_ATTR VkResult VKAPI_CALL count_submit2(VkQueue queue, uint32_t count,
    const VkSubmitInfo2 *info, VkFence fence)
{
    submissions++;
    return counted_submit2(queue, count, info, fence);
}

static void count_submissions(pl_gpu gpu, bool enable)
{
    struct vk_ctx *vk = ((struct pl_vk *) PL_PRIV(gpu))->vk;
    if (!enable && !counted_submit && !counted_submit2)
        return;
    if (enable) {
        counted_submit = vk->QueueSubmit;
        counted_submit2 = vk->QueueSubmit2KHR;
        vk->QueueSubmit = counted_submit ? count_submit : NULL;
        vk->QueueSubmit2KHR = counted_submit2 ? count_submit2 : NULL;
    } else {
        vk->QueueSubmit = counted_submit;
        vk->QueueSubmit2KHR = counted_submit2;
        counted_submit = NULL;
        counted_submit2 = NULL;
    }
}

static void profile_samples_cb(void *priv, const struct pl_dispatch_info *info)
{
    *(int *) priv += info->num_sections;
}

// Collecting shader-section samples checks its result buffers without
// submitting queued commands. A host-signalled semaphore keeps the first
// frame's result buffer busy, and a recorded clear leaves a queued command.
static void vulkan_profile_submission_tests(pl_vulkan vk)
{
    pl_gpu gpu = vk->gpu;
    if (!gpu->glsl.fragment_stores || gpu->limits.max_ssbo_size < 32768 ||
        !(gpu->glsl.shader_clock_subgroup || gpu->glsl.shader_clock_device))
    {
        printf("Skipping profile submission tests: shader clocks unavailable\n");
        return;
    }
    PFN_vkSignalSemaphore SignalSemaphore = (PFN_vkSignalSemaphore)
        vk->get_proc_addr(vk->instance, "vkSignalSemaphore");
    REQUIRE(SignalSemaphore);
    pl_fmt fmt = pl_find_named_fmt(gpu, "rgba8");
    pl_tex target = pl_tex_create(gpu, pl_tex_params(
        .w = 8, .h = 8, .format = fmt, .renderable = true,
    ));
    pl_tex gate = pl_tex_create(gpu, pl_tex_params(
        .w = 8, .h = 8, .format = fmt, .sampleable = true, .blit_dst = true,
    ));
    pl_tex queued = pl_tex_create(gpu, pl_tex_params(
        .w = 8, .h = 8, .format = fmt, .blit_dst = true,
    ));
    VkSemaphore sem = pl_vulkan_sem_create(gpu, pl_vulkan_sem_params(
        .type = VK_SEMAPHORE_TYPE_TIMELINE,
    ));
    REQUIRE(target && gate && queued && sem);
    pl_tex_clear(gpu, gate, (float[4]){0});
    // Libplacebo's next use of `gate` waits for value 2, signalled by the host.
    REQUIRE(pl_vulkan_hold_ex(gpu, pl_vulkan_hold_params(
        .tex = gate, .layout = VK_IMAGE_LAYOUT_GENERAL,
        .qf = VK_QUEUE_FAMILY_IGNORED, .semaphore = { sem, 1 },
    )));
    pl_vulkan_release_ex(gpu, pl_vulkan_release_params(
        .tex = gate, .layout = VK_IMAGE_LAYOUT_GENERAL,
        .qf = VK_QUEUE_FAMILY_IGNORED, .semaphore = { sem, 2 },
    ));
    int samples = 0;
    pl_dispatch dp = pl_dispatch_create(gpu->log, gpu);
    pl_dispatch_profile(dp, true);
    pl_dispatch_callback(dp, &samples, profile_samples_cb);
    for (int frame = 0; frame < 3; frame++) {
        if (frame == 1)
            pl_tex_clear(gpu, queued, (float[4]){0}); // recorded, not submitted
        if (frame == 2) {
            REQUIRE(SignalSemaphore(vk->device, &(VkSemaphoreSignalInfo) {
                .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
                .semaphore = sem, .value = 2,
            }) == VK_SUCCESS);
            pl_gpu_finish(gpu); // test-only: the earlier results are complete
        }
        pl_shader sh = pl_dispatch_begin(dp);
        unsigned scope = pl_shader_profile_begin(sh, "gate");
        pl_shader_sample_direct(sh, pl_sample_src(.tex = gate));
        pl_shader_profile_end(sh, scope);
        submissions = 0;
        count_submissions(gpu, true);
        REQUIRE(pl_dispatch_finish(dp, pl_dispatch_params(.shader = &sh, .target = target)));
        count_submissions(gpu, false);
        // Every pass run submits its own command once. Frame 1 finds frame 0's
        // result buffer busy and must not submit the queued clear for it.
        if (frame == 1)
            REQUIRE_CMP(submissions, ==, 1, "d");
        if (frame == 2)
            REQUIRE(samples > 0); // completed results are still collected
    }
    pl_gpu_finish(gpu);
    pl_dispatch_destroy(&dp);
    pl_vulkan_sem_destroy(gpu, &sem);
    pl_tex_destroy(gpu, &queued);
    pl_tex_destroy(gpu, &gate);
    pl_tex_destroy(gpu, &target);
}

#define TRACE_EVENTS 256
struct command_trace_log {
    int num;
    struct pl_vulkan_command_trace events[TRACE_EVENTS];
};

static void record_command(void *priv, const struct pl_vulkan_command_trace *event)
{
    struct command_trace_log *log = priv;
    REQUIRE(log->num < TRACE_EVENTS);
    log->events[log->num] = *event;
    log->events[log->num].waits = log->events[log->num].signals = NULL;
    log->num++;
}

// Every traced submission reports its queue lock, submission and completion in
// that order, under one unique id. Disabling the trace stops all events.
static void vulkan_command_trace_tests(pl_vulkan vk)
{
    pl_gpu gpu = vk->gpu;
    pl_tex tex = pl_tex_create(gpu, pl_tex_params(
        .w = 8, .h = 8, .format = pl_find_named_fmt(gpu, "rgba8"), .blit_dst = true,
    ));
    REQUIRE(tex);
    pl_gpu_finish(gpu); // no untraced command is still pending
    static struct command_trace_log log;
    log.num = 0;
    pl_vulkan_set_command_trace(vk, record_command, &log);
    for (int i = 0; i < 3; i++) {
        pl_tex_clear(gpu, tex, (float[4]) {0});
        pl_gpu_finish(gpu);
    }
    pl_vulkan_set_command_trace(vk, NULL, NULL);
    const int traced = log.num;
    pl_tex_clear(gpu, tex, (float[4]) {0});
    pl_gpu_finish(gpu);
    REQUIRE_CMP(log.num, ==, traced, "d");

    static const enum pl_vulkan_command_trace_phase order[] = {
        PL_VULKAN_COMMAND_QUEUE_LOCK_BEGIN, PL_VULKAN_COMMAND_QUEUE_LOCK_END,
        PL_VULKAN_COMMAND_SUBMIT_BEGIN, PL_VULKAN_COMMAND_SUBMIT_END,
        PL_VULKAN_COMMAND_COMPLETE,
    };
    int traced_submissions = 0;
    uint64_t last_id = 0;
    for (int i = 0; i < log.num; i++) {
        const struct pl_vulkan_command_trace *e = &log.events[i];
        REQUIRE(e->device == vk->device && e->queue && e->command_buffer);
        if (e->phase != PL_VULKAN_COMMAND_QUEUE_LOCK_BEGIN)
            continue;
        // Each submission's events follow in order; nothing else interleaves
        // on this single-threaded caller.
        REQUIRE(e->submission_id > last_id);
        last_id = e->submission_id;
        REQUIRE(i + (int) PL_ARRAY_SIZE(order) <= log.num);
        for (int k = 0; k < PL_ARRAY_SIZE(order); k++) {
            const struct pl_vulkan_command_trace *f = &log.events[i + k];
            REQUIRE_CMP(f->phase, ==, order[k], "d");
            REQUIRE(f->submission_id == e->submission_id);
            REQUIRE(f->command_buffer == e->command_buffer);
            if (order[k] == PL_VULKAN_COMMAND_SUBMIT_BEGIN)
                REQUIRE(f->num_signals >= 1); // the command's own timeline
            if (order[k] == PL_VULKAN_COMMAND_SUBMIT_END ||
                order[k] == PL_VULKAN_COMMAND_COMPLETE)
                REQUIRE(f->result == VK_SUCCESS);
        }
        traced_submissions++;
        i += PL_ARRAY_SIZE(order) - 1;
    }
    REQUIRE_CMP(traced_submissions, >=, 3, "d");
    REQUIRE_CMP(traced_submissions * (int) PL_ARRAY_SIZE(order), ==, log.num, "d");
    pl_tex_destroy(gpu, &tex);
}

static bool has_extension(pl_vulkan vk, const char *name)
{
    for (int i = 0; i < vk->num_extensions; i++) {
        if (!strcmp(vk->extensions[i], name))
            return true;
    }
    return false;
}

// Swapchain maintenance follows the enabled instance extensions the caller
// declares: optional maintenance is skipped without its instance dependencies,
// and required maintenance without them fails creation.
static void vulkan_instance_extension_tests(pl_log log, pl_vk_inst inst, VkPhysicalDevice dev)
{
    const struct pl_vulkan_params base = *pl_vulkan_params(
        .instance = inst->instance, .get_proc_addr = inst->get_proc_addr,
        .device = dev,
    );
    // Only VK_KHR_surface: no surface maintenance or surface capabilities 2.
    const char *surface_only[] = { VK_KHR_SURFACE_EXTENSION_NAME };
    pl_vulkan vk = pl_vulkan_create_with_instance_extensions(log, &base, surface_only, 1);
    REQUIRE(vk);
    REQUIRE(!has_extension(vk, VK_KHR_SWAPCHAIN_MAINTENANCE_1_EXTENSION_NAME));
    REQUIRE(!has_extension(vk, VK_EXT_SWAPCHAIN_MAINTENANCE_1_EXTENSION_NAME));
    pl_vulkan_destroy(&vk);
    vk = pl_vulkan_create_with_instance_extensions(log, &base, NULL, 0);
    REQUIRE(vk);
    REQUIRE(!has_extension(vk, VK_KHR_SWAPCHAIN_MAINTENANCE_1_EXTENSION_NAME));
    REQUIRE(!has_extension(vk, VK_EXT_SWAPCHAIN_MAINTENANCE_1_EXTENSION_NAME));
    pl_vulkan_destroy(&vk);

    const char *const required[] = {
        VK_KHR_SWAPCHAIN_MAINTENANCE_1_EXTENSION_NAME,
        VK_EXT_SWAPCHAIN_MAINTENANCE_1_EXTENSION_NAME,
    };
    for (int i = 0; i < PL_ARRAY_SIZE(required); i++) {
        struct pl_vulkan_params params = base;
        params.extensions = &required[i];
        params.num_extensions = 1;
        REQUIRE(!pl_vulkan_create_with_instance_extensions(log, &params, surface_only, 1));
    }

    // The instance's actual list is accepted as given.
    vk = pl_vulkan_create_with_instance_extensions(log, &base,
        inst->extensions, inst->num_extensions);
    REQUIRE(vk);
    pl_vulkan_destroy(&vk);
}

int main(int argc, char **argv)
{
    const bool buffer_only = argc == 2 && !strcmp(argv[1], "--buffer-interop");
    pl_log log = pl_test_logger();
    pl_vk_inst inst = pl_vk_inst_create(log, pl_vk_inst_params(
        .debug = true,
        .debug_extra = false,
        .get_proc_addr = vkGetInstanceProcAddr,
        .opt_extensions = (const char *[]){
            VK_KHR_SURFACE_EXTENSION_NAME,
            VK_EXT_HEADLESS_SURFACE_EXTENSION_NAME,
        },
        .num_opt_extensions = 2,
    ));

    if (!inst)
        return SKIP;

    PL_VK_LOAD_FUN(inst->instance, EnumeratePhysicalDevices, inst->get_proc_addr);
    PL_VK_LOAD_FUN(inst->instance, GetPhysicalDeviceProperties, inst->get_proc_addr);

    uint32_t num = 0;
    EnumeratePhysicalDevices(inst->instance, &num, NULL);
    if (!num)
        return SKIP;

    VkPhysicalDevice *devices = calloc(num, sizeof(*devices));
    if (!devices)
        return 1;
    EnumeratePhysicalDevices(inst->instance, &num, devices);

    VkSurfaceKHR surf = VK_NULL_HANDLE;

    PL_VK_LOAD_FUN(inst->instance, CreateHeadlessSurfaceEXT, inst->get_proc_addr);
    // A headless surface belongs to the instance, but several Vulkan ICDs do
    // not safely handle surface queries when physical devices from multiple
    // ICDs share that instance. Keep the all-device coverage below free of
    // WSI, and exercise WSI whenever the loader exposes a single device. A
    // multi-GPU host can cover each WSI implementation by running this test
    // once per ICD via VK_DRIVER_FILES.
    if (CreateHeadlessSurfaceEXT && !buffer_only && num == 1) {
        VkHeadlessSurfaceCreateInfoEXT info = {
            .sType = VK_STRUCTURE_TYPE_HEADLESS_SURFACE_CREATE_INFO_EXT,
        };

        VkResult res = CreateHeadlessSurfaceEXT(inst->instance, &info, NULL, &surf);
        REQUIRE_CMP(res, ==, VK_SUCCESS, "u");
    }

    // Make sure choosing any device works
    VkPhysicalDevice dev;
    dev = pl_vulkan_choose_device(log, pl_vulkan_device_params(
        .instance = inst->instance,
        .get_proc_addr = inst->get_proc_addr,
        .allow_software = true,
        .surface = surf,
    ));
    if (!dev)
        return SKIP;

    // Test all attached devices
    for (int i = 0; i < num; i++) {
        VkPhysicalDeviceProperties props = {0};
        GetPhysicalDeviceProperties(devices[i], &props);
#ifndef CI_ALLOW_SW
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU && !buffer_only) {
            printf("Skipping device %d: %s\n", i, props.deviceName);
            continue;
        }
#endif
        printf("Testing device %d: %s\n", i, props.deviceName);

        // Make sure we can choose this device by name
        dev = pl_vulkan_choose_device(log, pl_vulkan_device_params(
            .instance = inst->instance,
            .get_proc_addr = inst->get_proc_addr,
            .device_name = props.deviceName,
        ));
        REQUIRE_CMP(dev, ==, devices[i], "p");

        struct pl_vulkan_params params = *pl_vulkan_params(
            .instance = inst->instance,
            .get_proc_addr = inst->get_proc_addr,
            .device = devices[i],
            .queue_count = 8, // test inter-queue stuff
            .surface = surf,
        );

        pl_vulkan vk = pl_vulkan_create(log, &params);
        if (!vk)
            continue;

#ifdef VK_KHR_cooperative_matrix
        cooperative_matrix_tests(vk);
#endif
        vulkan_buffer_import_rejections(vk);
        if (!buffer_only) {
            vulkan_command_trace_tests(vk);
            vulkan_profile_submission_tests(vk);
            gpu_shader_tests(vk->gpu);
            if (surf)
                vulkan_swapchain_tests(vk, surf);
        }

        // Print heap statistics
        pl_vk_print_heap(vk->gpu, PL_LOG_DEBUG);

        // Test importing this context via the vulkan interop API
        pl_vulkan vk2 = pl_vulkan_import(log, pl_vulkan_import_params(
            .instance = vk->instance,
            .get_proc_addr = inst->get_proc_addr,
            .phys_device = vk->phys_device,
            .device = vk->device,

            .extensions = vk->extensions,
            .num_extensions = vk->num_extensions,
            .features = vk->features,
            .queue_graphics = vk->queue_graphics,
            .queue_compute = vk->queue_compute,
            .queue_transfer = vk->queue_transfer,
        ));
        REQUIRE(vk2);
#ifdef VK_KHR_cooperative_matrix
        cooperative_matrix_tests(vk2);
        REQUIRE_CMP(vk2->num_cooperative_matrices, ==,
                    vk->num_cooperative_matrices, "d");
        REQUIRE_MEMEQ(vk2->cooperative_matrices, vk->cooperative_matrices,
                      vk->num_cooperative_matrices *
                      sizeof(*vk->cooperative_matrices));
#endif
        pl_vulkan_destroy(&vk2);

        // Run these tests last because they disable some validation layers
#ifdef PL_HAVE_UNIX
        vulkan_interop_tests(vk, PL_HANDLE_FD, buffer_only);
        vulkan_interop_tests(vk, PL_HANDLE_DMA_BUF, buffer_only);
#endif
#ifdef PL_HAVE_WIN32
        vulkan_interop_tests(vk, PL_HANDLE_WIN32, buffer_only);
        vulkan_interop_tests(vk, PL_HANDLE_WIN32_KMT, buffer_only);
#endif
        if (!buffer_only)
            gpu_interop_tests(vk->gpu);
        pl_vulkan_destroy(&vk);

        // Re-run the same export/import tests with async queues disabled
        params.async_compute = false;
        params.async_transfer = false;
        vk = pl_vulkan_create(log, &params);
        REQUIRE(vk); // it succeeded the first time

#ifdef PL_HAVE_UNIX
        vulkan_interop_tests(vk, PL_HANDLE_FD, buffer_only);
        vulkan_interop_tests(vk, PL_HANDLE_DMA_BUF, buffer_only);
#endif
#ifdef PL_HAVE_WIN32
        vulkan_interop_tests(vk, PL_HANDLE_WIN32, buffer_only);
        vulkan_interop_tests(vk, PL_HANDLE_WIN32_KMT, buffer_only);
#endif
        if (!buffer_only)
            gpu_interop_tests(vk->gpu);
        pl_vulkan_destroy(&vk);

        if (!buffer_only)
            vulkan_instance_extension_tests(log, inst, devices[i]);

        // Reduce log spam after first tested device
        pl_log_level_update(log, PL_LOG_INFO);
    }

    if (surf)
        vkDestroySurfaceKHR(inst->instance, surf, NULL);
    pl_vk_inst_destroy(&inst);
    pl_log_destroy(&log);
    free(devices);
}
