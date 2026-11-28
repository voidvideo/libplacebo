#include "utils.h"
#include <libplacebo/vulkan.h>
#include <libplacebo/renderer.h>
#include <libplacebo/shaders/custom.h>

// The MAPPED stage follows the color-mapping chain and precedes PRE_OUTPUT.
struct order_log {
    enum pl_hook_stage stages[16];
    int count;
};

static void record(void *priv, enum pl_hook_stage stage)
{
    struct order_log *log = priv;
    REQUIRE(log->count < PL_ARRAY_SIZE(log->stages));
    log->stages[log->count++] = stage;
}

static struct pl_hook_res color_passthrough(void *priv, const struct pl_hook_params *params)
{
    record(priv, params->stage);
    REQUIRE(params->sh);
    return (struct pl_hook_res) {
        .output = PL_HOOK_SIG_COLOR,
        .sh = params->sh,
        .repr = params->repr,
        .color = params->color,
        .components = params->components,
        .rect = params->rect,
    };
}

// A texture-input hook may return its input texture unchanged.
static struct pl_hook_res texture_passthrough(void *priv, const struct pl_hook_params *params)
{
    record(priv, params->stage);
    REQUIRE(params->tex);
    return (struct pl_hook_res) {
        .output = PL_HOOK_SIG_TEX,
        .tex = params->tex,
        .repr = params->repr,
        .color = params->color,
        .components = params->components,
        .rect = params->rect,
    };
}

static void check_pixels(pl_gpu gpu, pl_tex tex, const float expected[4])
{
    float got[4 * 4 * 4];
    REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(.tex = tex, .ptr = got)));
    for (int i = 0; i < 16; i++) {
        for (int c = 0; c < 4; c++)
            REQUIRE_FEQ(got[4 * i + c], expected[c], 1e-3);
    }
}

static struct pl_hook_res observe(void *priv, const struct pl_hook_params *params)
{
    record(priv, params->stage);
    return (struct pl_hook_res) {0};
}

static int position(const struct order_log *log, enum pl_hook_stage stage)
{
    int found = -1;
    for (int i = 0; i < log->count; i++) {
        if (log->stages[i] == stage) {
            REQUIRE(found < 0);
            found = i;
        }
    }
    REQUIRE(found >= 0);
    return found;
}

static void check_order(const struct order_log *log)
{
    REQUIRE_CMP(position(log, PL_HOOK_TONE_MAP), <, position(log, PL_HOOK_GAMUT_MAP), "d");
    REQUIRE_CMP(position(log, PL_HOOK_GAMUT_MAP), <, position(log, PL_HOOK_COLOR_CONVERT), "d");
    REQUIRE_CMP(position(log, PL_HOOK_COLOR_CONVERT), <, position(log, PL_HOOK_MAPPED), "d");
    REQUIRE_CMP(position(log, PL_HOOK_MAPPED), <, position(log, PL_HOOK_PRE_OUTPUT), "d");
}

int main(void)
{
    REQUIRE(!pl_hook_stage_resizable(PL_HOOK_MAPPED));
    pl_log log = pl_test_logger();
    pl_vulkan vk = pl_vulkan_create(log, pl_vulkan_params(
        .allow_software = true,
        .instance_params = pl_vk_inst_params(.debug = true),
    ));
    if (!vk)
        return SKIP;
    pl_gpu gpu = vk->gpu;
    pl_fmt fmt = pl_find_fmt(gpu, PL_FMT_FLOAT, 4, 32, 32,
                             PL_FMT_CAP_RENDERABLE | PL_FMT_CAP_HOST_READABLE);
    REQUIRE(fmt);
    const float pixel[4] = {0.25f, 0.5f, 0.75f, 1.0f};
    float data[4 * 4 * 4];
    for (int i = 0; i < 16; i++)
        memcpy(&data[4 * i], pixel, sizeof(pixel));
    pl_tex source = pl_tex_create(gpu, pl_tex_params(
        .w = 4, .h = 4, .format = fmt, .sampleable = true, .initial_data = data));
    pl_tex output = pl_tex_create(gpu, pl_tex_params(
        .w = 4, .h = 4, .format = fmt, .renderable = true, .host_readable = true));
    REQUIRE(source && output);

    struct pl_color_space linear = pl_color_space_srgb;
    linear.transfer = PL_COLOR_TRC_LINEAR;
    pl_color_space_infer(&linear);
    struct pl_frame image = {
        .num_planes = 1,
        .planes = {{ .texture = source, .components = 4,
                     .component_mapping = {0, 1, 2, 3} }},
        .repr = { .sys = PL_COLOR_SYSTEM_RGB, .levels = PL_COLOR_LEVELS_FULL,
                  .alpha = PL_ALPHA_INDEPENDENT },
        .color = linear,
    };
    struct pl_frame target = image;
    target.planes[0].texture = output;

    struct order_log order = {0};
    const struct pl_color_domain domain = {.color = linear};
    const enum pl_hook_stage replaced[] = {
        PL_HOOK_TONE_MAP, PL_HOOK_GAMUT_MAP, PL_HOOK_COLOR_CONVERT,
    };
    struct pl_hook hooks[5];
    for (int i = 0; i < 3; i++) {
        hooks[i] = (struct pl_hook) {
            .stages = replaced[i], .input = PL_HOOK_SIG_COLOR,
            .color_input = domain, .color_output = domain,
            .hook = color_passthrough, .priv = &order, .signature = 100 + i,
        };
    }
    hooks[3] = (struct pl_hook) {
        .stages = PL_HOOK_PRE_OUTPUT, .input = PL_HOOK_SIG_NONE,
        .hook = observe, .priv = &order, .signature = 200,
    };
    hooks[4] = (struct pl_hook) {
        .stages = PL_HOOK_MAPPED, .input = PL_HOOK_SIG_NONE,
        .hook = observe, .priv = &order, .signature = 201,
    };
    // List order is the reverse of the expected execution order.
    const struct pl_hook *list[] = {&hooks[4], &hooks[3], &hooks[2], &hooks[1], &hooks[0]};
    const struct pl_render_params params = {.hooks = list, .num_hooks = 5};

    pl_renderer rr = pl_renderer_create(log, gpu);
    printf("- single image\n");
    REQUIRE(pl_render_image(rr, &image, &target, &params));
    check_order(&order);

    printf("- frame mix\n");
    order.count = 0;
    pl_renderer_flush_cache(rr);
    uint64_t signature = 7;
    const struct pl_frame_mix mix = {
        .num_frames = 1,
        .frames = (const struct pl_frame *[]) { &image },
        .signatures = &signature,
        .timestamps = (float[]) { 0 },
        .vsync_duration = 1,
    };
    REQUIRE(pl_render_image_mix(rr, &mix, &target, &params));
    check_order(&order);

    // A MAPPED hook returning a texture leaves both paths a shader to finish.
    struct order_log mapped = {0};
    const struct pl_hook texture_hook = {
        .stages = PL_HOOK_MAPPED, .input = PL_HOOK_SIG_TEX,
        .hook = texture_passthrough, .priv = &mapped, .signature = 300,
    };
    const struct pl_hook *texture_list[] = {&texture_hook};
    const struct pl_render_params texture_params = {.hooks = texture_list, .num_hooks = 1};
    printf("- texture result, single image\n");
    REQUIRE(pl_render_image(rr, &image, &target, &texture_params));
    check_pixels(gpu, output, pixel);
    printf("- texture result, frame mix\n");
    pl_renderer_flush_cache(rr);
    signature = 8;
    REQUIRE(pl_render_image_mix(rr, &mix, &target, &texture_params));
    check_pixels(gpu, output, pixel);
    REQUIRE_CMP(mapped.count, ==, 2, "d");

    pl_renderer_destroy(&rr);
    pl_tex_destroy(gpu, &source);
    pl_tex_destroy(gpu, &output);
    pl_vulkan_destroy(&vk);
    pl_log_destroy(&log);
    return 0;
}
