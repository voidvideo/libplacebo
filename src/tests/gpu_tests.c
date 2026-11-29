#include "gpu_tests.h"
#include "mpv_shader_fixtures.h"
#include "shaders.h"
#include "pl_thread.h"

#include <libplacebo/renderer.h>
#include <libplacebo/utils/frame_queue.h>
#include <libplacebo/utils/upload.h>

//#define PRINT_OUTPUT

void pl_buffer_tests(pl_gpu gpu)
{
    const size_t buf_size = 1024;
    if (buf_size > gpu->limits.max_buf_size)
        return;
    printf("pl_buffer_tests:\n");

    uint8_t *test_src = malloc(buf_size * 2);
    uint8_t *test_dst = test_src + buf_size;
    assert(test_src && test_dst);
    memset(test_dst, 0, buf_size);
    for (int i = 0; i < buf_size; i++)
        test_src[i] = RANDOM_U8;

    pl_buf buf = NULL, tbuf = NULL;

    printf("- test buffer static creation and readback\n");
    buf = pl_buf_create(gpu, pl_buf_params(
        .size = buf_size,
        .host_readable = true,
        .initial_data = test_src,
    ));

    REQUIRE(buf);
    REQUIRE(pl_buf_read(gpu, buf, 0, test_dst, buf_size));
    REQUIRE_MEMEQ(test_src, test_dst, buf_size);
    pl_buf_destroy(gpu, &buf);

    printf("- test dedicated buffer creation, update and readback\n");
    memset(test_dst, 0, buf_size);
    buf = pl_buf_create(gpu, pl_buf_params(
        .size = buf_size,
        .host_writable = true,
        .host_readable = true,
        .allocation_mode = PL_BUF_ALLOCATION_DEDICATED,
    ));

    REQUIRE(buf);
    REQUIRE(buf->params.allocation_mode == PL_BUF_ALLOCATION_DEDICATED);
    pl_buf_write(gpu, buf, 0, test_src, buf_size);
    REQUIRE(pl_buf_read(gpu, buf, 0, test_dst, buf_size));
    REQUIRE_MEMEQ(test_src, test_dst, buf_size);
    pl_buf_destroy(gpu, &buf);

    printf("- test buffer empty creation, update and readback\n");
    memset(test_dst, 0, buf_size);
    buf = pl_buf_create(gpu, pl_buf_params(
        .size = buf_size,
        .host_writable = true,
        .host_readable = true,
    ));

    REQUIRE(buf);
    pl_buf_write(gpu, buf, 0, test_src, buf_size);
    REQUIRE(pl_buf_read(gpu, buf, 0, test_dst, buf_size));
    REQUIRE_MEMEQ(test_src, test_dst, buf_size);
    pl_buf_destroy(gpu, &buf);

    printf("- test buffer-buffer copy and readback\n");
    memset(test_dst, 0, buf_size);
    buf = pl_buf_create(gpu, pl_buf_params(
        .size = buf_size,
        .initial_data = test_src,
    ));

    tbuf = pl_buf_create(gpu, pl_buf_params(
        .size = buf_size,
        .host_readable = true,
    ));

    REQUIRE(buf && tbuf);
    pl_buf_copy(gpu, tbuf, 0, buf, 0, buf_size);
    REQUIRE(pl_buf_read(gpu, tbuf, 0, test_dst, buf_size));
    REQUIRE_MEMEQ(test_src, test_dst, buf_size);
    pl_buf_destroy(gpu, &buf);
    pl_buf_destroy(gpu, &tbuf);

    if (buf_size <= gpu->limits.max_mapped_size) {
        printf("- test host mapped buffer readback\n");
        buf = pl_buf_create(gpu, pl_buf_params(
            .size = buf_size,
            .host_mapped = true,
            .initial_data = test_src,
        ));

        REQUIRE(buf);
        REQUIRE(!pl_buf_poll(gpu, buf, 0));
        REQUIRE_MEMEQ(test_src, buf->data, buf_size);
        pl_buf_destroy(gpu, &buf);
    }

    // `compute_queues` check is to exclude dummy GPUs here
    if (buf_size <= gpu->limits.max_ssbo_size && gpu->limits.compute_queues)
    {
        printf("- test endian swapping\n");
        buf = pl_buf_create(gpu, pl_buf_params(
            .size = buf_size,
            .storable = true,
            .initial_data = test_src,
        ));

        tbuf = pl_buf_create(gpu, pl_buf_params(
            .size = buf_size,
            .storable = true,
            .host_readable = true,
        ));

        REQUIRE(buf && tbuf);
        REQUIRE(pl_buf_copy_swap(gpu, &(struct pl_buf_copy_swap_params) {
            .src = buf,
            .dst = tbuf,
            .size = buf_size,
            .wordsize = 2,
        }));
        REQUIRE(pl_buf_read(gpu, tbuf, 0, test_dst, buf_size));
        for (int i = 0; i < buf_size / 2; i++) {
            REQUIRE_CMP(test_src[2 * i + 0], ==, test_dst[2 * i + 1], PRIu8);
            REQUIRE_CMP(test_src[2 * i + 1], ==, test_dst[2 * i + 0], PRIu8);
        }
        // test endian swap in-place
        REQUIRE(pl_buf_copy_swap(gpu, &(struct pl_buf_copy_swap_params) {
            .src = tbuf,
            .dst = tbuf,
            .size = buf_size,
            .wordsize = 4,
        }));
        REQUIRE(pl_buf_read(gpu, tbuf, 0, test_dst, buf_size));
        for (int i = 0; i < buf_size / 4; i++) {
            REQUIRE_CMP(test_src[4 * i + 0], ==, test_dst[4 * i + 2], PRIu8);
            REQUIRE_CMP(test_src[4 * i + 1], ==, test_dst[4 * i + 3], PRIu8);
            REQUIRE_CMP(test_src[4 * i + 2], ==, test_dst[4 * i + 0], PRIu8);
            REQUIRE_CMP(test_src[4 * i + 3], ==, test_dst[4 * i + 1], PRIu8);
        }
        pl_buf_destroy(gpu, &buf);
        pl_buf_destroy(gpu, &tbuf);
    }

    free(test_src);
}

static void test_cb(void *priv)
{
    bool *flag = priv;
    *flag = true;
}

static void pl_test_roundtrip(pl_gpu gpu, pl_tex tex[2],
                              uint8_t *src, uint8_t *dst)
{
    if (!tex[0] || !tex[1]) {
        printf("failed creating test textures... skipping this test\n");
        return;
    }

    int texels = tex[0]->params.w;
    texels *= tex[0]->params.h ? tex[0]->params.h : 1;
    texels *= tex[0]->params.d ? tex[0]->params.d : 1;

    pl_fmt fmt = tex[0]->params.format;
    size_t bytes = texels * fmt->texel_size;
    memset(src, 0, bytes);
    memset(dst, 0, bytes);

    for (int i = 0; i < texels; i++) {
        uint8_t *data = &src[i * fmt->texel_size];
        if (fmt->type == PL_FMT_FLOAT) {
            for (int n = 0; n < fmt->num_components; n++) {
                switch (fmt->component_depth[n]) {
                case 16: *(uint16_t *) data = RANDOM_F16; data += 2; break;
                case 32: *(float *)    data = RANDOM_F32; data += 4; break;
                case 64: *(double *)   data = RANDOM_F64; data += 8; break;
                }
            }
        } else {
            for (int n = 0; n < fmt->texel_size; n++)
                data[n] = RANDOM_U8;
        }
    }

    pl_timer ul, dl;
    ul = pl_timer_create(gpu);
    dl = pl_timer_create(gpu);

    bool ran_ul = false, ran_dl = false;

    REQUIRE(pl_tex_upload(gpu, &(struct pl_tex_transfer_params){
        .tex = tex[0],
        .ptr = src,
        .timer = ul,
        .callback = gpu->limits.callbacks ? test_cb : NULL,
        .priv = &ran_ul,
    }));

    // Test blitting, if possible for this format
    pl_tex dst_tex = tex[0];
    if (tex[0]->params.blit_src && tex[1]->params.blit_dst) {
        pl_tex_clear_ex(gpu, tex[1], (union pl_clear_color){0}); // for testing
        pl_tex_blit(gpu, &(struct pl_tex_blit_params) {
            .src = tex[0],
            .dst = tex[1],
        });
        dst_tex = tex[1];
    }

    REQUIRE(pl_tex_download(gpu, &(struct pl_tex_transfer_params){
        .tex = dst_tex,
        .ptr = dst,
        .timer = dl,
        .callback = gpu->limits.callbacks ? test_cb : NULL,
        .priv = &ran_dl,
    }));

    pl_gpu_finish(gpu);
    if (gpu->limits.callbacks)
        REQUIRE(ran_ul && ran_dl);

    if (fmt->emulated && fmt->type == PL_FMT_FLOAT) {
        // TODO: can't memcmp here because bits might be lost due to the
        // emulated 16/32 bit upload paths, figure out a better way to
        // generate data and verify the roundtrip!
    } else {
        REQUIRE_MEMEQ(src, dst, bytes);
    }

    // Report timer results
    printf("upload time: %"PRIu64", download time: %"PRIu64"\n",
           pl_timer_query(gpu, ul), pl_timer_query(gpu, dl));

    pl_timer_destroy(gpu, &ul);
    pl_timer_destroy(gpu, &dl);
}

void pl_texture_tests(pl_gpu gpu)
{
    const size_t max_size = 16*16*16 * 4 *sizeof(double);
    uint8_t *test_src = malloc(max_size * 2);
    uint8_t *test_dst = test_src + max_size;
    printf("pl_texture_tests:\n");

    for (int f = 0; f < gpu->num_formats; f++) {
        pl_fmt fmt = gpu->formats[f];
        if (fmt->opaque || !(fmt->caps & PL_FMT_CAP_HOST_READABLE))
            continue;

        printf("- testing texture roundtrip for format %s\n", fmt->name);
        assert(fmt->texel_size <= 4 * sizeof(double));

        struct pl_tex_params ref_params = {
            .format        = fmt,
            .blit_src      = (fmt->caps & PL_FMT_CAP_BLITTABLE),
            .blit_dst      = (fmt->caps & PL_FMT_CAP_BLITTABLE),
            .host_writable = true,
            .host_readable = true,
            .debug_tag     = PL_DEBUG_TAG,
        };

        pl_tex tex[2];

        if (gpu->limits.max_tex_1d_dim >= 16) {
            printf("-- 1D\n");
            struct pl_tex_params params = ref_params;
            params.w = 16;
            if (!gpu->limits.blittable_1d_3d)
                params.blit_src = params.blit_dst = false;
            for (int i = 0; i < PL_ARRAY_SIZE(tex); i++)
                tex[i] = pl_tex_create(gpu, &params);
            pl_test_roundtrip(gpu, tex, test_src, test_dst);
            for (int i = 0; i < PL_ARRAY_SIZE(tex); i++)
                pl_tex_destroy(gpu, &tex[i]);
        }

        if (gpu->limits.max_tex_2d_dim >= 16) {
            printf("-- 2D\n");
            struct pl_tex_params params = ref_params;
            params.w = params.h = 16;
            for (int i = 0; i < PL_ARRAY_SIZE(tex); i++)
                tex[i] = pl_tex_create(gpu, &params);
            pl_test_roundtrip(gpu, tex, test_src, test_dst);
            for (int i = 0; i < PL_ARRAY_SIZE(tex); i++)
                pl_tex_destroy(gpu, &tex[i]);
        }

        if (gpu->limits.max_tex_3d_dim >= 16) {
            printf("-- 3D\n");
            struct pl_tex_params params = ref_params;
            params.w = params.h = params.d = 16;
            if (!gpu->limits.blittable_1d_3d)
                params.blit_src = params.blit_dst = false;
            for (int i = 0; i < PL_ARRAY_SIZE(tex); i++)
                tex[i] = pl_tex_create(gpu, &params);
            pl_test_roundtrip(gpu, tex, test_src, test_dst);
            for (int i = 0; i < PL_ARRAY_SIZE(tex); i++)
                pl_tex_destroy(gpu, &tex[i]);
        }
    }

    free(test_src);
}

static void pl_planar_tests(pl_gpu gpu)
{
    pl_fmt fmt = pl_find_named_fmt(gpu, "g8_b8_r8_420");
    if (!fmt)
        return;
    printf("pl_planar_tests:\n");
    REQUIRE_CMP(fmt->num_planes, ==, 3, "d");

    const int width = 64, height = 32;
    pl_tex tex = pl_tex_create(gpu, pl_tex_params(
        .w              = width,
        .h              = height,
        .format         = fmt,
        .blit_dst       = true,
        .host_readable  = true,
    ));
    if (!tex)
        return;
    for (int i = 0; i < fmt->num_planes; i++)
        REQUIRE(tex->planes[i]);

    pl_tex plane = tex->planes[1];
    uint8_t data[(width * height) >> 2];
    REQUIRE_CMP(plane->params.w * plane->params.h, ==, PL_ARRAY_SIZE(data), "d");

    pl_tex_clear(gpu, plane, (float[]){ (float) 0x80 / 0xFF, 0.0, 0.0, 1.0 });
    REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
        .tex = plane,
        .ptr = data,
    )));

    uint8_t ref[PL_ARRAY_SIZE(data)];
    memset(ref, 0x80, sizeof(ref));
    REQUIRE_MEMEQ(data, ref, PL_ARRAY_SIZE(data));

    pl_tex_destroy(gpu, &tex);
}

// Tests GPU-computed, indirectly-dispatched compute work group counts.
//
// Round structure, mirroring the intended real usage (an iterative pass whose
// next round's size is decided on-GPU and which must dispatch *nothing* once it
// converges):
//
//   1. host writes the desired count into `cfg` (a plain SSBO)
//   2. pass "writer" (1 work group) reads `cfg` and writes uvec3(count, 1, 1)
//      into `ctrl`, which is both `storable` and `indirect`
//   3. pass "counter" is dispatched indirectly from `ctrl`, and each work
//      group does an atomicAdd on `out`
//   4. host reads `out` back and requires it to equal the desired count
//
// Step 2 -> step 3 is the write-then-indirect-read hazard: if the barrier
// before vkCmdDispatchIndirect does not name INDIRECT_COMMAND_READ at
// DRAW_INDIRECT, the command processor may observe stale contents of `ctrl`.
static void pl_indirect_dispatch_tests(pl_gpu gpu)
{
    if (!gpu->limits.indirect_dispatch || !gpu->glsl.compute)
        return;
    if (gpu->glsl.version < 430 && !gpu->glsl.vulkan)
        return;
    printf("pl_indirect_dispatch_tests:\n");

    // 3 x uint32 work group counts, plus padding to keep the layout obvious
    const size_t ctrl_size = 4 * sizeof(uint32_t);
    if (ctrl_size > gpu->limits.max_ssbo_size)
        return;

    void *tmp = pl_tmp(NULL);
    const char *ver = pl_asprintf(tmp, "#version %d\n", PL_MAX(gpu->glsl.version, 430));

    const char *writer_glsl = pl_asprintf(tmp,
        "%s"
        "layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;   \n"
        "layout(std430, binding = 0) readonly buffer Cfg { uint desired; }; \n"
        "layout(std430, binding = 1) writeonly buffer Ctrl { uint groups[4]; };\n"
        "void main() {                                                      \n"
        "    groups[0] = desired;                                           \n"
        "    groups[1] = 1u;                                                \n"
        "    groups[2] = 1u;                                                \n"
        "    groups[3] = 0u;                                                \n"
        "}", ver);

    const char *counter_glsl = pl_asprintf(tmp,
        "%s"
        "layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;   \n"
        "layout(std430, binding = 0) buffer Out { uint tally; };            \n"
        "void main() {                                                      \n"
        "    atomicAdd(tally, 1u);                                          \n"
        "}", ver);

    pl_buf cfg = pl_buf_create(gpu, pl_buf_params(
        .size          = sizeof(uint32_t),
        .storable      = true,
        .host_writable = true,
    ));

    pl_buf ctrl = pl_buf_create(gpu, pl_buf_params(
        .size          = ctrl_size,
        .storable      = true,
        .host_readable = true,
    ));

    pl_buf out = pl_buf_create(gpu, pl_buf_params(
        .size          = sizeof(uint32_t),
        .storable      = true,
        .host_writable = true,
        .host_readable = true,
    ));

    REQUIRE(cfg);
    REQUIRE(ctrl);
    REQUIRE(out);
    // Upgrading an existing buffer must add native indirect usage, not just
    // reuse an allocation with compatible size and storage flags.
    REQUIRE(!ctrl->params.indirect);
    struct pl_buf_params ctrl_params = ctrl->params;
    ctrl_params.indirect = true;
    REQUIRE(pl_buf_recreate(gpu, &ctrl, &ctrl_params));
    REQUIRE(ctrl->params.indirect);
    pl_buf reusable = ctrl;
    REQUIRE(pl_buf_recreate(gpu, &ctrl, &ctrl_params));
    REQUIRE(ctrl == reusable);
    ctrl_params.indirect = false;
    REQUIRE(pl_buf_recreate(gpu, &ctrl, &ctrl_params));
    REQUIRE(ctrl == reusable); // Extra usage is a valid superset.

    pl_pass writer = pl_pass_create(gpu, pl_pass_params(
        .type            = PL_PASS_COMPUTE,
        .glsl_shader     = writer_glsl,
        .num_descriptors = 2,
        .descriptors     = (struct pl_desc[]) {{
            .name    = "Cfg",
            .type    = PL_DESC_BUF_STORAGE,
            .binding = 0,
            .access  = PL_DESC_ACCESS_READONLY,
        }, {
            .name    = "Ctrl",
            .type    = PL_DESC_BUF_STORAGE,
            .binding = 1,
            .access  = PL_DESC_ACCESS_WRITEONLY,
        }},
    ));

    pl_pass counter = pl_pass_create(gpu, pl_pass_params(
        .type            = PL_PASS_COMPUTE,
        .glsl_shader     = counter_glsl,
        .num_descriptors = 1,
        .descriptors     = (struct pl_desc[]) {{
            .name    = "Out",
            .type    = PL_DESC_BUF_STORAGE,
            .binding = 0,
            .access  = PL_DESC_ACCESS_READWRITE,
        }},
    ));

    REQUIRE(writer);
    REQUIRE(counter);

    // Deliberately includes 0 twice: once cold, and once right after a
    // non-zero round, which is the case a stale indirect read would pass by
    // accident if only tested from a zeroed buffer.
    static const uint32_t rounds[] = { 7, 0, 1, 64, 0, 0, 3 };

    for (int r = 0; r < PL_ARRAY_SIZE(rounds); r++) {
        const uint32_t desired = rounds[r];

        // Reset the tally and publish the desired count
        const uint32_t zero = 0;
        pl_buf_write(gpu, out, 0, &zero, sizeof(zero));
        pl_buf_write(gpu, cfg, 0, &desired, sizeof(desired));

        // Round 1: compute the work group count on the GPU
        pl_pass_run(gpu, pl_pass_run_params(
            .pass = writer,
            .desc_bindings = (struct pl_desc_binding[]) {
                { .object = cfg },
                { .object = ctrl },
            },
            .compute_groups = { 1, 1, 1 },
        ));

        // Round 2: dispatch from that count without ever reading it back
        pl_pass_run(gpu, pl_pass_run_params(
            .pass = counter,
            .desc_bindings = (struct pl_desc_binding[]) {
                { .object = out },
            },
            .indirect_buf    = ctrl,
            .indirect_offset = 0,
            // Poison: must be ignored entirely in favour of `ctrl`
            .compute_groups  = { 999, 999, 999 },
        ));

        uint32_t tally = 0xDEADBEEF;
        REQUIRE(pl_buf_read(gpu, out, 0, &tally, sizeof(tally)));

        uint32_t groups[4] = {0};
        REQUIRE(pl_buf_read(gpu, ctrl, 0, groups, sizeof(groups)));

        printf("- round %d: requested %"PRIu32" groups, buffer held (%"PRIu32
               ", %"PRIu32", %"PRIu32"), shader ran %"PRIu32" times%s\n",
               r, desired, groups[0], groups[1], groups[2], tally,
               desired == 0 ? "  [zero-workgroup case]" : "");

        REQUIRE_CMP(groups[0], ==, desired, PRIu32);
        REQUIRE_CMP(tally, ==, desired, PRIu32);
    }

    // Non-zero indirect offset, to prove the offset is honoured rather than
    // the buffer base being used
    if (ctrl->params.size >= 4 * sizeof(uint32_t)) {
        pl_buf ctrl2 = pl_buf_create(gpu, pl_buf_params(
            .size          = 8 * sizeof(uint32_t),
            .storable      = true,
            .indirect      = true,
            .host_writable = true,
        ));
        REQUIRE(ctrl2);

        // groups at byte offset 16 say 5; base of the buffer says 999
        const uint32_t contents[8] = { 999, 999, 999, 0, 5, 1, 1, 0 };
        pl_buf_write(gpu, ctrl2, 0, contents, sizeof(contents));

        const uint32_t zero = 0;
        pl_buf_write(gpu, out, 0, &zero, sizeof(zero));

        pl_pass_run(gpu, pl_pass_run_params(
            .pass = counter,
            .desc_bindings = (struct pl_desc_binding[]) {
                { .object = out },
            },
            .indirect_buf    = ctrl2,
            .indirect_offset = 4 * sizeof(uint32_t),
        ));

        uint32_t tally = 0xDEADBEEF;
        REQUIRE(pl_buf_read(gpu, out, 0, &tally, sizeof(tally)));
        printf("- host-written buffer at offset 16: shader ran %"PRIu32" times\n",
               tally);
        REQUIRE_CMP(tally, ==, 5u, PRIu32);

        pl_buf_destroy(gpu, &ctrl2);
    }

    pl_pass_destroy(gpu, &counter);
    pl_pass_destroy(gpu, &writer);
    pl_buf_destroy(gpu, &out);
    pl_buf_destroy(gpu, &ctrl);
    pl_buf_destroy(gpu, &cfg);
    pl_free(tmp);
}

// Exercise real library operations, rather than merely checking that an
// instrumented shader compiles. Empty callbacks must not pass this test.
static const char *const timing_names[] = {
    "sample source", "linearize source", "encode output", "custom scale", "custom restore",
};

struct section_timing_test {
    bool enabled;
    unsigned callbacks;
    uint64_t counts[PL_ARRAY_SIZE(timing_names)];
    uint64_t maxima[PL_ARRAY_SIZE(timing_names)];
};

static void section_timing_callback(void *priv, const struct pl_dispatch_info *info)
{
    struct section_timing_test *test = priv;
    test->callbacks++;
    REQUIRE(info->shader);
    REQUIRE(info->profile_requested == test->enabled);
    if (!test->enabled) {
        REQUIRE(info->section_clock == PL_SHADER_CLOCK_NONE);
        REQUIRE(info->num_sections == 0);
        return;
    }

    REQUIRE(info->section_clock != PL_SHADER_CLOCK_NONE);
    REQUIRE(info->shader->sections && info->shader->num_sections > 0);
    REQUIRE(info->section_samples_dropped == 0);
    for (int i = 0; i < info->num_sections; i++) {
        const struct pl_shader_section_sample *sample = &info->sections[i];
        const char *name = NULL;
        for (int j = 0; j < info->shader->num_sections; j++) {
            if (info->shader->sections[j].id == sample->id)
                name = info->shader->sections[j].name;
        }
        REQUIRE(name && name[0]);
        REQUIRE(sample->count > 0);
        REQUIRE(isfinite(sample->average) && isfinite(sample->clock_overhead));
        REQUIRE(sample->minimum <= sample->average);
        REQUIRE(sample->average <= sample->maximum);
        REQUIRE(sample->clock_overhead >= 0);
        for (int j = 0; j < PL_ARRAY_SIZE(timing_names); j++) {
            if (strcmp(name, timing_names[j]) == 0) {
                test->counts[j] += sample->count;
                test->maxima[j] = PL_MAX(test->maxima[j], sample->maximum);
            }
        }
    }
}

static pl_shader section_timing_shader(pl_dispatch dp, pl_tex source, bool compute)
{
    pl_shader sh = pl_dispatch_begin(dp);
    if (compute)
        REQUIRE(sh_try_compute(sh, 8, 8, false, 0));

    unsigned scope = pl_shader_profile_begin(sh, timing_names[0]);
    pl_shader_sample_nearest(sh, pl_sample_src(.tex = source));
    pl_shader_profile_end(sh, scope);
    scope = pl_shader_profile_begin(sh, timing_names[1]);
    pl_shader_linearize(sh, &pl_color_space_srgb);
    pl_shader_profile_end(sh, scope);
    scope = pl_shader_profile_begin(sh, timing_names[2]);
    pl_shader_delinearize(sh, &pl_color_space_srgb);
    pl_shader_profile_end(sh, scope);
    REQUIRE(pl_shader_custom(sh, &(struct pl_custom_shader) {
        .input = PL_SHADER_SIG_COLOR, .output = PL_SHADER_SIG_COLOR,
        .body = "//!PROFILE_BEGIN custom scale\n"
                "vec4 saved = color; color *= 2.0;\n"
                "//!PROFILE_END\n"
                "//!PROFILE_BEGIN custom restore\n"
                "color = (color + saved * 2.0) * 0.25;\n"
                "//!PROFILE_END\n",
    }));
    return sh;
}

static void pl_section_timing_tests(pl_gpu gpu)
{
    printf("pl_section_timing_tests:\n");
    if (!gpu->glsl.vulkan || !gpu->glsl.fragment_stores ||
        gpu->limits.max_ssbo_size < 32768 ||
        !(gpu->glsl.shader_clock_subgroup || gpu->glsl.shader_clock_device))
    {
        printf("- skipping section samples: shader-clock instrumentation unavailable\n");
        return;
    }

    float pixels[64 * 64 * 4], actual[PL_ARRAY_SIZE(pixels)];
    for (int i = 0; i < PL_ARRAY_SIZE(pixels); i++)
        pixels[i] = i % 4 == 3 ? 1.0f : 0.1f + (i % 79) / 100.0f;
    pl_tex source = pl_tex_create(gpu, pl_tex_params(
        .w = 64, .h = 64, .format = pl_find_named_fmt(gpu, "rgba32f"),
        .sampleable = true, .initial_data = pixels,
    ));
    REQUIRE(source);
    pl_tex target = pl_tex_create(gpu, pl_tex_params(
        .w = 64, .h = 64, .format = source->params.format,
        .renderable = true, .storable = true, .host_readable = true,
    ));
    REQUIRE(source && target);

    for (int prepared = 0; prepared < 2; prepared++) {
        if (prepared && !pl_pass_prepare_supported(gpu))
            continue;
        for (int compute = 0; compute < 2; compute++) {
            for (int enabled = 0; enabled < 2; enabled++) {
                struct section_timing_test test = { .enabled = enabled };
                pl_dispatch dp = pl_dispatch_create(gpu->log, gpu);
                pl_dispatch_profile(dp, enabled);
                pl_dispatch_callback(dp, &test, section_timing_callback);
                pl_dispatch_prepared pass = NULL;
                if (prepared) {
                    pl_shader sh = section_timing_shader(dp, source, compute);
                    pl_dispatch_description desc = NULL;
                    REQUIRE(pl_dispatch_describe_finish(dp, pl_dispatch_params(
                        .shader = &sh, .target = target,
                    ), NULL, &desc) == PL_DISPATCH_OK);
                    pl_dispatch_preparation request = NULL;
                    REQUIRE(pl_dispatch_prepare_submit(&desc, &request) == PL_PASS_PREPARE_ACCEPTED);
                    pl_clock_t start = pl_clock_now();
                    while (pl_dispatch_prepare_poll(request) == PL_PASS_PREPARE_PENDING) {
                        REQUIRE(pl_clock_diff(pl_clock_now(), start) < 30.0);
                        pl_thread_sleep(0.001);
                    }
                    REQUIRE(pl_dispatch_prepare_take(&request, &pass) == PL_PASS_PREPARE_READY);
                }
                for (int frame = 0; frame < 4; frame++) {
                    pl_shader sh = section_timing_shader(dp, source, compute);
                    const struct pl_dispatch_params *params = pl_dispatch_params(
                        .shader = &sh, .target = target,
                    );
                    if (prepared) {
                        REQUIRE(pl_dispatch_finish_prepared(dp, pass, params) == PL_DISPATCH_OK);
                    } else {
                        REQUIRE(pl_dispatch_finish(dp, params));
                    }
                    // Test-only synchronization: the next dispatch must collect
                    // this result. No sleeps or assumptions about GPU speed.
                    pl_gpu_finish(gpu);
                }
                REQUIRE(test.callbacks == 4);
                for (int i = 0; enabled && i < PL_ARRAY_SIZE(timing_names); i++) {
                    REQUIRE(test.counts[i] > 0);
                    REQUIRE(test.maxima[i] > 0);
                    printf("- %s/%s: %s: %"PRIu64" samples\n",
                           prepared ? "prepared" : "ordinary",
                           compute ? "compute" : "raster", timing_names[i], test.counts[i]);
                }
                REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(.tex = target, .ptr = actual)));
                for (int i = 0; i < PL_ARRAY_SIZE(pixels); i++)
                    REQUIRE_FEQ(actual[i], pixels[i], 1e-5);
                pl_dispatch_prepared_destroy(&pass);
                pl_dispatch_destroy(&dp);
            }
        }
    }
    pl_tex_destroy(gpu, &target);
    pl_tex_destroy(gpu, &source);
}

static void pl_shader_tests(pl_gpu gpu)
{
    if (gpu->glsl.version < 410)
        return;
    printf("pl_shader_tests:\n");

    const char *vert_shader =
        "#version 410                               \n"
        "layout(location=0) in vec2 vertex_pos;     \n"
        "layout(location=1) in vec3 vertex_color;   \n"
        "layout(location=0) out vec3 frag_color;    \n"
        "void main() {                              \n"
        "    gl_Position = vec4(vertex_pos, 0, 1);  \n"
        "    frag_color = vertex_color;             \n"
        "}";

    const char *frag_shader =
        "#version 410                               \n"
        "layout(location=0) in vec3 frag_color;     \n"
        "layout(location=0) out vec4 out_color;     \n"
        "void main() {                              \n"
        "    out_color = vec4(frag_color, 1.0);     \n"
        "}";

    pl_fmt fbo_fmt;
    enum pl_fmt_caps caps = PL_FMT_CAP_RENDERABLE | PL_FMT_CAP_BLITTABLE |
                            PL_FMT_CAP_LINEAR;

    fbo_fmt = pl_find_fmt(gpu, PL_FMT_FLOAT, 4, 16, 32, caps);
    if (!fbo_fmt)
        return;

#define FBO_W 16
#define FBO_H 16

    pl_tex fbo;
    fbo = pl_tex_create(gpu, &(struct pl_tex_params) {
        .format         = fbo_fmt,
        .w              = FBO_W,
        .h              = FBO_H,
        .renderable     = true,
        .storable       = !!(fbo_fmt->caps & PL_FMT_CAP_STORABLE),
        .host_readable  = true,
        .blit_dst       = true,
    });
    REQUIRE(fbo);

    pl_tex_clear_ex(gpu, fbo, (union pl_clear_color){0});

    pl_fmt vert_fmt;
    vert_fmt = pl_find_vertex_fmt(gpu, PL_FMT_FLOAT, 3);
    REQUIRE(vert_fmt);

    static const struct vertex { float pos[2]; float color[3]; } vertices[] = {
        {{-1.0, -1.0}, {0, 0, 0}},
        {{ 1.0, -1.0}, {1, 0, 0}},
        {{-1.0,  1.0}, {0, 1, 0}},
        {{ 1.0,  1.0}, {1, 1, 0}},
    };

    pl_pass pass;
    pass = pl_pass_create(gpu, &(struct pl_pass_params) {
        .type           = PL_PASS_RASTER,
        .target_format  = fbo_fmt,
        .vertex_shader  = vert_shader,
        .glsl_shader    = frag_shader,

        .vertex_type    = PL_PRIM_TRIANGLE_STRIP,
        .vertex_stride  = sizeof(struct vertex),
        .num_vertex_attribs = 2,
        .vertex_attribs = (struct pl_vertex_attrib[]) {{
            .name     = "vertex_pos",
            .fmt      = pl_find_vertex_fmt(gpu, PL_FMT_FLOAT, 2),
            .location = 0,
            .offset   = offsetof(struct vertex, pos),
        }, {
            .name     = "vertex_color",
            .fmt      = pl_find_vertex_fmt(gpu, PL_FMT_FLOAT, 3),
            .location = 1,
            .offset   = offsetof(struct vertex, color),
        }},
    });
    REQUIRE(pass);
    if (pass->params.cached_program || pass->params.cached_program_len) {
        // Ensure both are set if either one is set
        REQUIRE(pass->params.cached_program);
        REQUIRE(pass->params.cached_program_len);
    }

    pl_timer timer = pl_timer_create(gpu);
    pl_pass_run(gpu, &(struct pl_pass_run_params) {
        .pass           = pass,
        .target         = fbo,
        .vertex_count   = PL_ARRAY_SIZE(vertices),
        .vertex_data    = vertices,
        .timer          = timer,
    });

    // Wait until this pass is complete and report the timer result
    pl_gpu_finish(gpu);
    printf("timer query result: %"PRIu64"\n", pl_timer_query(gpu, timer));
    pl_timer_destroy(gpu, &timer);

    static float test_data[FBO_H * FBO_W * 4] = {0};

    // Test against the known pattern of `src`, only useful for roundtrip tests
#define TEST_FBO_PATTERN(eps, fmt, ...)                                     \
    do {                                                                    \
        printf("- testing pattern of " fmt "\n", __VA_ARGS__);                \
        REQUIRE(pl_tex_download(gpu, &(struct pl_tex_transfer_params) {     \
            .tex = fbo,                                                     \
            .ptr = test_data,                                               \
        }));                                                                \
                                                                            \
        for (int y = 0; y < FBO_H; y++) {                                   \
            for (int x = 0; x < FBO_W; x++) {                               \
                float *color = &test_data[(y * FBO_W + x) * 4];             \
                REQUIRE_FEQ(color[0], (x + 0.5) / FBO_W, eps);              \
                REQUIRE_FEQ(color[1], (y + 0.5) / FBO_H, eps);              \
                REQUIRE_FEQ(color[2], 0.0, eps);                            \
                REQUIRE_FEQ(color[3], 1.0, eps);                            \
            }                                                               \
        }                                                                   \
    } while (0)

    TEST_FBO_PATTERN(1e-6, "%s", "initial rendering");

    if (sizeof(vertices) <= gpu->limits.max_vbo_size) {
        // Test the use of an explicit vertex buffer
        pl_buf vert = pl_buf_create(gpu, &(struct pl_buf_params) {
            .size = sizeof(vertices),
            .initial_data = vertices,
            .drawable = true,
        });

        REQUIRE(vert);
        pl_pass_run(gpu, &(struct pl_pass_run_params) {
            .pass           = pass,
            .target         = fbo,
            .vertex_count   = sizeof(vertices) / sizeof(struct vertex),
            .vertex_buf     = vert,
            .buf_offset     = 0,
        });

        pl_buf_destroy(gpu, &vert);
        TEST_FBO_PATTERN(1e-6, "%s", "using vertex buffer");
    }

    // Test the use of index buffers
    static const uint16_t indices[] = { 3, 2, 1, 0 };
    pl_pass_run(gpu, &(struct pl_pass_run_params) {
        .pass           = pass,
        .target         = fbo,
        .vertex_count   = PL_ARRAY_SIZE(indices),
        .vertex_data    = vertices,
        .index_data     = indices,
    });

    pl_pass_destroy(gpu, &pass);
    TEST_FBO_PATTERN(1e-6, "%s", "using indexed rendering");

    // Test the use of pl_dispatch
    pl_dispatch dp = pl_dispatch_create(gpu->log, gpu);
    pl_dispatch_profile(dp, getenv("PL_TEST_SHADER_PROFILE") != NULL);
    pl_shader sh = pl_dispatch_begin(dp);
    REQUIRE(pl_shader_custom(sh, &(struct pl_custom_shader) {
        .body       = "color = vec4(col, 1.0);",
        .input      = PL_SHADER_SIG_NONE,
        .output     = PL_SHADER_SIG_COLOR,
    }));

    REQUIRE(pl_dispatch_vertex(dp, &(struct pl_dispatch_vertex_params) {
        .shader         = &sh,
        .target         = fbo,
        .vertex_stride  = sizeof(struct vertex),
        .vertex_position_idx = 0,
        .num_vertex_attribs = 2,
        .vertex_attribs = (struct pl_vertex_attrib[]) {{
            .name   = "pos",
            .fmt    = pl_find_vertex_fmt(gpu, PL_FMT_FLOAT, 2),
            .offset = offsetof(struct vertex, pos),
        }, {
            .name   = "col",
            .fmt    = pl_find_vertex_fmt(gpu, PL_FMT_FLOAT, 3),
            .offset = offsetof(struct vertex, color),
        }},

        .vertex_type    = PL_PRIM_TRIANGLE_STRIP,
        .vertex_coords  = PL_COORDS_NORMALIZED,
        .vertex_count   = PL_ARRAY_SIZE(vertices),
        .vertex_data    = vertices,
    }));

    TEST_FBO_PATTERN(1e-6, "%s", "using custom vertices");

    static float src_data[FBO_H * FBO_W * 4] = {0};
    memcpy(src_data, test_data, sizeof(src_data));

    pl_tex src;
    src = pl_tex_create(gpu, &(struct pl_tex_params) {
        .format         = fbo_fmt,
        .w              = FBO_W,
        .h              = FBO_H,
        .storable       = fbo->params.storable,
        .sampleable     = true,
        .initial_data   = src_data,
    });

    if (fbo->params.storable) {
        // Test 1x1 blit, to make sure the scaling code runs
        REQUIRE(pl_tex_blit_compute(gpu, &(struct pl_tex_blit_params) {
            .src = src,
            .dst = fbo,
            .src_rc = {0, 0, 0, 1, 1, 1},
            .dst_rc = {0, 0, 0, FBO_W, FBO_H, 1},
            .sample_mode = PL_TEX_SAMPLE_NEAREST,
        }));

        // Test non-resizing blit, which uses the efficient imageLoad path
        REQUIRE(pl_tex_blit_compute(gpu, &(struct pl_tex_blit_params) {
            .src = src,
            .dst = fbo,
            .src_rc = {0, 0, 0, FBO_W, FBO_H, 1},
            .dst_rc = {0, 0, 0, FBO_W, FBO_H, 1},
            .sample_mode = PL_TEX_SAMPLE_NEAREST,
        }));

        TEST_FBO_PATTERN(1e-6, "%s", "pl_tex_blit_compute");
    }

    // Test encoding/decoding of all gamma functions, color spaces, etc.
    for (enum pl_color_transfer trc = 0; trc < PL_COLOR_TRC_COUNT; trc++) {
        struct pl_color_space test_csp = {
            .transfer = trc,
            .hdr.min_luma = PL_COLOR_HDR_BLACK,
        };
        sh = pl_dispatch_begin(dp);
        pl_shader_sample_nearest(sh, pl_sample_src( .tex = src ));
        pl_shader_delinearize(sh, &test_csp);
        pl_shader_linearize(sh, &test_csp);
        REQUIRE(pl_dispatch_finish(dp, pl_dispatch_params(
            .shader = &sh,
            .target = fbo,
        )));

        float epsilon = pl_color_transfer_is_hdr(trc) ? 1e-4 : 1e-6;
        TEST_FBO_PATTERN(epsilon, "transfer function: %s", pl_color_transfer_name(trc));
    }

    // Test scRGB. Mostly to make sure we output correct scale and out-of-gamut values.
    // BT.2020 LINEAR to scRGB with Display P3 display primaries.
    {
        static const float bt2020_in[][4] = {
            { 1.0f, 1.0f, 1.0f, 1.0f }, // white
            { 1.0f, 0.0f, 0.0f, 1.0f }, // red
            { 0.0f, 1.0f, 0.0f, 1.0f }, // green
            { 0.0f, 0.0f, 1.0f, 1.0f }, // blue
        };

        static const float clip_ref[][3] = {
            {  2.5375f,   2.5375f,   2.5375f  },
            {  4.2135f,  -0.3160f,  -0.0461f  },
            { -1.4911f,   2.8747f,  -0.2552f  },
            { -0.1849f,  -0.0212f,   2.8388f  },
        };

        static const float sat_ref[][3] = {
            {  2.5375f,   2.5375f,   2.5375f  },
            {  3.1083f,  -0.1067f,  -0.0464f  },
            { -0.5708f,   2.6442f,  -0.1995f  },
            {  0.0000f,   0.0000f,   2.7834f  },
        };

        const int N = PL_ARRAY_SIZE(bt2020_in);

        pl_tex bt2020_tex = pl_tex_create(gpu, &(struct pl_tex_params) {
            .format       = fbo_fmt,
            .w            = N,
            .h            = 1,
            .sampleable   = true,
            .initial_data = bt2020_in,
        });
        REQUIRE(bt2020_tex);

        pl_tex ref_fbo = pl_tex_create(gpu, &(struct pl_tex_params) {
            .format        = fbo_fmt,
            .w             = N,
            .h             = 1,
            .renderable    = true,
            .storable      = !!(fbo_fmt->caps & PL_FMT_CAP_STORABLE),
            .host_readable = true,
        });
        REQUIRE(ref_fbo);

        for (int g = 0; g < pl_num_gamut_map_functions; g++) {
            const float (*ref)[3] = NULL;
            if (pl_gamut_map_functions[g] == &pl_gamut_map_clip)
                ref = clip_ref;
            else if (pl_gamut_map_functions[g] == &pl_gamut_map_saturation)
                ref = sat_ref;

            if (!ref)
                continue;

            pl_shader_obj gmap_state = NULL;
            sh = pl_dispatch_begin(dp);
            pl_shader_sample_nearest(sh, pl_sample_src( .tex = bt2020_tex ));
            pl_shader_color_map(sh, &(struct pl_color_map_params) {
                                    .gamut_mapping = pl_gamut_map_functions[g],
                                },
                                (struct pl_color_space) {
                                    .primaries = PL_COLOR_PRIM_BT_2020,
                                    .transfer  = PL_COLOR_TRC_LINEAR,
                                },
                                (struct pl_color_space) {
                                    .primaries = PL_COLOR_PRIM_BT_709,
                                    .transfer  = PL_COLOR_TRC_SCRGB,
                                    .hdr.prim  = *pl_raw_primaries_get(PL_COLOR_PRIM_DISPLAY_P3),
                                }, &gmap_state, false);
            REQUIRE(pl_dispatch_finish(dp, pl_dispatch_params(
                .shader = &sh,
                .target = ref_fbo,
            )));
            pl_shader_obj_destroy(&gmap_state);

            static float p3_out[PL_ARRAY_SIZE(bt2020_in) * 4];
            REQUIRE(pl_tex_download(gpu, &(struct pl_tex_transfer_params) {
                .tex = ref_fbo,
                .ptr = p3_out,
            }));

            for (int i = 0; i < N; i++) {
                float *c = &p3_out[i * 4];
                REQUIRE_FEQ(c[0], ref[i][0], 1e-4f);
                REQUIRE_FEQ(c[1], ref[i][1], 1e-4f);
                REQUIRE_FEQ(c[2], ref[i][2], 1e-4f);
            }
        }

        pl_tex_destroy(gpu, &bt2020_tex);
        pl_tex_destroy(gpu, &ref_fbo);
    }

    for (enum pl_color_system sys = 0; sys < PL_COLOR_SYSTEM_COUNT; sys++) {
        if (sys == PL_COLOR_SYSTEM_DOLBYVISION)
            continue; // requires metadata
        sh = pl_dispatch_begin(dp);
        pl_shader_sample_nearest(sh, pl_sample_src( .tex = src ));
        pl_shader_encode_color(sh, &(struct pl_color_repr) { .sys = sys });
        pl_shader_decode_color_ex(sh, pl_color_decode_args(
            .repr = &(struct pl_color_repr) { .sys = sys },
        ));
        REQUIRE(pl_dispatch_finish(dp, &(struct pl_dispatch_params) {
            .shader = &sh,
            .target = fbo,
        }));

        float epsilon;
        switch (sys) {
        case PL_COLOR_SYSTEM_BT_2020_C:
        case PL_COLOR_SYSTEM_XYZ:
            epsilon = 1e-5;
            break;

        case PL_COLOR_SYSTEM_BT_2100_PQ:
        case PL_COLOR_SYSTEM_BT_2100_HLG:
            // These seem to be horrifically noisy and prone to breaking on
            // edge cases for some reason
            // TODO: figure out why!
            continue;

        default: epsilon = 1e-6; break;
        }

        TEST_FBO_PATTERN(epsilon, "color system: %s", pl_color_system_name(sys));
    }

    // Repeat this a few times to test the caching
    pl_cache cache = pl_cache_create(pl_cache_params( .log = gpu->log ));
    pl_gpu_set_cache(gpu, cache);
    for (int i = 0; i < 10; i++) {
        if (i == 5) {
            printf("Recreating pl_dispatch to test the caching\n");
            size_t size = pl_dispatch_save(dp, NULL);
            REQUIRE(size);
            uint8_t *cache_data = malloc(size);
            REQUIRE(cache_data);
            REQUIRE_CMP(pl_dispatch_save(dp, cache_data), ==, size, "zu");

            pl_dispatch_destroy(&dp);
            dp = pl_dispatch_create(gpu->log, gpu);
            pl_dispatch_profile(dp, getenv("PL_TEST_SHADER_PROFILE") != NULL);
            pl_dispatch_load(dp, cache_data);

            // Test to make sure the pass regenerates the same cache
            uint64_t hash = pl_str_hash((pl_str) { cache_data, size });
            REQUIRE_CMP(pl_dispatch_save(dp, NULL), ==, size, "zu");
            REQUIRE_CMP(pl_dispatch_save(dp, cache_data), ==, size, "zu");
            REQUIRE_CMP(pl_str_hash((pl_str) { cache_data, size }), ==, hash, PRIu64);
            free(cache_data);
        }

        sh = pl_dispatch_begin(dp);

        // For testing, force the use of CS if possible
        if (gpu->glsl.compute) {
            sh->type = SH_COMPUTE;
            sh->group_size[0] = 8;
            sh->group_size[1] = 8;
        }

        pl_shader_deband(sh, pl_sample_src( .tex = src ), pl_deband_params(
            .iterations     = 0,
            .grain          = 0.0,
        ));

        REQUIRE(pl_dispatch_finish(dp, &(struct pl_dispatch_params) {
            .shader = &sh,
            .target = fbo,
        }));
        TEST_FBO_PATTERN(1e-6, "deband iter %d", i);
    }

    pl_gpu_set_cache(gpu, NULL);
    pl_cache_destroy(&cache);

    // Test peak detection and readback if possible
    sh = pl_dispatch_begin(dp);
    pl_shader_sample_nearest(sh, pl_sample_src( .tex = src ));

    pl_shader_obj peak_state = NULL;
    struct pl_color_space csp_gamma22 = { .transfer = PL_COLOR_TRC_GAMMA22 };
    struct pl_peak_detect_params peak_params = { .minimum_peak = 0.01 };
    if (pl_shader_detect_peak(sh, csp_gamma22, &peak_state, &peak_params)) {
        REQUIRE(pl_dispatch_compute(dp, &(struct pl_dispatch_compute_params) {
            .shader = &sh,
            .width = fbo->params.w,
            .height = fbo->params.h,
        }));

        struct pl_hdr_metadata hdr;
        REQUIRE(pl_get_detected_hdr_metadata(peak_state, &hdr));

        float real_peak = 0, real_avg = 0;
        for (int y = 0; y < FBO_H; y++) {
            for (int x = 0; x < FBO_W; x++) {
                float *color = &src_data[(y * FBO_W + x) * 4];
                float luma = 0.212639f * powf(color[0], 2.2f) +
                             0.715169f * powf(color[1], 2.2f) +
                             0.072192f * powf(color[2], 2.2f);
                luma = pl_hdr_rescale(PL_HDR_NORM, PL_HDR_PQ, luma);
                real_peak = PL_MAX(real_peak, luma);
                real_avg += luma;
            }
        }
        real_avg = real_avg / (FBO_W * FBO_H);
        REQUIRE_FEQ(hdr.max_pq_y, real_peak, 1e-4);
        REQUIRE_FEQ(hdr.avg_pq_y, real_avg,  1e-3);
    }

    pl_dispatch_abort(dp, &sh);
    pl_shader_obj_destroy(&peak_state);

    // Test film grain synthesis
    pl_shader_obj grain = NULL;
    struct pl_film_grain_params grain_params = {
        .tex = src,
        .components = 3,
        .component_mapping = { 0, 1, 2},
        .repr = &(struct pl_color_repr) {
            .sys = PL_COLOR_SYSTEM_BT_709,
            .levels = PL_COLOR_LEVELS_LIMITED,
            .bits = { .color_depth = 10, .sample_depth = 10 },
        },
    };

    for (int i = 0; i < 2; i++) {
        grain_params.data.type = PL_FILM_GRAIN_AV1;
        grain_params.data.params.av1 = av1_grain_data;
        grain_params.data.params.av1.overlap = !!i;
        grain_params.data.seed = rand();

        sh = pl_dispatch_begin(dp);
        pl_shader_film_grain(sh, &grain, &grain_params);
        REQUIRE(pl_dispatch_finish(dp, &(struct pl_dispatch_params) {
            .shader = &sh,
            .target = fbo,
        }));
    }

    if (gpu->glsl.compute) {
        grain_params.data.type = PL_FILM_GRAIN_H274;
        grain_params.data.params.h274 = h274_grain_data;
        grain_params.data.seed = rand();

        sh = pl_dispatch_begin(dp);
        pl_shader_film_grain(sh, &grain, &grain_params);
        REQUIRE(pl_dispatch_finish(dp, &(struct pl_dispatch_params) {
            .shader = &sh,
            .target = fbo,
        }));
    }
    pl_shader_obj_destroy(&grain);

    // Test custom shaders
    struct pl_custom_shader custom = {
        .header =
            "vec3 invert(vec3 color)            \n"
            "{                                  \n"
            "    return vec3(1.0) - color;      \n"
            "}                                  \n",

        .body =
            "color = vec4(gl_FragCoord.xy, 0.0, 1.0);   \n"
            "color.rgb = invert(color.rgb) + offset;    \n",

        .input = PL_SHADER_SIG_NONE,
        .output = PL_SHADER_SIG_COLOR,

        .num_variables = 1,
        .variables = &(struct pl_shader_var) {
            .var = pl_var_float("offset"),
            .data = &(float) { 0.1 },
        },
    };

    sh = pl_dispatch_begin(dp);
    REQUIRE(pl_shader_custom(sh, &custom));
    REQUIRE(pl_dispatch_finish(dp, &(struct pl_dispatch_params) {
        .shader = &sh,
        .target = fbo,
    }));

    // Test dolbyvision
    struct pl_color_repr repr = {
        .sys = PL_COLOR_SYSTEM_DOLBYVISION,
        .dovi = &dovi_meta,
    };

    sh = pl_dispatch_begin(dp);
    pl_shader_sample_direct(sh, pl_sample_src( .tex = src ));
    pl_shader_decode_color_ex(sh, pl_color_decode_args( .repr = &repr ));
    REQUIRE(pl_dispatch_finish(dp, &(struct pl_dispatch_params) {
        .shader = &sh,
        .target = fbo,
    }));

    // Test deinterlacing
    sh = pl_dispatch_begin(dp);
    pl_shader_deinterlace(sh, pl_deinterlace_source( .cur = pl_field_pair(src) ), NULL);
    REQUIRE(pl_dispatch_finish(dp, pl_dispatch_params(
        .shader = &sh,
        .target = fbo,
    )));

    // Test error diffusion
    if (fbo->params.storable) {
        for (int i = 0; i < pl_num_error_diffusion_kernels; i++) {
            const struct pl_error_diffusion_kernel *k = pl_error_diffusion_kernels[i];
            printf("- testing error diffusion kernel '%s'\n", k->name);
            sh = pl_dispatch_begin(dp);
            bool ok = pl_shader_error_diffusion(sh, pl_error_diffusion_params(
                .input_tex  = src,
                .output_tex = fbo,
                .new_depth  = 8,
                .kernel     = k,
            ));

            if (!ok) {
                fprintf(stderr, "kernel '%s' exceeds GPU limits, skipping...\n", k->name);
                continue;
            }

            REQUIRE(pl_dispatch_compute(dp, pl_dispatch_compute_params(
                .shader = &sh,
                .dispatch_size = {1, 1, 1},
            )));
        }
    }

    pl_dispatch_destroy(&dp);
    pl_tex_destroy(gpu, &src);
    pl_tex_destroy(gpu, &fbo);
}

static void pl_scaler_tests(pl_gpu gpu)
{
    pl_fmt src_fmt = pl_find_fmt(gpu, PL_FMT_FLOAT, 1, 16, 32, PL_FMT_CAP_LINEAR);
    pl_fmt fbo_fmt = pl_find_fmt(gpu, PL_FMT_FLOAT, 1, 16, 32, PL_FMT_CAP_RENDERABLE);
    if (!src_fmt || !fbo_fmt)
        return;
    printf("pl_scaler_tests:\n");

    float *fbo_data = NULL;
    pl_shader_obj lut = NULL;

    static float data_5x5[5][5] = {
        { 0, 0, 0, 0, 0 },
        { 0, 0, 0, 0, 0 },
        { 0, 0, 1, 0, 0 },
        { 0, 0, 0, 0, 0 },
        { 0, 0, 0, 0, 0 },
    };

    pl_tex dot5x5 = pl_tex_create(gpu, &(struct pl_tex_params) {
        .w              = 5,
        .h              = 5,
        .format         = src_fmt,
        .sampleable     = true,
        .initial_data   = &data_5x5[0][0],
    });

    struct pl_tex_params fbo_params = {
        .w              = 100,
        .h              = 100,
        .format         = fbo_fmt,
        .renderable     = true,
        .storable       = fbo_fmt->caps & PL_FMT_CAP_STORABLE,
        .host_readable  = fbo_fmt->caps & PL_FMT_CAP_HOST_READABLE,
    };

    pl_tex fbo = pl_tex_create(gpu, &fbo_params);
    pl_dispatch dp = pl_dispatch_create(gpu->log, gpu);
    pl_dispatch_profile(dp, getenv("PL_TEST_SHADER_PROFILE") != NULL);
    if (!dot5x5 || !fbo || !dp)
        goto error;

    pl_shader sh = pl_dispatch_begin(dp);
    REQUIRE(pl_shader_sample_polar(sh,
        pl_sample_src(
            .tex        = dot5x5,
            .new_w      = fbo->params.w,
            .new_h      = fbo->params.h,
        ),
        pl_sample_filter_params(
            .filter     = pl_filter_ewa_lanczos,
            .lut        = &lut,
            .no_compute = !fbo->params.storable,
        )
    ));
    REQUIRE(pl_dispatch_finish(dp, &(struct pl_dispatch_params) {
        .shader = &sh,
        .target = fbo,
    }));

    if (fbo->params.host_readable) {
        fbo_data = malloc(fbo->params.w * fbo->params.h * sizeof(float));
        REQUIRE(pl_tex_download(gpu, &(struct pl_tex_transfer_params) {
            .tex            = fbo,
            .ptr            = fbo_data,
        }));

#ifdef PRINT_OUTPUT
        int max = 255;
        printf("P2\n%d %d\n%d\n", fbo->params.w, fbo->params.h, max);
        for (int y = 0; y < fbo->params.h; y++) {
            for (int x = 0; x < fbo->params.w; x++) {
                float v = fbo_data[y * fbo->params.h + x];
                printf("%d ", (int) round(fmin(fmax(v, 0.0), 1.0) * max));
            }
            printf("\n");
        }
#endif
    }

error:
    free(fbo_data);
    pl_shader_obj_destroy(&lut);
    pl_dispatch_destroy(&dp);
    pl_tex_destroy(gpu, &dot5x5);
    pl_tex_destroy(gpu, &fbo);
}

static const char *test_luts[] = {

    "TITLE \"1D identity\"  \n"
    "LUT_1D_SIZE 2          \n"
    "0.0 0.0 0.0            \n"
    "1.0 1.0 1.0            \n",

    "TITLE \"3D identity\"  \n"
    "LUT_3D_SIZE 2          \n"
    "0.0 0.0 0.0            \n"
    "1.0 0.0 0.0            \n"
    "0.0 1.0 0.0            \n"
    "1.0 1.0 0.0            \n"
    "0.0 0.0 1.0            \n"
    "1.0 0.0 1.0            \n"
    "0.0 1.0 1.0            \n"
    "1.0 1.0 1.0            \n"

};

static bool frame_passthrough(pl_gpu gpu, pl_tex *tex,
                              const struct pl_source_frame *src, struct pl_frame *out_frame)
{
    const struct pl_frame *frame = src->frame_data;
    *out_frame = *frame;
    return true;
}

static enum pl_queue_status get_frame_ptr(struct pl_source_frame *out_frame,
                                          const struct pl_queue_params *qparams)
{
    const struct pl_source_frame **pframe = qparams->priv;
    if (!(*pframe)->frame_data)
        return PL_QUEUE_EOF;

    *out_frame = *(*pframe)++;
    return PL_QUEUE_OK;
}

static void render_info_cb(void *priv, const struct pl_render_info *info)
{
    printf("{%d} Executed shader: %s\n", info->index,
           info->pass->shader->description);
}

struct color_hook_test {
    enum pl_hook_stage stage;
    const char *body;
    int calls;
    float gain;
    const struct pl_color_map_params *mapping;
};

// Exercise both hook transports at the renderer's JzAzBz mapping boundary.
static struct pl_hook_res color_map_test_hook(void *priv,
                                              const struct pl_hook_params *params)
{
    struct color_hook_test *test = priv;
    test->calls++;
    REQUIRE(params->stage == PL_DEF(test->stage, PL_HOOK_TONE_MAP));
    REQUIRE(params->color_map);
    REQUIRE(params->color_map->state);
    REQUIRE(params->color_map_params == test->mapping);
    REQUIRE(pl_color_space_equal(&params->color_map->src, params->orig_color));

    pl_shader sh = params->sh;
    if (params->tex) {
        sh = pl_dispatch_begin(params->dispatch);
        pl_shader_sample_direct(sh, pl_sample_src( .tex = params->tex ));
    }

    REQUIRE(pl_shader_custom(sh, &(struct pl_custom_shader) {
        .body = PL_DEF(test->body, "color.rgb += vec3(0.0 * gain);"),
        .input = PL_SHADER_SIG_COLOR,
        .output = PL_SHADER_SIG_COLOR,
        .output_w = pl_rect_w(params->rect),
        .output_h = pl_rect_h(params->rect),
        .num_variables = test->body ? 0 : 1,
        .variables = &(struct pl_shader_var) {
            .var = pl_var_float("gain"),
            .data = &test->gain,
        },
    }));

    struct pl_hook_res result = {
        .output = PL_HOOK_SIG_COLOR,
        .sh = sh,
        .repr = params->repr,
        .color = params->color,
        .components = params->components,
        .rect = params->rect,
    };
    if (params->tex) {
        result.tex = params->get_tex(params->priv, params->tex->params.w,
                                                   params->tex->params.h);
        REQUIRE(result.tex);
        REQUIRE(pl_dispatch_finish(params->dispatch, pl_dispatch_params(
            .shader = &sh,
            .target = result.tex,
        )));
        result.output = PL_HOOK_SIG_TEX;
        result.sh = NULL;
    }
    return result;
}

static void color_test_count_pass(void *priv, const struct pl_render_info *info)
{
    int *passes = priv;
    (*passes)++;
}

static void color_test_read(pl_gpu gpu, pl_tex tex, float pixel[4])
{
    REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(.tex = tex, .ptr = pixel)));
}

static pl_shader color_test_constant(pl_dispatch dp, const float pixel[4])
{
    pl_shader sh = pl_dispatch_begin(dp);
    REQUIRE(pl_shader_custom(sh, &(struct pl_custom_shader) {
        .body = "color = test_pixel;",
        .input = PL_SHADER_SIG_NONE,
        .output = PL_SHADER_SIG_COLOR,
        .num_variables = 1,
        .variables = &(struct pl_shader_var) {
            .var = pl_var_vec4("test_pixel"),
            .data = pixel,
        },
    }));
    return sh;
}

// Conversion-only between two native color spaces.
static void color_test_convert(pl_shader sh, const struct pl_color_space *src,
                               const struct pl_color_space *dst)
{
    pl_shader_color_convert_ex(sh, &(struct pl_color_domain) {.color = *src},
                               &(struct pl_color_domain) {.color = *dst});
}

static void pl_color_pipeline_tests(pl_gpu gpu)
{
    pl_fmt fmt = pl_find_fmt(gpu, PL_FMT_FLOAT, 4, 32, 32,
                             PL_FMT_CAP_RENDERABLE | PL_FMT_CAP_LINEAR |
                             PL_FMT_CAP_HOST_READABLE);
    if (!fmt)
        return;
    printf("pl_color_pipeline_tests:\n");

    const float pixel[4] = {0.25f, 0.5f, 0.75f, 1.0f};
    float actual[4], reference[4];
    pl_tex source = pl_tex_create(gpu, pl_tex_params(
        .w = 1, .h = 1, .format = fmt, .sampleable = true,
        .initial_data = pixel,
    ));
    pl_tex target_tex = pl_tex_create(gpu, pl_tex_params(
        .w = 1, .h = 1, .format = fmt, .renderable = true,
        .host_readable = true,
    ));
    REQUIRE(source && target_tex);
    pl_renderer rr = pl_renderer_create(gpu->log, gpu);
    pl_dispatch dp = pl_dispatch_create(gpu->log, gpu);
    pl_dispatch_profile(dp, getenv("PL_TEST_SHADER_PROFILE") != NULL);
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
    target.planes[0].texture = target_tex;
    const struct pl_frame original = image;
    struct color_hook_test test = { .gain = 1.0f };
    struct pl_hook hook = {
        .stages = PL_HOOK_TONE_MAP,
        .color_input = {.working_space = PL_COLOR_WORKING_JZAZBZ},
        .color_output = {.working_space = PL_COLOR_WORKING_JZAZBZ},
        .input = PL_HOOK_SIG_COLOR,
        .priv = &test,
        .hook = color_map_test_hook,
        .signature = 1,
    };
    const struct pl_hook *hooks[] = { &hook };
    struct pl_render_params params = {
        .hooks = hooks,
        .num_hooks = PL_ARRAY_SIZE(hooks),
    };
    uint64_t signature = 100;
    const struct pl_frame_mix mix = {
        .num_frames = 1,
        .frames = (const struct pl_frame *[]) { &image },
        .signatures = &signature,
        .timestamps = (float[]) { 0 },
        .vsync_duration = 1,
    };

    for (int texture = 0; texture < 2; texture++) {
        printf("- color mapping %s transport and frame cache\n", texture ? "TEX" : "COLOR");
        pl_renderer_flush_cache(rr);
        hook.input = texture ? PL_HOOK_SIG_TEX : PL_HOOK_SIG_COLOR;
        test.calls = 0;
        test.gain = 1.0f;
        REQUIRE(pl_render_image_mix(rr, &mix, &target, &params));
        for (int repeat = 0; repeat < 3; repeat++)
            REQUIRE(pl_render_image_mix(rr, &mix, &target, &params));
        REQUIRE_CMP(test.calls, ==, 1, "d");
        color_test_read(gpu, target_tex, actual);
        for (int c = 0; c < 4; c++)
            REQUIRE_FEQ(actual[c], pixel[c], 2e-3);

        // An application settings revision invalidates the cached hook result.
        test.gain = 0.5f;
        hook.signature++;
        REQUIRE(pl_render_image_mix(rr, &mix, &target, &params));
        REQUIRE(pl_render_image_mix(rr, &mix, &target, &params));
        REQUIRE_CMP(test.calls, ==, 2, "d");
        color_test_read(gpu, target_tex, actual);
        for (int c = 0; c < 4; c++)
            REQUIRE_FEQ(actual[c], pixel[c], 2e-3);
        REQUIRE_FEQ(actual[3], 1.0f, 2e-3);
        signature++;
        REQUIRE(pl_render_image_mix(rr, &mix, &target, &params));
        REQUIRE(pl_render_image_mix(rr, &mix, &target, &params));
        REQUIRE_CMP(test.calls, ==, 3, "d");
        REQUIRE_MEMEQ(&image, &original, sizeof(image));
        REQUIRE(pl_renderer_get_errors(rr).errors == PL_RENDER_ERR_NONE);
    }

    // Identity external tone mapping must retain native gamut mapping.
    // Equal luminance ranges make the native reference tone stage a no-op.
    printf("- injected tone mapping retains native gamut mapping\n");
    image.color = linear;
    image.color.primaries = PL_COLOR_PRIM_BT_2020;
    image.color.hdr.prim = *pl_raw_primaries_get(PL_COLOR_PRIM_BT_2020);
    target.color = linear;
    struct pl_color_map_params mapping = pl_color_map_default_params;
    mapping.tone_mapping_function = &pl_tone_map_clip;
    params = (struct pl_render_params) {
        .color_map_params = &mapping,
        .hooks = hooks,
        .num_hooks = 1,
    };
    test.mapping = &mapping;
    test.gain = 1.0f;
    pl_shader sh;
    const struct pl_gamut_map_function *methods[] = {
        &pl_gamut_map_clip, &pl_gamut_map_perceptual, &pl_gamut_map_saturation,
    };
    float clipped[4];
    for (int method = 0; method < PL_ARRAY_SIZE(methods); method++) {
        mapping.gamut_mapping = methods[method];
        pl_shader_obj state = NULL;
        sh = color_test_constant(dp, pixel);
        pl_shader_color_map_ex(sh, &mapping, pl_color_map_args(
            .src = image.color, .dst = target.color, .state = &state));
        REQUIRE(pl_dispatch_finish(dp, pl_dispatch_params(.shader = &sh, .target = target_tex)));
        color_test_read(gpu, target_tex, reference);
        if (method == 0)
            memcpy(clipped, reference, sizeof(clipped));
        if (method == 2) {
            float difference = 0;
            for (int c = 0; c < 3; c++)
                difference += fabsf(reference[c] - clipped[c]);
            REQUIRE(difference > 0.01f);
        }
        for (int texture = 0; texture < 2; texture++) {
            hook.input = texture ? PL_HOOK_SIG_TEX : PL_HOOK_SIG_COLOR;
            REQUIRE(pl_render_image(rr, &image, &target, &params));
            color_test_read(gpu, target_tex, actual);
            for (int c = 0; c < 4; c++)
                REQUIRE_FEQ(actual[c], reference[c], 2e-3);
        }
        pl_shader_obj_destroy(&state);
    }

    // Conversion-only preserves absolute luminance even above target max_luma.
    printf("- conversion-only luminance and round trip\n");
    struct pl_color_space hdr_linear = linear, pq = pl_color_space_hdr10;
    hdr_linear.primaries = PL_COLOR_PRIM_BT_2020;
    hdr_linear.hdr.max_luma = 4000;
    pq.hdr.max_luma = 100;
    const struct pl_color_space saved_linear = hdr_linear, saved_pq = pq;
    const float bright[4] = {4.0f, 2.0f, 1.0f, 1.0f};
    sh = color_test_constant(dp, bright);
    color_test_convert(sh, &hdr_linear, &pq);
    REQUIRE(pl_dispatch_finish(dp, pl_dispatch_params(.shader = &sh, .target = target_tex)));
    color_test_read(gpu, target_tex, actual);
    for (int c = 0; c < 3; c++)
        REQUIRE_FEQ(actual[c], pl_hdr_rescale(PL_HDR_NORM, PL_HDR_PQ, bright[c]), 2e-4);
    sh = color_test_constant(dp, bright);
    color_test_convert(sh, &hdr_linear, &pq);
    color_test_convert(sh, &pq, &hdr_linear);
    // Also exercise a real RGB basis conversion in both directions.
    color_test_convert(sh, &hdr_linear, &linear);
    color_test_convert(sh, &linear, &hdr_linear);
    REQUIRE(pl_dispatch_finish(dp, pl_dispatch_params(.shader = &sh, .target = target_tex)));
    color_test_read(gpu, target_tex, actual);
    for (int c = 0; c < 4; c++)
        REQUIRE_FEQ(actual[c], bright[c], 2e-3);
    REQUIRE_MEMEQ(&hdr_linear, &saved_linear, sizeof(hdr_linear));
    REQUIRE_MEMEQ(&pq, &saved_pq, sizeof(pq));

    // The injected mapping helpers fold source primaries -> modified LMS and
    // modified LMS -> destination primaries into one matrix in each direction.
    printf("- direct JzAzBz conversion round trip\n");
    sh = color_test_constant(dp, pixel);
    const struct pl_color_domain native = {.color = linear};
    const struct pl_color_domain jab = {.working_space = PL_COLOR_WORKING_JZAZBZ};
    pl_shader_color_convert_ex(sh, &native, &jab);
    pl_shader_color_convert_ex(sh, &jab, &native);
    REQUIRE(pl_dispatch_finish(dp, pl_dispatch_params(.shader = &sh, .target = target_tex)));
    color_test_read(gpu, target_tex, actual);
    for (int c = 0; c < 4; c++)
        REQUIRE_FEQ(actual[c], pixel[c], 2e-3);

    if (gpu->limits.max_tex_3d_dim && gpu->glsl.version > 100) {
        printf("- native LUT interpolation and render cache\n");
        // Only the (1,1,1) corner is white: tetrahedral gives min(R,G,B),
        // while trilinear gives R*G*B. This distinguishes real sampling.
        const float lut_data[24] = { [21] = 1, [22] = 1, [23] = 1 };
        struct pl_custom_lut lut = {
            .signature = 50, .size = {2, 2, 2}, .data = lut_data,
        };
        pl_shader_obj lut_state = NULL;
        image = original;
        target.color = linear;
        params = (struct pl_render_params) { .lut = &lut, .lut_type = PL_LUT_NATIVE };
        pl_renderer_flush_cache(rr);
        for (int mode = 0; mode < 3; mode++) {
            // The first zero-initialized value checks the historic default;
            // changing just interpolation also tests both GPU and frame caches.
            if (mode)
                lut.interpolation = mode == 1 ? PL_LUT_LINEAR : PL_LUT_TETRAHEDRAL;
            float expected = mode == 1 ? 0.09375f : 0.25f;
            sh = color_test_constant(dp, pixel);
            pl_shader_custom_lut(sh, &lut, &lut_state);
            REQUIRE(pl_dispatch_finish(dp, pl_dispatch_params(.shader = &sh, .target = target_tex)));
            color_test_read(gpu, target_tex, actual);
            for (int c = 0; c < 3; c++)
                REQUIRE_FEQ(actual[c], expected, 2e-3);
            REQUIRE(pl_render_image_mix(rr, &mix, &target, &params));
            REQUIRE(pl_render_image_mix(rr, &mix, &target, &params));
            color_test_read(gpu, target_tex, actual);
            for (int c = 0; c < 3; c++)
                REQUIRE_FEQ(actual[c], expected, 2e-3);
        }
        pl_shader_obj_destroy(&lut_state);
    }

    // Independent replacements run in semantic order, regardless of list
    // order. Unequal HDR/gamut metadata would make native mapping nontrivial:
    // the expected affine result detects accidentally applying it as well.
    printf("- three independent replacement stages\n");
    image = original;
    image.color.primaries = PL_COLOR_PRIM_BT_2020;
    image.color.hdr.max_luma = 4000;
    image.color.hdr.prim = *pl_raw_primaries_get(PL_COLOR_PRIM_BT_2020);
    target.color = linear;
    struct pl_color_domain rgb2020 = {.color = linear};
    rgb2020.color.primaries = PL_COLOR_PRIM_BT_2020;
    struct color_hook_test stage_tests[] = {
        {.stage = PL_HOOK_TONE_MAP, .body = "color.rgb *= 2.0;"},
        {.stage = PL_HOOK_GAMUT_MAP, .body = "color.rgb += vec3(0.05);"},
        {.stage = PL_HOOK_COLOR_CONVERT, .body = "color.rgb *= 0.8;"},
    };
    struct pl_hook stages[3];
    for (int i = 0; i < 3; i++) {
        stages[i] = (struct pl_hook) {
            .stages = stage_tests[i].stage, .input = PL_HOOK_SIG_COLOR,
            .hook = color_map_test_hook, .priv = &stage_tests[i],
            .signature = 5000 + i,
            .color_input = rgb2020, .color_output = rgb2020,
        };
    }
    stages[2].color_output.color = linear;
    const struct pl_hook *stage_hooks[] = {&stages[2], &stages[1], &stages[0]};
    int passes = 0;
    params = (struct pl_render_params) {
        .hooks = stage_hooks, .num_hooks = 3,
        .info_callback = color_test_count_pass, .info_priv = &passes,
    };
    REQUIRE(pl_render_image(rr, &image, &target, &params));
    REQUIRE(passes == 1); // COLOR replacements remain fused with sampling/output.
    color_test_read(gpu, target_tex, actual);
    for (int c = 0; c < 3; c++) {
        REQUIRE_FEQ(actual[c], (pixel[c] * 2.0f + 0.05f) * 0.8f, 2e-4);
        REQUIRE(stage_tests[c].calls == 1);
    }
    REQUIRE_FEQ(actual[3], pixel[3], 2e-4);

    // Cross-model boundaries and luminance units preserve a physical signal.
    printf("- explicit color domains and linear luminance units\n");
    struct pl_color_domain domains[] = {
        {.color = linear}, {.color = pq},
        {.color = linear, .linear_scale = 1.0f},
        {.working_space = PL_COLOR_WORKING_IPT}, {.working_space = PL_COLOR_WORKING_JZAZBZ},
        {.working_space = PL_COLOR_WORKING_LMS},
        {.working_space = PL_COLOR_WORKING_LMS, .linear_scale = 1.0f},
    };
    const struct pl_color_domain origin = {.color = linear};
    for (int a = 0; a < PL_ARRAY_SIZE(domains); a++) {
        for (int b = 0; b < PL_ARRAY_SIZE(domains); b++) {
            sh = color_test_constant(dp, pixel);
            pl_shader_color_convert_ex(sh, &origin, &domains[a]);
            pl_shader_color_convert_ex(sh, &domains[a], &domains[b]);
            pl_shader_color_convert_ex(sh, &domains[b], &origin);
            REQUIRE(pl_dispatch_finish(dp, pl_dispatch_params(.shader = &sh, .target = target_tex)));
            color_test_read(gpu, target_tex, actual);
            for (int c = 0; c < 4; c++)
                REQUIRE_FEQ(actual[c], pixel[c], 2e-3);
        }
    }
    // Compare merged native conversion chains with explicitly separated calls.
    // Covers each native representation, ranges, alpha and transfer barriers.
    printf("- merged versus sequential native color conversion\n");
    for (int sys = PL_COLOR_SYSTEM_UNKNOWN; sys < PL_COLOR_SYSTEM_COUNT; sys++) {
        if (sys == PL_COLOR_SYSTEM_DOLBYVISION) // native encoder has no inverse
            continue;
        for (int variant = 0; variant < 4; variant++) {
            struct pl_color_repr repr = {
                .sys = sys,
                .levels = variant & 1 ? PL_COLOR_LEVELS_LIMITED : PL_COLOR_LEVELS_FULL,
                .alpha = variant & 2 ? PL_ALPHA_PREMULTIPLIED : PL_ALPHA_INDEPENDENT,
                .bits = {.sample_depth = 16, .color_depth = 10, .bit_shift = 6},
            };
            struct pl_color_space src = linear, dst = linear;
            if (variant & 1)
                src.transfer = dst.transfer = PL_COLOR_TRC_SRGB;
            dst.primaries = PL_COLOR_PRIM_BT_2020;
            for (int merged = 0; merged < 2; merged++) {
                sh = color_test_constant(dp, (float[]) {0.25f, 0.5f, 0.75f, 0.8f});
                struct pl_color_repr decoded = repr;
                pl_shader_decode_color(sh, &decoded, NULL);
                if (!merged) sh_color_transform_flush(sh);
                color_test_convert(sh, &src, &dst);
                if (!merged) sh_color_transform_flush(sh);
                pl_shader_encode_color(sh, &repr);
                REQUIRE(pl_dispatch_finish(dp, pl_dispatch_params(.shader = &sh, .target = target_tex)));
                color_test_read(gpu, target_tex, merged ? actual : reference);
            }
            for (int c = 0; c < 4; c++)
                REQUIRE_FEQ(actual[c], reference[c], 2e-3);
        }
    }

    // Identity injection must preserve the surrounding native operations.
    printf("- injected tone mapping preserves cone simulation and LUT priority\n");
    image = original;
    target.color = linear;
    test.mapping = NULL;
    const float dim_lut_data[] = { 0, 0, 0, 0.5f, 0.5f, 0.5f };
    const struct pl_custom_lut dim_lut = {
        .signature = 1001, .size = {2, 0, 0}, .data = dim_lut_data,
        .color_in = linear, .color_out = linear,
    };
    for (int effect = 0; effect < 4; effect++) {
        params = (struct pl_render_params) {
            .cone_params = effect == 0 ? &pl_vision_protanopia : NULL,
            .lut = effect ? &dim_lut : NULL,
            .lut_type = effect == 1 ? PL_LUT_NATIVE :
                        effect == 2 ? PL_LUT_NORMALIZED : PL_LUT_CONVERSION,
        };
        REQUIRE(pl_render_image(rr, &image, &target, &params));
        color_test_read(gpu, target_tex, reference);
        REQUIRE(fabsf(reference[0] - pixel[0]) + fabsf(reference[1] - pixel[1]) +
                fabsf(reference[2] - pixel[2]) > 0.01f);
        params.hooks = hooks;
        params.num_hooks = 1;
        for (int texture = 0; texture < 2; texture++) {
            hook.input = texture ? PL_HOOK_SIG_TEX : PL_HOOK_SIG_COLOR;
            test.calls = 0;
            REQUIRE(pl_render_image(rr, &image, &target, &params));
            color_test_read(gpu, target_tex, actual);
            for (int c = 0; c < 4; c++)
                REQUIRE_FEQ(actual[c], reference[c], 2e-3);
            REQUIRE(test.calls == (effect == 3 ? 0 : 1));
        }
    }

    REQUIRE(pl_renderer_get_errors(rr).errors == PL_RENDER_ERR_NONE);
    pl_dispatch_destroy(&dp);
    pl_renderer_destroy(&rr);
    pl_tex_destroy(gpu, &source);
    pl_tex_destroy(gpu, &target_tex);
}

static void pl_render_tests(pl_gpu gpu)
{
    pl_tex img_tex = NULL, fbo = NULL;
    pl_renderer rr = NULL;
    printf("pl_render_tests:\n");

    enum { width = 50, height = 50 };
    static float data[width][height];
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++)
            data[y][x] = RANDOM;
    }

    struct pl_plane img_plane = {0};
    struct pl_plane_data plane_data = {
        .type = PL_FMT_FLOAT,
        .width = width,
        .height = height,
        .component_size = { 8 * sizeof(float) },
        .component_map  = { 0 },
        .pixel_stride = sizeof(float),
        .pixels = data,
    };

    if (!pl_recreate_plane(gpu, NULL, &fbo, &plane_data))
        return;

    if (!pl_upload_plane(gpu, &img_plane, &img_tex, &plane_data))
        goto error;

    rr = pl_renderer_create(gpu->log, gpu);
    pl_tex_clear_ex(gpu, fbo, (union pl_clear_color){0});

    struct pl_frame image = {
        .num_planes     = 1,
        .planes         = { img_plane },
        .repr = {
            .sys        = PL_COLOR_SYSTEM_BT_709,
            .levels     = PL_COLOR_LEVELS_FULL,
        },
        .color          = pl_color_space_srgb,
    };

    struct pl_frame target = {
        .num_planes     = 1,
        .planes         = {{
            .texture            = fbo,
            .components         = 3,
            .component_mapping  = {0, 1, 2},
        }},
        .repr = {
            .sys        = PL_COLOR_SYSTEM_RGB,
            .levels     = PL_COLOR_LEVELS_FULL,
            .bits.color_depth = 32,
        },
        .color          = pl_color_space_srgb,
    };

    REQUIRE(pl_render_image(rr, &image, &target, NULL));
    REQUIRE(pl_renderer_get_errors(rr).errors == PL_RENDER_ERR_NONE);

    // TODO: embed a reference texture and ensure it matches

    // Test a bunch of different params
#define TEST(SNAME, STYPE, DEFAULT, FIELD, LIMIT)                       \
    do {                                                                \
        for (int i = 0; i <= LIMIT; i++) {                              \
            printf("- testing `" #STYPE "." #FIELD " = %d`\n", i);        \
            struct pl_render_params params = pl_render_default_params;  \
            params.profile = getenv("PL_TEST_SHADER_PROFILE") != NULL; \
            params.force_dither = true;                                 \
            struct STYPE tmp = DEFAULT;                                 \
            tmp.FIELD = i;                                              \
            params.SNAME = &tmp;                                        \
            REQUIRE(pl_render_image(rr, &image, &target, &params));     \
            pl_gpu_flush(gpu);                                          \
            REQUIRE(pl_renderer_get_errors(rr).errors == PL_RENDER_ERR_NONE); \
        }                                                               \
    } while (0)

#define TEST_PARAMS(NAME, FIELD, LIMIT) \
    TEST(NAME##_params, pl_##NAME##_params, pl_##NAME##_default_params, FIELD, LIMIT)

    image.crop.x1 = width / 2.0;
    image.crop.y1 = height / 2.0;
    for (int i = 0; i < pl_num_scale_filters; i++) {
        struct pl_render_params params = pl_render_default_params;
        params.upscaler = pl_scale_filters[i].filter;
        printf("- testing `params.upscaler = /* %s */`\n", pl_scale_filters[i].name);
        REQUIRE(pl_render_image(rr, &image, &target, &params));
        pl_gpu_flush(gpu);
        REQUIRE(pl_renderer_get_errors(rr).errors == PL_RENDER_ERR_NONE);
    }
    image.crop.x1 = image.crop.y1 = 0;

    target.crop.x1 = width / 2.0;
    target.crop.y1 = height / 2.0;
    for (int i = 0; i < pl_num_scale_filters; i++) {
        struct pl_render_params params = pl_render_default_params;
        params.downscaler = pl_scale_filters[i].filter;
        printf("- testing `params.downscaler = /* %s */`\n", pl_scale_filters[i].name);
        REQUIRE(pl_render_image(rr, &image, &target, &params));
        pl_gpu_flush(gpu);
        REQUIRE(pl_renderer_get_errors(rr).errors == PL_RENDER_ERR_NONE);
    }
    target.crop.x1 = target.crop.y1 = 0;

    TEST_PARAMS(deband, iterations, 3);
    TEST_PARAMS(sigmoid, center, 1);
    TEST_PARAMS(color_map, intent, PL_INTENT_ABSOLUTE_COLORIMETRIC);
    TEST_PARAMS(dither, method, PL_DITHER_WHITE_NOISE);
    TEST_PARAMS(dither, temporal, true);
    TEST_PARAMS(distort, alpha_mode, PL_ALPHA_INDEPENDENT);
    TEST_PARAMS(distort, constrain, true);
    TEST_PARAMS(distort, bicubic, true);
    TEST(cone_params, pl_cone_params, pl_vision_deuteranomaly, strength, 0);

    // Test gamma-correct dithering
    target.repr.bits.color_depth = 2;
    TEST_PARAMS(dither, transfer, PL_COLOR_TRC_GAMMA22);
    target.repr.bits.color_depth = 32;

    // Test HDR tone mapping
    image.color = pl_color_space_hdr10;
    TEST_PARAMS(color_map, visualize_lut, true);
    if (gpu->limits.max_ssbo_size)
        TEST_PARAMS(peak_detect, allow_delayed, true);

    // Test inverse tone-mapping and pure BPC
    image.color.hdr.max_luma = 1000;
    target.color.hdr.max_luma = 4000;
    target.color.hdr.min_luma = 0.02;
    TEST_PARAMS(color_map, inverse_tone_mapping, true);

    image.color = pl_color_space_srgb;
    target.color = pl_color_space_srgb;

    // Test some misc stuff
    struct pl_render_params params = pl_render_default_params;
    params.color_adjustment = &(struct pl_color_adjustment) {
        .brightness = 0.1,
        .contrast = 0.9,
        .saturation = 1.5,
        .gamma = 0.8,
        .temperature = 0.3,
    };
    REQUIRE(pl_render_image(rr, &image, &target, &params));
    REQUIRE(pl_renderer_get_errors(rr).errors == PL_RENDER_ERR_NONE);
    params = pl_render_default_params;

    struct pl_frame inferred_image = image, inferred_target = target;
    pl_frames_infer(rr, &inferred_image, &inferred_target);
    REQUIRE(pl_render_image(rr, &inferred_image, &inferred_target, &params));
    REQUIRE(pl_renderer_get_errors(rr).errors == PL_RENDER_ERR_NONE);

    // Test background blending and alpha transparency
    params.blend_against_tiles = true;
    params.corner_rounding = 0.25f;
    REQUIRE(pl_render_image(rr, &image, &target, &params));
    REQUIRE(pl_renderer_get_errors(rr).errors == PL_RENDER_ERR_NONE);
    params = pl_render_default_params;

    // Test film grain synthesis
    image.film_grain.type = PL_FILM_GRAIN_AV1;
    image.film_grain.params.av1 = av1_grain_data;
    REQUIRE(pl_render_image(rr, &image, &target, &params));
    REQUIRE(pl_renderer_get_errors(rr).errors == PL_RENDER_ERR_NONE);

    image.film_grain.type = PL_FILM_GRAIN_H274;
    image.film_grain.params.h274 = h274_grain_data;
    REQUIRE(pl_render_image(rr, &image, &target, &params));
    // H.274 film grain synthesis requires compute shaders
    if (gpu->glsl.compute) {
        REQUIRE(pl_renderer_get_errors(rr).errors == PL_RENDER_ERR_NONE);
    } else {
        const struct pl_render_errors rr_err = pl_renderer_get_errors(rr);
        REQUIRE(pl_renderer_get_errors(rr).errors == PL_RENDER_ERR_FILM_GRAIN);
        pl_renderer_reset_errors(rr, &rr_err);
    }
    image.film_grain = (struct pl_film_grain_data) {0};

    // Test mpv-style custom shaders
    for (int i = 0; i < PL_ARRAY_SIZE(user_shader_tests); i++) {
        printf("- testing user shader:\n\n%s\n", user_shader_tests[i]);
        const struct pl_hook *hook;
        hook = pl_mpv_user_shader_parse(gpu, user_shader_tests[i],
                                        strlen(user_shader_tests[i]));
        REQUIRE(hook);

        params.hooks = &hook;
        params.num_hooks = 1;
        REQUIRE(pl_render_image(rr, &image, &target, &params));
        REQUIRE(pl_renderer_get_errors(rr).errors == PL_RENDER_ERR_NONE);

        pl_mpv_user_shader_destroy(&hook);
    }

    if (gpu->glsl.compute && gpu->limits.max_ssbo_size) {
        for (int i = 0; i < PL_ARRAY_SIZE(compute_shader_tests); i++) {
            printf("- testing user shader:\n\n%s\n", compute_shader_tests[i]);
            const struct pl_hook *hook;
            hook = pl_mpv_user_shader_parse(gpu, compute_shader_tests[i],
                                            strlen(compute_shader_tests[i]));
            REQUIRE(hook);

            params.hooks = &hook;
            params.num_hooks = 1;
            REQUIRE(pl_render_image(rr, &image, &target, &params));
            REQUIRE(pl_renderer_get_errors(rr).errors == PL_RENDER_ERR_NONE);

            pl_mpv_user_shader_destroy(&hook);
        }
    }
    params = pl_render_default_params;

    // Test custom LUTs
    for (int i = 0; i < PL_ARRAY_SIZE(test_luts); i++) {
        printf("- testing custom lut %d\n", i);
        struct pl_custom_lut *lut;
        lut = pl_lut_parse_cube(gpu->log, test_luts[i], strlen(test_luts[i]));
        REQUIRE(lut);

        bool has_3dlut = gpu->limits.max_tex_3d_dim && gpu->glsl.version > 100;
        if (lut->size[2] && !has_3dlut) {
            pl_lut_free(&lut);
            continue;
        }

        // Test all three at the same time to reduce the number of tests
        image.lut = target.lut = params.lut = lut;

        for (enum pl_lut_type t = PL_LUT_UNKNOWN; t <= PL_LUT_CONVERSION; t++) {
            printf("- testing LUT method %d\n", t);
            image.lut_type = target.lut_type = params.lut_type = t;
            REQUIRE(pl_render_image(rr, &image, &target, &params));
            REQUIRE(pl_renderer_get_errors(rr).errors == PL_RENDER_ERR_NONE);
        }

        image.lut = target.lut = params.lut = NULL;
        pl_lut_free(&lut);
    }

#ifdef PL_HAVE_LCMS

    // It doesn't fit without use of 3D textures on GLES2
    if (gpu->glsl.version > 100) {
        // Test ICC profiles
        image.profile = TEST_PROFILE(sRGB_v2_nano_icc);
        REQUIRE(pl_render_image(rr, &image, &target, &params));
        REQUIRE(pl_renderer_get_errors(rr).errors == PL_RENDER_ERR_NONE);
        image.profile = (struct pl_icc_profile) {0};

        target.profile = TEST_PROFILE(sRGB_v2_nano_icc);
        REQUIRE(pl_render_image(rr, &image, &target, &params));
        REQUIRE(pl_renderer_get_errors(rr).errors == PL_RENDER_ERR_NONE);
        target.profile = (struct pl_icc_profile) {0};

        image.profile = TEST_PROFILE(sRGB_v2_nano_icc);
        target.profile = image.profile;
        REQUIRE(pl_render_image(rr, &image, &target, &params));
        REQUIRE(pl_renderer_get_errors(rr).errors == PL_RENDER_ERR_NONE);
        image.profile = (struct pl_icc_profile) {0};
        target.profile = (struct pl_icc_profile) {0};
    }

#endif

    // Test overlays
    image.num_overlays = 1;
    image.overlays = &(struct pl_overlay) {
        .tex = img_plane.texture,
        .mode = PL_OVERLAY_NORMAL,
        .num_parts = 2,
        .parts = (struct pl_overlay_part[]) {{
            .src = {0, 0, 2, 2},
            .dst = {30, 100, 40, 200},
        }, {
            .src = {2, 2, 5, 5},
            .dst = {1000, -1, 3, 5},
        }},
    };
    REQUIRE(pl_render_image(rr, &image, &target, &params));
    REQUIRE(pl_renderer_get_errors(rr).errors == PL_RENDER_ERR_NONE);
    params.disable_fbos = true;
    REQUIRE(pl_render_image(rr, &image, &target, &params));
    REQUIRE(pl_renderer_get_errors(rr).errors == PL_RENDER_ERR_NONE);
    image.num_overlays = 0;
    params = pl_render_default_params;

    target.num_overlays = 1;
    target.overlays = &(struct pl_overlay) {
        .tex = img_plane.texture,
        .mode = PL_OVERLAY_MONOCHROME,
        .num_parts = 1,
        .parts = &(struct pl_overlay_part) {
            .src = {5, 5, 15, 15},
            .dst = {5, 5, 15, 15},
            .color = {1.0, 0.5, 0.0},
        },
    };
    REQUIRE(pl_render_image(rr, &image, &target, &params));
    REQUIRE(pl_renderer_get_errors(rr).errors == PL_RENDER_ERR_NONE);
    REQUIRE(pl_render_image(rr, NULL, &target, &params));
    REQUIRE(pl_renderer_get_errors(rr).errors == PL_RENDER_ERR_NONE);
    target.num_overlays = 0;

    // Test rotation
    for (pl_rotation rot = 0; rot < PL_ROTATION_360; rot += PL_ROTATION_90) {
        image.rotation = rot;
        REQUIRE(pl_render_image(rr, &image, &target, &params));
        REQUIRE(pl_renderer_get_errors(rr).errors == PL_RENDER_ERR_NONE);
    }

    // Attempt frame mixing, using the mixer queue helper
    printf("- testing frame mixing\n");
    struct pl_render_params mix_params = {
        .frame_mixer = &pl_filter_mitchell_clamp,
        .info_callback = render_info_cb,
    };

    struct pl_queue_params qparams = {
        .radius = pl_frame_mix_radius(&mix_params),
        .vsync_duration = 1.0 / 60.0,
    };

    // Test large PTS jumps in frame mix
    struct pl_frame_mix mix = (struct pl_frame_mix) {
        .num_frames = 2,
        .frames = (const struct pl_frame *[]) { &image, &image },
        .signatures = (uint64_t[]) { 0xFFF1, 0xFFF2 },
        .timestamps = (float[]) { -100, 100 },
        .vsync_duration = 1.6,
    };
    REQUIRE(pl_render_image_mix(rr, &mix, &target, &mix_params));

    // Test inferring frame mix
    inferred_target = target;
    pl_frames_infer_mix(rr, &mix, &inferred_target, &inferred_image);
    REQUIRE(pl_render_image_mix(rr, &mix, &target, &mix_params));

    // Test empty frame mix
    mix = (struct pl_frame_mix) {0};
    REQUIRE(pl_render_image_mix(rr, &mix, &target, &mix_params));

    // Test inferring empty frame mix
    inferred_target = target;
    pl_frames_infer_mix(rr, &mix, &inferred_target, &inferred_image);
    REQUIRE(pl_render_image_mix(rr, &mix, &target, &mix_params));

    // Test mixer queue
#define NUM_MIX_FRAMES 20
    const float frame_duration = 1.0 / 24.0;
    struct pl_source_frame srcframes[NUM_MIX_FRAMES+1];
    srcframes[NUM_MIX_FRAMES] = (struct pl_source_frame) {0};
    for (int i = 0; i < NUM_MIX_FRAMES; i++) {
        srcframes[i] = (struct pl_source_frame) {
            .pts = i * frame_duration,
            .duration = frame_duration,
            .map = frame_passthrough,
            .frame_data = &image,
        };
    }

    pl_queue queue = pl_queue_create(gpu);
    enum pl_queue_status ret;

    // Test pre-pushing all frames, with delayed EOF.
    for (int i = 0; i < NUM_MIX_FRAMES; i++) {
        const struct pl_source_frame *src = &srcframes[i];
        if (i > 10) // test pushing in reverse order
            src = &srcframes[NUM_MIX_FRAMES + 10 - i];
        if (!pl_queue_push_block(queue, 1, src)) // mini-sleep
            pl_queue_push(queue, src); // push it anyway, for testing
    }

    while ((ret = pl_queue_update(queue, &mix, &qparams)) != PL_QUEUE_EOF) {
        if (ret == PL_QUEUE_MORE) {
            REQUIRE_CMP(qparams.pts, >, 0.0f, "f");
            pl_queue_push(queue, NULL); // push delayed EOF
            continue;
        }

        REQUIRE_CMP(ret, ==, PL_QUEUE_OK, "u");
        REQUIRE(pl_render_image_mix(rr, &mix, &target, &mix_params));

        // Simulate advancing vsync
        qparams.pts += qparams.vsync_duration;
    }

    // Test dynamically pulling all frames, with oversample mixer
    const struct pl_source_frame *frame_ptr = &srcframes[0];
    mix_params.frame_mixer = &pl_oversample_frame_mixer;

    qparams = (struct pl_queue_params) {
        .radius = pl_frame_mix_radius(&mix_params),
        .vsync_duration = qparams.vsync_duration,
        .get_frame = get_frame_ptr,
        .priv = &frame_ptr,
    };

    pl_queue_reset(queue);
    while ((ret = pl_queue_update(queue, &mix, &qparams)) != PL_QUEUE_EOF) {
        REQUIRE_CMP(ret, ==, PL_QUEUE_OK, "u");
        REQUIRE_CMP(mix.num_frames, <=, 2, "d");
        REQUIRE(pl_render_image_mix(rr, &mix, &target, &mix_params));
        qparams.pts += qparams.vsync_duration;
    }

    // Test large PTS jump
    pl_queue_reset(queue);
    REQUIRE(pl_queue_update(queue, &mix, &qparams) == PL_QUEUE_EOF);

    // Test deinterlacing
    pl_queue_reset(queue);
    printf("- testing deinterlacing\n");
    for (int i = 0; i < NUM_MIX_FRAMES; i++) {
        struct pl_source_frame *src = &srcframes[i];
        if (i > 10)
            src = &srcframes[NUM_MIX_FRAMES + 10 - i];
        src->first_field = PL_FIELD_EVEN;
        pl_queue_push(queue, src);
    }
    pl_queue_push(queue, NULL);

    qparams.pts = 0;
    qparams.get_frame = NULL;
    while ((ret = pl_queue_update(queue, &mix, &qparams)) != PL_QUEUE_EOF) {
        REQUIRE_CMP(ret, ==, PL_QUEUE_OK, "u");
        REQUIRE(pl_render_image_mix(rr, &mix, &target, &mix_params));
        qparams.pts += qparams.vsync_duration;
    }

    pl_queue_destroy(&queue);

error:
    pl_renderer_destroy(&rr);
    pl_tex_destroy(gpu, &img_tex);
    pl_tex_destroy(gpu, &fbo);
}

// Tests for the bit encoding logic, in both directions:
//  - encoding MSB-aligned output (e.g. P010) must produce the same value as
//    the LSB-aligned equivalent (e.g. yuv420p10), with zero padding bits
//  - decoding must survive a mismatch between the sample depth and the color
//    depth, for any way of padding the color samples into the texture
static void pl_render_bits_tests(pl_gpu gpu)
{
    pl_renderer rr = NULL;
    pl_dispatch dp = NULL;
    pl_tex src_tex = NULL, lsb_tex = NULL, msb_tex = NULL, fbo_tex = NULL;
    printf("pl_render_bits_tests:\n");

    // Need a true 16-bit UNORM render target we can read back bit-exactly
    pl_fmt fmt = pl_find_fmt(gpu, PL_FMT_UNORM, 4, 16, 16,
                             PL_FMT_CAP_RENDERABLE | PL_FMT_CAP_HOST_READABLE);
    if (!fmt || fmt->component_depth[0] != 16) {
        printf("- no suitable 16-bit UNORM format, skipping\n");
        return;
    }

    enum { width = 64, height = 64 };

    static uint16_t src_data[height][width][4];
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            uint16_t v = (uint16_t) ((x + y * width) * 0xFFFFu / (width * height - 1));
            for (int c = 0; c < 4; c++)
                src_data[y][x][c] = v;
        }
    }

    struct pl_plane src_plane = {0};
    struct pl_plane_data src_pdata = {
        .type           = PL_FMT_UNORM,
        .width          = width,
        .height         = height,
        .component_size = { 16, 16, 16, 16 },
        .component_map  = { 0, 1, 2, 3 },
        .pixel_stride   = 4 * sizeof(uint16_t),
        .pixels         = src_data,
    };
    if (!pl_upload_plane(gpu, &src_plane, &src_tex, &src_pdata))
        goto error;

    lsb_tex = pl_tex_create(gpu, pl_tex_params(
        .w = width, .h = height, .format = fmt,
        .renderable = true, .host_readable = true,
    ));
    msb_tex = pl_tex_create(gpu, pl_tex_params(
        .w = width, .h = height, .format = fmt,
        .renderable = true, .host_readable = true,
    ));
    REQUIRE(lsb_tex);
    REQUIRE(msb_tex);

    rr = pl_renderer_create(gpu->log, gpu);
    REQUIRE(rr);

    struct pl_frame image = {
        .num_planes = 1,
        .planes     = { src_plane },
        .repr       = pl_color_repr_rgb,
        .color      = pl_color_space_srgb,
    };

    struct pl_frame target = {
        .num_planes = 1,
        .planes     = {{
            .components        = 3,
            .component_mapping = {0, 1, 2},
        }},
        .repr = {
            .sys    = PL_COLOR_SYSTEM_BT_2020_NC,
            .levels = PL_COLOR_LEVELS_LIMITED,
            .bits   = { .sample_depth = 16, .color_depth = 10 },
        },
        .color = pl_color_space_srgb,
    };

    static uint16_t lsb_out[height][width][4];
    static uint16_t msb_out[height][width][4];

    // Dithering puts both encodings on the same 10-bit grid, so they must match
    // exactly.
    for (int dither = 1; dither >= 0; dither--) {
        struct pl_render_params params = pl_render_default_params;
        if (!dither)
            params.dither_params = NULL;

        target.planes[0].texture = lsb_tex;
        target.repr.bits.bit_shift = 0;
        REQUIRE(pl_render_image(rr, &image, &target, &params));
        REQUIRE(pl_renderer_get_errors(rr).errors == PL_RENDER_ERR_NONE);

        target.planes[0].texture = msb_tex;
        target.repr.bits.bit_shift = 6;
        REQUIRE(pl_render_image(rr, &image, &target, &params));
        REQUIRE(pl_renderer_get_errors(rr).errors == PL_RENDER_ERR_NONE);

        REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(.tex = lsb_tex, .ptr = lsb_out)));
        REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(.tex = msb_tex, .ptr = msb_out)));

        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                for (int c = 0; c < 3; c++) {
                    int lsb = lsb_out[y][x][c];
                    int msb = msb_out[y][x][c];
                    REQUIRE_CMP(lsb, <=, 0x3FF, "d");    // fits in 10 bits
                    REQUIRE_CMP(msb & 0x3F, ==, 0, "d"); // padding bits are zero
                    if (dither)
                        REQUIRE_CMP(msb >> 6, ==, lsb, "d");
                }
            }
        }
    }

    // The decode path has to survive a mismatch between the sample depth and
    // the color depth: neutral chroma must stay an exact grayscale, and the
    // nominal luma range must keep mapping onto exactly [0, 1], no matter how
    // the color samples are padded into the texture.
    pl_fmt f32 = pl_find_fmt(gpu, PL_FMT_FLOAT, 4, 32, 32,
                             PL_FMT_CAP_RENDERABLE | PL_FMT_CAP_HOST_READABLE);
    if (!f32 || !(fmt->caps & PL_FMT_CAP_SAMPLEABLE)) {
        printf("- no suitable f32 fmt, skipping decode tests\n");
        goto error;
    }

    dp = pl_dispatch_create(gpu->log, gpu);
    pl_dispatch_profile(dp, getenv("PL_TEST_SHADER_PROFILE") != NULL);
    REQUIRE(dp);

    // Luma test points, as a fraction of the nominal luma range
    static const float points[] = { 0.0, 0.25, 0.5, 0.75, 1.0 };
    enum { num_points = PL_ARRAY_SIZE(points) };

    pl_tex_destroy(gpu, &src_tex);
    src_tex = pl_tex_create(gpu, pl_tex_params(
        .w = num_points, .h = 1, .format = fmt,
        .sampleable = true, .host_writable = true,
    ));

    fbo_tex = pl_tex_create(gpu, pl_tex_params(
        .w = num_points, .h = 1, .format = f32,
        .renderable = true, .host_readable = true,
    ));
    if (!fbo_tex)
        goto error;

    static const struct { int color_depth, bit_shift; } encodings[] = {
        { 16, 0 }, // control: no padding at all
        { 12, 0 }, // 12-bit LSB-aligned
        { 12, 4 }, // 12-bit MSB-aligned (e.g. xyz12)
        { 10, 0 }, // 10-bit LSB-aligned
        {  8, 0 }, //  8-bit reference
    };

    for (int e = 0; e < PL_ARRAY_SIZE(encodings); e++) {
        const int col = encodings[e].color_depth;
        const int shift = encodings[e].bit_shift;

        for (int l = 0; l < 2; l++) {
            const enum pl_color_levels levels = l ? PL_COLOR_LEVELS_FULL
                                                  : PL_COLOR_LEVELS_LIMITED;
            struct pl_color_repr repr = {
                .sys    = PL_COLOR_SYSTEM_BT_709,
                .levels = levels,
                .bits   = {
                    .sample_depth = 16,
                    .color_depth  = col,
                    .bit_shift    = shift,
                },
            };

            // Nominal luma range and neutral chroma point, at `col` bits
            const int ylo = levels == PL_COLOR_LEVELS_LIMITED ?  16 << (col - 8) : 0;
            const int yhi = levels == PL_COLOR_LEVELS_LIMITED ? 235 << (col - 8)
                                                              : (1 << col) - 1;
            const int neutral = 1 << (col - 1);

            uint16_t data[num_points][4];
            float expected[num_points];
            for (int i = 0; i < num_points; i++) {
                // Derive the expectation from the rounded code, not from the
                // fraction, so that the test pins the exact mapping
                const int luma = roundf(ylo + points[i] * (yhi - ylo));
                expected[i] = (float) (luma - ylo) / (yhi - ylo);
                data[i][0] = luma    << shift;
                data[i][1] = neutral << shift;
                data[i][2] = neutral << shift;
                data[i][3] = 0xFFFF;
            }

            REQUIRE(pl_tex_upload(gpu, pl_tex_transfer_params(
                .tex = src_tex,
                .ptr = data,
            )));

            pl_shader sh = pl_dispatch_begin(dp);
            pl_shader_sample_direct(sh, pl_sample_src( .tex = src_tex ));
            pl_shader_decode_color_ex(sh, pl_color_decode_args( .repr = &repr ));
            REQUIRE(pl_dispatch_finish(dp, pl_dispatch_params(
                .shader = &sh,
                .target = fbo_tex,
            )));

            float out[num_points][4];
            REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(
                .tex = fbo_tex,
                .ptr = out,
            )));

            printf("- %s range, color_depth=%d bit_shift=%d\n",
                   levels == PL_COLOR_LEVELS_FULL ? "full" : "limited",
                   col, shift);

            for (int i = 0; i < num_points; i++) {
                const float r = out[i][0], g = out[i][1], b = out[i][2];
                REQUIRE_FEQ(g, expected[i], 1e-6);
                REQUIRE_FEQ(r, g, 1e-6);
                REQUIRE_FEQ(r, b, 1e-6);
            }
        }
    }

error:
    pl_dispatch_destroy(&dp);
    pl_renderer_destroy(&rr);
    pl_tex_destroy(gpu, &src_tex);
    pl_tex_destroy(gpu, &lsb_tex);
    pl_tex_destroy(gpu, &msb_tex);
    pl_tex_destroy(gpu, &fbo_tex);
}

static struct pl_hook_res noop_hook(void *priv, const struct pl_hook_params *params)
{
    return (struct pl_hook_res) {0};
}

static void pl_ycbcr_tests(pl_gpu gpu)
{
    const int depth = 16;
    struct pl_plane_data data[3];
    for (int i = 0; i < 3; i++) {
        const int sub = i > 0 ? 1 : 0;
        const int width = (323 + sub) >> sub;
        const int height = (255 + sub) >> sub;

        data[i] = (struct pl_plane_data) {
            .type = PL_FMT_UNORM,
            .width = width,
            .height = height,
            .component_size = {depth},
            .component_map = {i},
            .pixel_stride = sizeof(uint16_t),
            .row_stride = PL_ALIGN2(width * sizeof(uint16_t),
                                    gpu->limits.align_tex_xfer_pitch),
        };
    }

    pl_fmt fmt = pl_plane_find_fmt(gpu, NULL, &data[0]);
    enum pl_fmt_caps caps = PL_FMT_CAP_RENDERABLE | PL_FMT_CAP_HOST_READABLE;
    if (!fmt || (fmt->caps & caps) != caps)
        return;

    printf("pl_ycbcr_tests:\nfmt=%s\n", fmt->name);

    pl_renderer rr = pl_renderer_create(gpu->log, gpu);
    if (!rr)
        return;

    pl_tex src_tex[3] = {0};
    pl_tex dst_tex[3] = {0};
    struct pl_frame img = {
        .num_planes = 3,
        .repr = pl_color_repr_hdtv,
        .color = pl_color_space_bt709,
    };

    struct pl_frame target = {
        .num_planes = 3,
        .repr = pl_color_repr_hdtv,
        .color = pl_color_space_bt709,
    };

    uint8_t *src_buffer[3] = {0};
    uint8_t *dst_buffer = NULL;
    for (int i = 0; i < 3; i++) {
        // Generate some arbitrary data for the buffer
        src_buffer[i] = malloc(data[i].height * data[i].row_stride);
        if (!src_buffer[i])
            goto error;

        data[i].pixels = src_buffer[i];
        for (int y = 0; y < data[i].height; y++) {
            for (int x = 0; x < data[i].width; x++) {
                size_t off = y * data[i].row_stride + x * data[i].pixel_stride;
                uint16_t *pixel = (uint16_t *) &src_buffer[i][off];
                int gx = 200 + 100 * i, gy = 300 + 150 * i;
                *pixel = (gx * x) ^ (gy * y); // whatever
            }
        }

        REQUIRE(pl_upload_plane(gpu, &img.planes[i], &src_tex[i], &data[i]));
    }

    // This co-sites chroma pixels with pixels in the RGB image, meaning we
    // get an exact round-trip when sampling both ways. This makes it useful
    // as a test case, even though it's not common in the real world.
    pl_frame_set_chroma_location(&img, PL_CHROMA_TOP_LEFT);

    for (int i = 0; i < 3; i++) {
        dst_tex[i] = pl_tex_create(gpu, &(struct pl_tex_params) {
            .format = fmt,
            .w = data[i].width,
            .h = data[i].height,
            .renderable = true,
            .host_readable = true,
            .storable = fmt->caps & PL_FMT_CAP_STORABLE,
            .blit_dst = fmt->caps & PL_FMT_CAP_BLITTABLE,
        });

        if (!dst_tex[i])
            goto error;

        target.planes[i] = img.planes[i];
        target.planes[i].texture = dst_tex[i];
    }

    REQUIRE(pl_render_image(rr, &img, &target, &(struct pl_render_params) {
        .num_hooks = 1,
        .hooks = &(const struct pl_hook *){&(struct pl_hook) {
            // Forces chroma merging, to test the chroma merging code
            .stages = PL_HOOK_CHROMA_INPUT,
            .hook = noop_hook,
        }},
    }));
    REQUIRE(pl_renderer_get_errors(rr).errors == PL_RENDER_ERR_NONE);

    size_t buf_size = data[0].height * data[0].row_stride;
    dst_buffer = malloc(buf_size);
    if (!dst_buffer)
        goto error;

    for (int i = 0; i < 3; i++) {
        memset(dst_buffer, 0xAA, buf_size);
        REQUIRE(pl_tex_download(gpu, &(struct pl_tex_transfer_params) {
            .tex = dst_tex[i],
            .ptr = dst_buffer,
            .row_pitch = data[i].row_stride,
        }));

        for (int y = 0; y < data[i].height; y++) {
            for (int x = 0; x < data[i].width; x++) {
                size_t off = y * data[i].row_stride + x * data[i].pixel_stride;
                uint16_t *src_pixel = (uint16_t *) &src_buffer[i][off];
                uint16_t *dst_pixel = (uint16_t *) &dst_buffer[off];
                // Test that the dst_pixel is correctly clamped to the
                // legal signal range
                const uint16_t min_val = 16 << (depth - 8);
                const uint16_t max_val = (i ? 240 : 235) << (depth - 8);
                uint16_t src_clamped = PL_CLAMP(*src_pixel, min_val, max_val);
                int diff = abs((int) src_clamped - (int) *dst_pixel);
                REQUIRE_CMP(diff, <=, 150, "d"); // a little over 0.2%
            }
        }
    }

error:
    pl_renderer_destroy(&rr);
    free(dst_buffer);
    for (int i = 0; i < 3; i++) {
        free(src_buffer[i]);
        pl_tex_destroy(gpu, &src_tex[i]);
        pl_tex_destroy(gpu, &dst_tex[i]);
    }
}

static void pl_test_export_import(pl_gpu gpu,
                                  enum pl_handle_type handle_type)
{
    printf("pl_test_export_import:\n");
    // Test texture roundtrip

    if (!(gpu->export_caps.tex & handle_type) ||
        !(gpu->import_caps.tex & handle_type))
        goto skip_tex;

    pl_fmt fmt = pl_find_fmt(gpu, PL_FMT_UNORM, 4, 0, 0, PL_FMT_CAP_BLITTABLE);
    if (!fmt || (handle_type == PL_HANDLE_DMA_BUF && !fmt->num_modifiers))
        goto skip_tex;

    printf("- testing texture import/export with fmt %s\n", fmt->name);

    pl_tex export = pl_tex_create(gpu, &(struct pl_tex_params) {
        .w = 32,
        .h = 32,
        .format = fmt,
        .export_handle = handle_type,
    });
    REQUIRE(export);
    REQUIRE_HANDLE(export->shared_mem, handle_type);

    pl_tex import = pl_tex_create(gpu, &(struct pl_tex_params) {
        .w = export->params.w,
        .h = export->params.h,
        .format = fmt,
        .import_handle = handle_type,
        .shared_mem = export->shared_mem,
    });
    REQUIRE(import);

    pl_tex_destroy(gpu, &import);
    pl_tex_destroy(gpu, &export);

skip_tex: ;

    // Test buffer roundtrip

    if (!(gpu->export_caps.buf & handle_type) ||
        !(gpu->import_caps.buf & handle_type))
        return;

    printf("- testing buffer import/export\n");

    pl_buf exp_buf = pl_buf_create(gpu, &(struct pl_buf_params) {
        .size = 32,
        .export_handle = handle_type,
    });
    REQUIRE(exp_buf);
    REQUIRE_HANDLE(exp_buf->shared_mem, handle_type);

    pl_buf imp_buf = pl_buf_create(gpu, &(struct pl_buf_params) {
        .size = 32,
        .import_handle = handle_type,
        .shared_mem = exp_buf->shared_mem,
    });
    REQUIRE(imp_buf);

    pl_buf_destroy(gpu, &imp_buf);
    pl_buf_destroy(gpu, &exp_buf);
}

static void pl_test_host_ptr(pl_gpu gpu)
{
    if (!(gpu->import_caps.buf & PL_HANDLE_HOST_PTR))
        return;

    printf("pl_test_host_ptr:\n");

#ifdef __unix__

    printf("- testing host ptr\n");
    REQUIRE(gpu->limits.max_mapped_size);

    const size_t size = 2 << 20;
    const size_t offset = 2 << 10;
    const size_t slice = 2 << 16;

    uint8_t *data = aligned_alloc(0x1000, size);
    for (int i = 0; i < size; i++)
        data[i] = (uint8_t) i;

    pl_buf buf = pl_buf_create(gpu, &(struct pl_buf_params) {
        .size = slice,
        .import_handle = PL_HANDLE_HOST_PTR,
        .shared_mem = {
            .handle.ptr = data,
            .size = size,
            .offset = offset,
        },
        .host_mapped = true,
    });

    REQUIRE(buf);
    REQUIRE_MEMEQ(data + offset, buf->data, slice);

    pl_buf_destroy(gpu, &buf);
    free(data);

#endif // unix
}

void gpu_shader_tests(pl_gpu gpu)
{
    // Allow the color contract tests to run without unrelated GPU feature tests.
    if (getenv("PL_TEST_COLOR_PIPELINE_ONLY")) {
        pl_color_pipeline_tests(gpu);
        REQUIRE(!pl_gpu_is_failed(gpu));
        return;
    }
    pl_buffer_tests(gpu);
    pl_texture_tests(gpu);
    pl_planar_tests(gpu);
    pl_indirect_dispatch_tests(gpu);
    pl_shader_tests(gpu);
    pl_section_timing_tests(gpu);
    pl_scaler_tests(gpu);
    pl_color_pipeline_tests(gpu);
    pl_render_tests(gpu);
    pl_render_bits_tests(gpu);
    pl_ycbcr_tests(gpu);

    REQUIRE(!pl_gpu_is_failed(gpu));
}

void gpu_interop_tests(pl_gpu gpu)
{
    pl_test_export_import(gpu, PL_HANDLE_DMA_BUF);
    pl_test_host_ptr(gpu);

    REQUIRE(!pl_gpu_is_failed(gpu));
}
