#include "gpu.h"
#include "vulkan/gpu.h"
#include <libplacebo/vulkan.h>
#include "utils.h"

// Raster runs with host vertex/index data draw from buffers kept by the pass.
// Allocations are observed through the backend's buffer table, so every check
// is an exact count or pixel value at a defined point; nothing depends on time.

static pl_buf (*original_create)(pl_gpu, const struct pl_buf_params *);
static void (*original_destroy)(pl_gpu, pl_buf);
static bool counting;
static int created, destroyed;
static size_t last_size;

static pl_buf counted_create(pl_gpu gpu, const struct pl_buf_params *params)
{
    pl_buf buf = original_create(gpu, params);
    if (buf && counting && params->drawable) {
        created++;
        last_size = params->size;
    }
    return buf;
}

static void counted_destroy(pl_gpu gpu, pl_buf buf)
{
    if (counting && buf->params.drawable)
        destroyed++;
    original_destroy(gpu, buf);
}

struct vertex { float pos[2]; float color; };

#define W 8
#define H 8
#define SENTINEL 0x11

static pl_pass create_pass(pl_gpu gpu, pl_fmt format)
{
    pl_pass pass = pl_pass_create(gpu, pl_pass_params(
        .type = PL_PASS_RASTER,
        .target_format = format,
        .vertex_shader = "#version 450\n"
            "layout(location=0) in vec2 pos;\n"
            "layout(location=1) in float color;\n"
            "layout(location=0) out float v_color;\n"
            "void main() { gl_Position = vec4(pos, 0, 1); v_color = color; }\n",
        .glsl_shader = "#version 450\n"
            "layout(location=0) in float v_color;\n"
            "layout(location=0) out vec4 out_color;\n"
            "void main() { out_color = vec4(v_color, 0, 0, 1); }\n",
        .vertex_type = PL_PRIM_TRIANGLE_LIST,
        .vertex_stride = sizeof(struct vertex),
        .num_vertex_attribs = 2,
        .vertex_attribs = (struct pl_vertex_attrib[]) {{
            .name = "pos", .location = 0,
            .fmt = pl_find_vertex_fmt(gpu, PL_FMT_FLOAT, 2),
            .offset = offsetof(struct vertex, pos),
        }, {
            .name = "color", .location = 1,
            .fmt = pl_find_vertex_fmt(gpu, PL_FMT_FLOAT, 1),
            .offset = offsetof(struct vertex, color),
        }},
    ));
    REQUIRE(pass);
    return pass;
}

// Fills `out` with the rendered target, starting from a sentinel clear.
static void render(pl_gpu gpu, pl_tex target, const struct pl_pass_run_params *run,
                   uint8_t out[W * H * 4])
{
    pl_tex_clear(gpu, target, (float[4]) { SENTINEL / 255.0f, 1, 0, 0 });
    pl_pass_run(gpu, run);
    pl_gpu_finish(gpu);
    REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(.tex = target, .ptr = out)));
}

// Draws from the pass ring, then from caller-owned buffers holding the same
// data, and requires both results to be identical.
static void render_checked(pl_gpu gpu, pl_tex target, pl_pass pass,
                           const struct vertex *verts, int num_verts,
                           const uint16_t *idx, int num_idx,
                           uint8_t out[W * H * 4])
{
    struct pl_pass_run_params run = {
        .pass = pass, .target = target,
        .vertex_count = idx ? num_idx : num_verts,
        .vertex_data = verts,
        .index_data = idx,
        .index_fmt = PL_INDEX_UINT16,
    };
    render(gpu, target, &run, out);

    bool was_counting = counting;
    counting = false;
    pl_buf vbuf = pl_buf_create(gpu, pl_buf_params(
        .size = num_verts * sizeof(*verts), .drawable = true, .initial_data = verts));
    pl_buf ibuf = NULL;
    if (idx) {
        ibuf = pl_buf_create(gpu, pl_buf_params(
            .size = num_idx * sizeof(*idx), .drawable = true, .initial_data = idx));
        REQUIRE(ibuf);
    }
    REQUIRE(vbuf);
    uint8_t reference[W * H * 4];
    render(gpu, target, &(struct pl_pass_run_params) {
        .pass = pass, .target = target,
        .vertex_count = idx ? num_idx : num_verts,
        .vertex_buf = vbuf,
        .index_buf = ibuf,
        .index_fmt = PL_INDEX_UINT16,
    }, reference);
    pl_buf_destroy(gpu, &vbuf);
    pl_buf_destroy(gpu, &ibuf);
    counting = was_counting;

    REQUIRE_MEMEQ(out, reference, sizeof(reference));
}

static void fullscreen(struct vertex v[3], float c)
{
    v[0] = (struct vertex) {{-1, -1}, c};
    v[1] = (struct vertex) {{ 3, -1}, c};
    v[2] = (struct vertex) {{-1,  3}, c};
}

// Fullscreen in `a`, then the right half in `b`
static void halves(struct vertex v[6], float a, float b)
{
    fullscreen(v, a);
    v[3] = (struct vertex) {{0, -1}, b};
    v[4] = (struct vertex) {{2, -1}, b};
    v[5] = (struct vertex) {{0,  3}, b};
}

static uint8_t unorm(float c)
{
    return (uint8_t) lrintf(c * 255.0f);
}

static void require_fill(const uint8_t px[W * H * 4], float left, float right)
{
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            const uint8_t *p = &px[(y * W + x) * 4];
            REQUIRE_CMP(p[0], ==, unorm(x < W / 2 ? left : right), "d");
            REQUIRE_CMP(p[1], ==, 0, "d");
            REQUIRE_CMP(p[2], ==, 0, "d");
            REQUIRE_CMP(p[3], ==, 255, "d");
        }
    }
}

// Exact unorm8 values, so the rendered bytes are known
#define U8(x) ((x) / 255.0f)
static const float colors[] = { U8(64), U8(128), U8(192), U8(255) };
#define RUNS 64

// Repeated runs on one pass reuse idle buffers; the number of buffers never
// exceeds the ring size and stops growing once enough are idle.
static void test_reuse(pl_gpu gpu, pl_tex target, pl_fmt format)
{
    pl_pass pass = create_pass(gpu, format);
    uint8_t px[W * H * 4];
    struct vertex v[3];
    created = destroyed = 0;
    counting = true;

    // Every previous run is complete, so each run reuses the first buffer
    for (int i = 0; i < RUNS; i++) {
        float c = colors[i % PL_ARRAY_SIZE(colors)];
        fullscreen(v, c);
        render_checked(gpu, target, pass, v, 3, NULL, 0, px);
        require_fill(px, c, c);
    }
    REQUIRE_CMP(created, ==, 1, "d");
    REQUIRE_CMP(destroyed, ==, 0, "d");

    // Runs recorded back-to-back may find buffers busy; whatever is allocated
    // beyond the ring is released within the same run
    for (int i = 0; i < RUNS; i++) {
        fullscreen(v, colors[i % PL_ARRAY_SIZE(colors)]);
        pl_pass_run(gpu, &(struct pl_pass_run_params) {
            .pass = pass, .target = target, .vertex_count = 3, .vertex_data = v,
        });
        REQUIRE_CMP(created - destroyed, <=, PL_VBO_RING_SIZE, "d");
    }
    pl_gpu_finish(gpu);
    REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(.tex = target, .ptr = px)));
    require_fill(px, colors[(RUNS - 1) % PL_ARRAY_SIZE(colors)],
                     colors[(RUNS - 1) % PL_ARRAY_SIZE(colors)]);
    const int live = created - destroyed;
    REQUIRE_CMP(live, >=, 1, "d");
    REQUIRE_CMP(live, <=, PL_VBO_RING_SIZE, "d");
    printf("back-to-back runs: %d allocations, %d live\n", created, live);

    // With every buffer idle again, no further run allocates
    const int before = created;
    for (int i = 0; i < RUNS; i++) {
        float c = colors[(i + 1) % PL_ARRAY_SIZE(colors)];
        fullscreen(v, c);
        render_checked(gpu, target, pass, v, 3, NULL, 0, px);
        require_fill(px, c, c);
    }
    REQUIRE_CMP(created, ==, before, "d");
    REQUIRE_CMP(created - destroyed, ==, live, "d");

    // The pass owns its buffers and releases all of them on destruction
    pl_pass_destroy(gpu, &pass);
    pl_gpu_finish(gpu);
    REQUIRE_CMP(destroyed, ==, created, "d");
    counting = false;
}

// A run needing more bytes than the idle buffer holds gets a new buffer that is
// large enough; the small one is destroyed rather than reused.
static void test_growth(pl_gpu gpu, pl_tex target, pl_fmt format)
{
    pl_pass pass = create_pass(gpu, format);
    uint8_t px[W * H * 4];
    struct vertex small[3], large[6];
    created = destroyed = 0;
    counting = true;

    fullscreen(small, U8(64));
    render_checked(gpu, target, pass, small, 3, NULL, 0, px);
    require_fill(px, U8(64), U8(64));
    REQUIRE_CMP(created, ==, 1, "d");
    REQUIRE_CMP(last_size, ==, sizeof(small), "zu");

    halves(large, U8(128), U8(192));
    render_checked(gpu, target, pass, large, 6, NULL, 0, px);
    require_fill(px, U8(128), U8(192));
    REQUIRE_CMP(created, ==, 2, "d");
    REQUIRE_CMP(destroyed, ==, 1, "d");
    REQUIRE_CMP(last_size, >=, sizeof(large), "zu");

    // The larger buffer now serves both sizes
    halves(large, U8(255), U8(64));
    render_checked(gpu, target, pass, large, 6, NULL, 0, px);
    require_fill(px, U8(255), U8(64));
    fullscreen(small, U8(192));
    render_checked(gpu, target, pass, small, 3, NULL, 0, px);
    require_fill(px, U8(192), U8(192));
    REQUIRE_CMP(created, ==, 2, "d");
    REQUIRE_CMP(destroyed, ==, 1, "d");

    pl_pass_destroy(gpu, &pass);
    pl_gpu_finish(gpu);
    REQUIRE_CMP(destroyed, ==, created, "d");
    counting = false;
}

// Index data uses its own ring with the same reuse and growth rules.
static void test_indexed(pl_gpu gpu, pl_tex target, pl_fmt format)
{
    pl_pass pass = create_pass(gpu, format);
    uint8_t px[W * H * 4];
    struct vertex small[3], large[6];
    static const uint16_t idx3[] = { 0, 1, 2 };
    static const uint16_t idx6[] = { 0, 1, 2, 3, 4, 5 };
    created = destroyed = 0;
    counting = true;

    for (int i = 0; i < RUNS; i++) {
        float c = colors[i % PL_ARRAY_SIZE(colors)];
        fullscreen(small, c);
        render_checked(gpu, target, pass, small, 3, idx3, 3, px);
        require_fill(px, c, c);
    }
    REQUIRE_CMP(created, ==, 2, "d"); // one vertex and one index buffer
    REQUIRE_CMP(destroyed, ==, 0, "d");

    halves(large, U8(64), U8(255));
    render_checked(gpu, target, pass, large, 6, idx6, 6, px);
    require_fill(px, U8(64), U8(255));
    REQUIRE_CMP(created, ==, 4, "d");
    REQUIRE_CMP(destroyed, ==, 2, "d");

    pl_pass_destroy(gpu, &pass);
    pl_gpu_finish(gpu);
    REQUIRE_CMP(destroyed, ==, created, "d");
    counting = false;
}

// Queue submissions made through the context.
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

// A busy ring buffer is skipped without submitting queued commands: a held
// semaphore keeps the first run's buffer busy, and a recorded clear stays
// queued. The second run allocates a new buffer and submits once, for itself.
static void test_busy_no_submit(pl_vulkan vk, pl_tex target, pl_fmt format)
{
    pl_gpu gpu = vk->gpu;
    struct vk_ctx *ctx = ((struct pl_vk *) PL_PRIV(gpu))->vk;
    PFN_vkSignalSemaphore SignalSemaphore = (PFN_vkSignalSemaphore)
        vk->get_proc_addr(vk->instance, "vkSignalSemaphore");
    REQUIRE(SignalSemaphore);
    pl_tex queued = pl_tex_create(gpu, pl_tex_params(
        .w = W, .h = H, .format = format, .blit_dst = true,
    ));
    VkSemaphore sem = pl_vulkan_sem_create(gpu, pl_vulkan_sem_params(
        .type = VK_SEMAPHORE_TYPE_TIMELINE,
    ));
    REQUIRE(queued && sem);
    pl_pass pass = create_pass(gpu, format);
    struct vertex v[3];
    created = destroyed = 0;
    counting = true;

    // The first run's next use of `target` waits for value 2 from the host.
    REQUIRE(pl_vulkan_hold_ex(gpu, pl_vulkan_hold_params(
        .tex = target, .layout = VK_IMAGE_LAYOUT_GENERAL,
        .qf = VK_QUEUE_FAMILY_IGNORED, .semaphore = { sem, 1 },
    )));
    pl_vulkan_release_ex(gpu, pl_vulkan_release_params(
        .tex = target, .layout = VK_IMAGE_LAYOUT_GENERAL,
        .qf = VK_QUEUE_FAMILY_IGNORED, .semaphore = { sem, 2 },
    ));
    fullscreen(v, U8(64));
    pl_pass_run(gpu, &(struct pl_pass_run_params) {
        .pass = pass, .target = target, .vertex_count = 3, .vertex_data = v,
    });
    REQUIRE_CMP(created, ==, 1, "d");

    pl_tex_clear(gpu, queued, (float[4]) {0}); // recorded, not submitted
    counted_submit = ctx->QueueSubmit;
    counted_submit2 = ctx->QueueSubmit2KHR;
    ctx->QueueSubmit = counted_submit ? count_submit : NULL;
    ctx->QueueSubmit2KHR = counted_submit2 ? count_submit2 : NULL;
    submissions = 0;
    fullscreen(v, U8(128));
    pl_pass_run(gpu, &(struct pl_pass_run_params) {
        .pass = pass, .target = target, .vertex_count = 3, .vertex_data = v,
    });
    ctx->QueueSubmit = counted_submit;
    ctx->QueueSubmit2KHR = counted_submit2;
    REQUIRE_CMP(created, ==, 2, "d"); // the first buffer was busy
    REQUIRE_CMP(submissions, ==, 1, "d");

    REQUIRE(SignalSemaphore(vk->device, &(VkSemaphoreSignalInfo) {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
        .semaphore = sem, .value = 2,
    }) == VK_SUCCESS);
    pl_gpu_finish(gpu);
    uint8_t px[W * H * 4];
    REQUIRE(pl_tex_download(gpu, pl_tex_transfer_params(.tex = target, .ptr = px)));
    require_fill(px, U8(128), U8(128));
    pl_pass_destroy(gpu, &pass);
    pl_gpu_finish(gpu);
    REQUIRE_CMP(destroyed, ==, created, "d");
    counting = false;
    pl_vulkan_sem_destroy(gpu, &sem);
    pl_tex_destroy(gpu, &queued);
}

int main(void)
{
    pl_log log = pl_test_logger();
    pl_vulkan vk = pl_vulkan_create(log, pl_vulkan_params(.allow_software = true));
    if (!vk) {
        pl_log_destroy(&log);
        return SKIP;
    }

    pl_gpu gpu = vk->gpu;
    struct pl_gpu_fns *impl = PL_PRIV(gpu);
    original_create = impl->buf_create;
    original_destroy = impl->buf_destroy;
    impl->buf_create = counted_create;
    impl->buf_destroy = counted_destroy;

    pl_fmt format = pl_find_named_fmt(gpu, "rgba8");
    REQUIRE(format && (format->caps & PL_FMT_CAP_RENDERABLE));
    pl_tex target = pl_tex_create(gpu, pl_tex_params(
        .w = W, .h = H, .format = format,
        .renderable = true, .host_readable = true, .blit_dst = true,
    ));
    REQUIRE(target);

    test_reuse(gpu, target, format);
    test_growth(gpu, target, format);
    test_indexed(gpu, target, format);
    test_busy_no_submit(vk, target, format);

    pl_tex_destroy(gpu, &target);
    impl->buf_create = original_create;
    impl->buf_destroy = original_destroy;
    pl_vulkan_destroy(&vk);
    pl_log_destroy(&log);
    return 0;
}
