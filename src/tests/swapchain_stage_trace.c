// Compile the production Vulkan swapchain feedback polling with mocked native
// calls. Renaming public backend entry points avoids duplicate exports.
#define pl_vulkan_create_swapchain test_create_swapchain
#define pl_vulkan_swapchain_set_present_trace test_set_present_trace
#define pl_vulkan_swapchain_set_present_stage_trace test_set_present_stage_trace
#define pl_vulkan_swapchain_request_exclusive test_request_exclusive
#define pl_vulkan_swapchain_set_exclusive_target test_set_exclusive_target
#define pl_vulkan_swapchain_exclusive_status test_exclusive_status
#define pl_vulkan_swapchain_suboptimal test_suboptimal
#include "../vulkan/swapchain.c"
#include "utils.h"

static struct vk_ctx context;
static VkTimeDomainKHR domain;
static uint64_t present_id;
static int calibrations, events;
static struct pl_vulkan_present_stage_trace last;

static VKAPI_ATTR VkResult VKAPI_CALL past_timing(VkDevice dev,
    const VkPastPresentationTimingInfoEXT *info, VkPastPresentationTimingPropertiesEXT *out)
{
    if (!out->pPresentationTimings) {
        out->presentationTimingCount = 1;
        return VK_SUCCESS;
    }
    REQUIRE(out->presentationTimingCount == 1);
    VkPastPresentationTimingEXT *timing = &out->pPresentationTimings[0];
    // Only first-pixel-out and queue-operations-end are queried.
    REQUIRE_CMP(timing->presentStageCount, ==, 2, "u");
    timing->presentId = present_id;
    timing->reportComplete = VK_TRUE;
    timing->timeDomain = domain;
    timing->timeDomainId = 3;
    timing->pPresentStages[0] = (VkPresentStageTimeEXT) {
        .stage = VK_PRESENT_STAGE_QUEUE_OPERATIONS_END_BIT_EXT, .time = 1000,
    };
    timing->pPresentStages[1] = (VkPresentStageTimeEXT) {
        .stage = VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_OUT_BIT_EXT, .time = 2000,
    };
    return VK_SUCCESS;
}

static VKAPI_ATTR VkResult VKAPI_CALL calibrate(VkDevice dev, uint32_t count,
    const VkCalibratedTimestampInfoKHR *infos, uint64_t *timestamps, uint64_t *deviation)
{
    REQUIRE(count == 2 && infos[0].timeDomain == domain);
    calibrations++;
    timestamps[0] = 500 + calibrations;
    timestamps[1] = 900 + calibrations;
    *deviation = 1;
    return VK_SUCCESS;
}

static void stage_cb(void *priv, const struct pl_vulkan_present_stage_trace *event)
{
    REQUIRE(priv == &context);
    events++;
    last = *event;
}

static void run_case(VkTimeDomainKHR time_domain, bool traced)
{
    domain = time_domain;
    calibrations = events = 0;
    last = (struct pl_vulkan_present_stage_trace) {0};
    context = (struct vk_ctx) {
        .GetPastPresentationTimingEXT = past_timing,
        .GetCalibratedTimestampsKHR = calibrate,
    };
    struct pl_swapchain_t *sw = pl_zalloc_obj(NULL, sw, struct priv);
    struct priv *p = PL_PRIV(sw);
    p->impl = vulkan_swapchain;
    p->vk = &context;
    pl_mutex_init(&p->lock);
    struct vk_swapchain current = {0};
    p->current = &current;
    p->feedback_surface_supported = true;
    p->feedback_host_clock_supported = true;
    p->feedback_host_time_domain = VK_TIME_DOMAIN_CLOCK_MONOTONIC_KHR;
    p->feedback_supported_stages = VK_PRESENT_STAGE_QUEUE_OPERATIONS_END_BIT_EXT |
        VK_PRESENT_STAGE_REQUEST_DEQUEUED_BIT_EXT | VK_PRESENT_STAGE_IMAGE_FIRST_PIXEL_OUT_BIT_EXT;
    if (traced)
        test_set_present_stage_trace(sw, stage_cb, &context);
    present_id = vk_present_feedback_track(sw, &p->feedback, 77);

    struct pl_swapchain_present_feedback feedback[4];
    REQUIRE(pl_swapchain_poll_present_feedback(sw, feedback, 4) == 1);
    REQUIRE(feedback[0].token == 77 && feedback[0].timestamp == 2000);
    REQUIRE(feedback[0].status == PL_SWAPCHAIN_PRESENT_FEEDBACK_COMPLETED);
    // One event per present, for queue-operations-end only.
    REQUIRE_CMP(events, ==, traced ? 1 : 0, "d");
    if (traced) {
        REQUIRE(last.token == 77 && last.present_id == present_id);
        REQUIRE(last.stage == VK_PRESENT_STAGE_QUEUE_OPERATIONS_END_BIT_EXT);
        REQUIRE(last.supported_stages == p->feedback_supported_stages);
        REQUIRE(last.feedback.timestamp == 1000 && last.feedback.clock_id == 3);
        REQUIRE(last.feedback.correlation.max_deviation_ns == 1);
    }
    // A present-stage-local clock differs per stage and needs its own
    // calibration; any other domain reuses the present's correlation.
    const bool stage_local = time_domain == VK_TIME_DOMAIN_PRESENT_STAGE_LOCAL_EXT;
    REQUIRE_CMP(calibrations, ==, traced && stage_local ? 2 : 1, "d");
    if (traced)
        REQUIRE(last.feedback.correlation.clock_timestamp == 500 + calibrations);
    vk_present_feedback_uninit(&p->feedback);
    pl_mutex_destroy(&p->lock);
    pl_free(sw);
}

int main(void)
{
    for (int traced = 0; traced < 2; traced++) {
        run_case(VK_TIME_DOMAIN_DEVICE_KHR, traced);
        run_case(VK_TIME_DOMAIN_PRESENT_STAGE_LOCAL_EXT, traced);
    }
}
