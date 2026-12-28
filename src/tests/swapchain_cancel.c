// Compile the production Vulkan swapchain operations with mocked GPU work and
// native calls. Renaming public backend entry points avoids duplicate exports.
#define pl_vulkan_create_swapchain test_create_swapchain
#define pl_vulkan_swapchain_set_present_trace test_set_present_trace
#define pl_vulkan_swapchain_set_present_stage_trace test_set_present_stage_trace
#define pl_vulkan_swapchain_request_exclusive test_request_exclusive
#define pl_vulkan_swapchain_set_exclusive_target test_set_exclusive_target
#define pl_vulkan_swapchain_exclusive_status test_exclusive_status
#define pl_vulkan_swapchain_suboptimal test_suboptimal
#define pl_vulkan_hold_ex test_hold
#define pl_vulkan_release_ex test_release
#define pl_gpu_finish test_finish
#include "../vulkan/swapchain.c"
#include "utils.h"

static bool fail_create, fail_hold, fail_gpu, fail_wait;
static VkResult release_result;
static int holds, finishes, releases, creates, destroys, waits, acquires;
static uint64_t held_value, waited_value;
static VkSemaphore last_acquired_sem;
static uint32_t next_acquire_imgidx;
static int fence_waits;
static struct vk_ctx context;

bool test_hold(pl_gpu gpu, const struct pl_vulkan_hold_params *params)
{
    holds++;
    if (params->layout == VK_IMAGE_LAYOUT_GENERAL) {
        REQUIRE(params->semaphore.sem == (VkSemaphore) 42);
        REQUIRE(params->semaphore.value > held_value);
        held_value = params->semaphore.value;
    }
    return !fail_hold;
}
void test_release(pl_gpu gpu, const struct pl_vulkan_release_params *params)
{
    (void) gpu;
    (void) params;
}
static VKAPI_ATTR VkResult VKAPI_CALL acquire_next_image(VkDevice dev,
    VkSwapchainKHR swapchain, uint64_t timeout, VkSemaphore sem,
    VkFence fence, uint32_t *out_idx)
{
    (void) dev;
    (void) swapchain;
    (void) timeout;
    (void) fence;
    acquires++;
    last_acquired_sem = sem;
    *out_idx = next_acquire_imgidx;
    return VK_SUCCESS;
}
static VKAPI_ATTR VkResult VKAPI_CALL wait_fences(VkDevice dev,
    uint32_t count, const VkFence *fences, VkBool32 wait_all, uint64_t timeout)
{
    (void) dev;
    (void) count;
    (void) fences;
    (void) wait_all;
    (void) timeout;
    fence_waits++;
    return VK_SUCCESS;
}
void test_finish(pl_gpu gpu)
{
    finishes++;
}
static VKAPI_ATTR VkResult VKAPI_CALL create_sem(VkDevice dev,
    const VkSemaphoreCreateInfo *info, const VkAllocationCallbacks *alloc, VkSemaphore *out)
{
    const VkSemaphoreTypeCreateInfo *type = info->pNext;
    REQUIRE(type && type->sType == VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO);
    REQUIRE(type->semaphoreType == VK_SEMAPHORE_TYPE_TIMELINE);
    creates++;
    if (fail_create) return VK_ERROR_OUT_OF_HOST_MEMORY;
    *out = (VkSemaphore) 42;
    return VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL destroy_sem(VkDevice dev, VkSemaphore sem,
    const VkAllocationCallbacks *alloc)
{
    destroys++;
}
// Cancellation waits for its own hold's signal, never for the whole GPU.
static VKAPI_ATTR VkResult VKAPI_CALL wait_sems(VkDevice dev,
    const VkSemaphoreWaitInfo *info, uint64_t timeout)
{
    REQUIRE(info->semaphoreCount == 1 && info->pSemaphores[0] == (VkSemaphore) 42);
    REQUIRE(info->pValues[0] == held_value);
    waits++;
    waited_value = info->pValues[0];
    context.failed = fail_gpu;
    return fail_wait ? VK_ERROR_DEVICE_LOST : VK_SUCCESS;
}
static VKAPI_ATTR VkResult VKAPI_CALL release_images(VkDevice dev,
    const VkReleaseSwapchainImagesInfoKHR *info)
{
    REQUIRE(waits && waited_value == held_value);
    REQUIRE(info->imageIndexCount == 1 && info->pImageIndices[0] == next_acquire_imgidx);
    releases++;
    return release_result;
}

static void run_case(bool ext, int failure)
{
    holds = finishes = releases = creates = destroys = waits = 0;
    held_value = waited_value = 0;
    fail_create = failure == 1;
    fail_hold = failure == 2;
    fail_gpu = failure == 3;
    release_result = failure == 4 ? VK_ERROR_SURFACE_LOST_KHR : VK_SUCCESS;
    fail_wait = failure == 5;
    context = (struct vk_ctx) {
        .CreateSemaphore = create_sem,
        .DestroySemaphore = destroy_sem,
        .WaitSemaphores = wait_sems,
        .AcquireNextImageKHR = acquire_next_image,
        .ReleaseSwapchainImagesKHR = ext ? NULL : release_images,
        .ReleaseSwapchainImagesEXT = ext ? release_images : NULL,
    };
    pl_mutex_init(&context.lock);
    struct pl_gpu_t dummy_gpu = {0};
    struct pl_swapchain_t *sw = pl_zalloc_obj(NULL, sw, struct priv);
    sw->gpu = &dummy_gpu;
    struct priv *p = PL_PRIV(sw);
    p->impl = vulkan_swapchain;
    p->vk = &context;
    p->has_swapchain_maintenance1 = true;
    pl_mutex_init(&p->lock);
    atomic_init(&p->frame_state, FRAME_IDLE);
    struct vk_swapchain current = {.last_imgidx = 0};
    pl_tex images[] = {NULL};
    current.images.elem = images;
    current.images.num = 1;
    p->current = &current;
    REQUIRE(pl_swapchain_can_cancel_frame(sw));
    REQUIRE(pl_swapchain_cancel_frame(sw) == PL_SWAPCHAIN_CANCEL_NO_FRAME);
    // A successful case cancels twice: the second reuses the semaphore.
    for (int frame = 0; frame < (failure ? 1 : 2); frame++) {
        pl_mutex_lock(&p->lock);
        current.last_imgidx = 0;
        atomic_store(&p->frame_state, FRAME_ACQUIRED);
        const enum pl_swapchain_cancel_result result = pl_swapchain_cancel_frame(sw);
        REQUIRE(result == (failure ? PL_SWAPCHAIN_CANCEL_FAILED : PL_SWAPCHAIN_CANCELLED));
        REQUIRE(atomic_load(&p->frame_state) == (failure ? FRAME_CANCEL_FAILED : FRAME_IDLE));
        // This blocks and fails the test timeout if cancellation retained the lock.
        pl_mutex_lock(&p->lock);
        pl_mutex_unlock(&p->lock);
        const int cancels = frame + 1;
        REQUIRE(creates == 1 && destroys == 0 && finishes == 0);
        REQUIRE(holds == (fail_create ? 0 : cancels) && held_value == holds);
        REQUIRE(waits == (fail_create || fail_hold ? 0 : cancels));
        REQUIRE(releases == (fail_create || fail_hold || fail_gpu || fail_wait ? 0 : cancels));
        REQUIRE(current.last_imgidx == (failure ? 0 : -1));
        REQUIRE(pl_swapchain_cancel_frame(sw) ==
            (failure ? PL_SWAPCHAIN_CANCEL_FAILED : PL_SWAPCHAIN_CANCEL_NO_FRAME));
    }
    REQUIRE(p->cancel_sem == (fail_create ? VK_NULL_HANDLE : (VkSemaphore) 42));
    if (failure) {
        struct pl_swapchain_frame frame;
        REQUIRE(!pl_swapchain_start_frame(sw, &frame));
    }
    pl_mutex_destroy(&p->lock);
    pl_mutex_destroy(&context.lock);
    pl_free(sw);
}

static void test_cancel_preserves_sems_in_slot(void)
{
    holds = finishes = releases = creates = destroys = waits = acquires = 0;
    held_value = waited_value = 0;
    fail_create = fail_hold = fail_gpu = fail_wait = false;
    release_result = VK_SUCCESS;
    last_acquired_sem = VK_NULL_HANDLE;
    context = (struct vk_ctx) {
        .CreateSemaphore = create_sem,
        .DestroySemaphore = destroy_sem,
        .WaitSemaphores = wait_sems,
        .AcquireNextImageKHR = acquire_next_image,
        .ReleaseSwapchainImagesKHR = release_images,
    };
    pl_mutex_init(&context.lock);
    struct pl_gpu_t dummy_gpu = {0};
    struct pl_swapchain_t *sw = pl_zalloc_obj(NULL, sw, struct priv);
    sw->gpu = &dummy_gpu;
    struct priv *p = PL_PRIV(sw);
    p->impl = vulkan_swapchain;
    p->vk = &context;
    p->has_swapchain_maintenance1 = true;
    pl_mutex_init(&p->lock);
    atomic_init(&p->frame_state, FRAME_IDLE);
    struct pl_tex_t dummy_tex = {0};
    pl_tex images[] = {&dummy_tex};
    VkSemaphore sems[] = {(VkSemaphore) 101, (VkSemaphore) 102, (VkSemaphore) 103};
    struct vk_swapchain current = {.last_imgidx = -1, .idx_sems_in = 0};
    current.images.elem = images;
    current.images.num = 1;
    current.sems_in.elem = sems;
    current.sems_in.num = 3;
    p->current = &current;
    // Consecutive start + cancel cycles must reuse the retired acquisition
    // semaphore rather than advancing onto semaphores owned by queued presents.
    for (int i = 0; i < 6; i++) {
        struct pl_swapchain_frame frame;
        REQUIRE(pl_swapchain_start_frame(sw, &frame));
        REQUIRE(last_acquired_sem == (VkSemaphore) 101);
        REQUIRE(current.idx_sems_in == 0);
        REQUIRE(pl_swapchain_cancel_frame(sw) == PL_SWAPCHAIN_CANCELLED);
        REQUIRE(current.idx_sems_in == 0);
    }
    REQUIRE(acquires == 6 && releases == 6);
    pl_mutex_destroy(&p->lock);
    pl_mutex_destroy(&context.lock);
    pl_free(sw);
}

static void test_fenced_spare_swap_avoids_in_flight_sem_on_out_of_order_acquire(void)
{
    holds = finishes = releases = creates = destroys = waits = acquires = fence_waits = 0;
    held_value = waited_value = 0;
    fail_create = fail_hold = fail_gpu = fail_wait = false;
    release_result = VK_SUCCESS;
    last_acquired_sem = VK_NULL_HANDLE;
    next_acquire_imgidx = 0;
    context = (struct vk_ctx) {
        .CreateSemaphore = create_sem,
        .DestroySemaphore = destroy_sem,
        .WaitSemaphores = wait_sems,
        .WaitForFences = wait_fences,
        .AcquireNextImageKHR = acquire_next_image,
        .ReleaseSwapchainImagesKHR = release_images,
    };
    pl_mutex_init(&context.lock);
    struct pl_gpu_t dummy_gpu = {0};
    struct pl_swapchain_t *sw = pl_zalloc_obj(NULL, sw, struct priv);
    sw->gpu = &dummy_gpu;
    struct priv *p = PL_PRIV(sw);
    p->impl = vulkan_swapchain;
    p->vk = &context;
    p->has_swapchain_maintenance1 = true;
    pl_mutex_init(&p->lock);
    atomic_init(&p->frame_state, FRAME_IDLE);
    struct pl_tex_t tex0 = {0}, tex1 = {0}, tex2 = {0};
    pl_tex images[] = {&tex0, &tex1, &tex2};
    // sems[0..2] belong to images 0..2; sems[3] is the dedicated spare.
    VkSemaphore sems[] = {(VkSemaphore) 200, (VkSemaphore) 201, (VkSemaphore) 202, (VkSemaphore) 203};
    VkSemaphore sems_out[] = {(VkSemaphore) 300, (VkSemaphore) 301, (VkSemaphore) 302};
    VkFence fences[] = {(VkFence) 400, (VkFence) 401, (VkFence) 402};
    struct vk_swapchain current = {.last_imgidx = -1, .idx_sems_in = 0};
    current.images.elem = images;
    current.images.num = 3;
    current.sems_in.elem = sems;
    current.sems_in.num = 4;
    current.sems_out.elem = sems_out;
    current.sems_out.num = 3;
    current.fences_out.elem = fences;
    current.fences_out.num = 3;
    p->current = &current;

    // Acquire img 0 with spare (203), cancel -> spare 203 stays retired & reused.
    struct pl_swapchain_frame frame;
    next_acquire_imgidx = 0;
    REQUIRE(pl_swapchain_start_frame(sw, &frame));
    REQUIRE(last_acquired_sem == (VkSemaphore) 203);
    REQUIRE(pl_swapchain_cancel_frame(sw) == PL_SWAPCHAIN_CANCELLED);
    REQUIRE(sems[3] == (VkSemaphore) 203);

    // Acquire img 0 with spare (203), submit -> swaps sems[0] (200) into spare;
    // img 0 now owns 203 (in flight).
    fail_hold = true; // short-circuit vk_sw_submit_frame_ex after swap & before GPU submit
    next_acquire_imgidx = 0;
    REQUIRE(pl_swapchain_start_frame(sw, &frame));
    REQUIRE(last_acquired_sem == (VkSemaphore) 203);
    REQUIRE(!pl_swapchain_submit_frame(sw));
    REQUIRE(sems[0] == (VkSemaphore) 203);
    REQUIRE(sems[3] == (VkSemaphore) 200);

    // Out-of-order repeated acquires of img 1 & img 2 (never reacquiring img 0)
    // must NEVER reuse img 0's in-flight semaphore (203)!
    const uint32_t seq[] = {1, 2, 1, 2, 1, 1};
    for (size_t i = 0; i < sizeof(seq) / sizeof(seq[0]); i++) {
        next_acquire_imgidx = seq[i];
        fail_hold = false;
        REQUIRE(pl_swapchain_start_frame(sw, &frame));
        REQUIRE(last_acquired_sem != (VkSemaphore) 203);
        if (i % 2 == 0) {
            REQUIRE(pl_swapchain_cancel_frame(sw) == PL_SWAPCHAIN_CANCELLED);
        } else {
            fail_hold = true;
            REQUIRE(!pl_swapchain_submit_frame(sw));
        }
        REQUIRE(sems[0] == (VkSemaphore) 203);
    }
    REQUIRE(fence_waits == 8);
    next_acquire_imgidx = 0;
    pl_mutex_destroy(&p->lock);
    pl_mutex_destroy(&context.lock);
    pl_free(sw);
}

int main(void)
{
    for (int ext = 0; ext < 2; ext++)
        for (int failure = 0; failure <= 5; failure++)
            run_case(ext, failure);
    test_cancel_preserves_sems_in_slot();
    test_fenced_spare_swap_avoids_in_flight_sem_on_out_of_order_acquire();

    struct pl_gpu_t dummy_gpu = {0};
    struct pl_swapchain_t *sw = pl_zalloc_obj(NULL, sw, struct priv);
    sw->gpu = &dummy_gpu;
    struct priv *p = PL_PRIV(sw);
    p->vk = &context;
    REQUIRE(!pl_swapchain_can_cancel_frame(sw));
    REQUIRE(pl_swapchain_cancel_frame(sw) == PL_SWAPCHAIN_CANCEL_UNSUPPORTED);
    p->impl = vulkan_swapchain;
    REQUIRE(!pl_swapchain_can_cancel_frame(sw));
    REQUIRE(pl_swapchain_cancel_frame(sw) == PL_SWAPCHAIN_CANCEL_UNSUPPORTED);
    p->has_swapchain_maintenance1 = true;
    context.ReleaseSwapchainImagesKHR = NULL;
    context.ReleaseSwapchainImagesEXT = NULL;
    REQUIRE(!pl_swapchain_can_cancel_frame(sw));
    REQUIRE(pl_swapchain_cancel_frame(sw) == PL_SWAPCHAIN_CANCEL_UNSUPPORTED);
    pl_free(sw);
}
