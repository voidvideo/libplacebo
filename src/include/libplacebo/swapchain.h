/*
 * This file is part of libplacebo.
 *
 * libplacebo is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * libplacebo is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with libplacebo.  If not, see <http://www.gnu.org/licenses/>.
 */

#ifndef LIBPLACEBO_SWAPCHAIN_H_
#define LIBPLACEBO_SWAPCHAIN_H_

#include <libplacebo/common.h>
#include <libplacebo/colorspace.h>
#include <libplacebo/gpu.h>

PL_API_BEGIN

// This abstraction represents a low-level interface to visible surfaces
// exposed by a graphics API (and accompanying GPU instance), allowing users to
// directly present frames to the screen (or window, typically). This is a
// sister API to gpu.h and follows the same convention w.r.t undefined behavior.
//
// Thread-safety: Safe
typedef const struct pl_swapchain_t {
    pl_log log;
    pl_gpu gpu;
} *pl_swapchain;

// Destroys this swapchain. May be used at any time, and may block until the
// completion of all outstanding rendering commands. The swapchain and any
// resources retrieved from it must not be used afterwards.
PL_API void pl_swapchain_destroy(pl_swapchain *sw);

// Returns the approximate current swapchain latency in vsyncs, or 0 if
// unknown. A latency of 1 means that `submit_frame` followed by `swap_buffers`
// will block until the just-submitted frame has finished rendering. Typical
// values are 2 or 3, which enable better pipelining by allowing the GPU to be
// processing one or two frames at the same time as the user is preparing the
// next for submission.
PL_API int pl_swapchain_latency(pl_swapchain sw);

// Update/query the swapchain size. This function performs both roles: it tries
// setting the swapchain size to the values requested by the user, and returns
// in the same variables what width/height the swapchain was actually set to -
// which may be (substantially) different from the values requested by the
// user. A value of 0 means "unknown/none" (in which case, libplacebo won't try
// updating the size - it will simply return the current state of the
// swapchain). It's also possible for libplacebo to return values of 0, such as
// in the case that the swapchain doesn't exist yet.
//
// Returns false on significant errors (e.g. dead surface). This function can
// effectively be used to probe if creating a swapchain works.
PL_API bool pl_swapchain_resize(pl_swapchain sw, int *width, int *height);

// Backwards compatibility
#define pl_swapchain_colors pl_color_space

// Inform the swapchain about the input color space. This API deliberately
// provides no feedback, because the swapchain can internally decide what to do
// with this information, including ignoring it entirely, or applying it
// asynchronously. Users must still base their rendering on the value of
// `pl_swapchain_frame.color_space`.
//
// Note: Calling this function a second time completely overrides any
// previously specified hint. So calling this on {0} or NULL resets the
// swapchain back to its initial/preferred colorspace.
//
// Note: If `csp->transfer` is a HDR transfer curve but HDR metadata is left
// unspecified, the HDR metadata defaults to `pl_hdr_metadata_hdr10`.
// Conversely, if the HDR metadata is non-empty but `csp->transfer` is left as
// PL_COLOR_TRC_UNKNOWN, then it instead defaults to PL_COLOR_TRC_PQ.
PL_API void pl_swapchain_colorspace_hint(pl_swapchain sw, const struct pl_color_space *csp);

// The struct used to hold the results of `pl_swapchain_start_frame`
struct pl_swapchain_frame {
    // A texture representing the framebuffer users should use for rendering.
    // It's guaranteed that `fbo->params.renderable` and `fbo->params.blit_dst`
    // will be true, but no other guarantees are made - not even that
    // `fbo->params.format` is a real format.
    pl_tex fbo;

    // If true, the user should assume that this framebuffer will be flipped
    // as a result of presenting it on-screen. If false, nothing special needs
    // to be done - but if true, users should flip the coordinate system of
    // the `pl_pass` that is rendering to this framebuffer.
    //
    // Note: Normally, libplacebo follows the convention that (0,0) represents
    // the top left of the image/screen. So when flipped is true, this means
    // (0,0) on this framebuffer gets displayed as the bottom left of the image.
    bool flipped;

    // Indicates the color representation this framebuffer will be interpreted
    // as by the host system / compositor / display, including the bit depth
    // and alpha handling (where available).
    struct pl_color_repr color_repr;
    struct pl_color_space color_space;
};

// Retrieve a new frame from the swapchain. Returns whether successful. It's
// worth noting that this function can fail sporadically for benign reasons,
// for example the window being invisible or inaccessible. This function may
// block until an image is available, which may be the case if the GPU is
// rendering frames significantly faster than the display can output them. It
// may also be non-blocking, so users shouldn't rely on this call alone in
// order to meter rendering speed. (Specifics depend on the underlying graphics
// API)
PL_API bool pl_swapchain_start_frame(pl_swapchain sw, struct pl_swapchain_frame *out_frame);

// Whether this backend can end an acquired frame without presenting it.
// Query before acquisition if the caller requires cancellation. Support is
// fixed for the lifetime of the swapchain; this query does not wait for a frame.
// Vulkan requires enabled KHR/EXT swapchainMaintenance1 support. Backends
// without a cancellation implementation return false.
PL_API bool pl_swapchain_can_cancel_frame(pl_swapchain sw);

enum pl_swapchain_cancel_result {
    // The acquisition ended. No image was presented. Another frame may start.
    PL_SWAPCHAIN_CANCELLED = 0,
    // This backend cannot cancel. No state changed, including any acquisition.
    PL_SWAPCHAIN_CANCEL_UNSUPPORTED,
    // No acquired frame exists. No state changed.
    PL_SWAPCHAIN_CANCEL_NO_FRAME,
    // Cancellation failed. The frame transaction ended and its lock was
    // released, but native release is not guaranteed. Destroy the swapchain;
    // do not start, submit, resize or otherwise reuse it.
    PL_SWAPCHAIN_CANCEL_FAILED,
};

// End the current acquisition without presenting its contents. Call on the
// acquiring thread, after all application access to the frame has ended, and
// serialize with start/submit/cancel. Vulkan waits for the GPU work on the
// acquired image to end (its release requires it), not for the whole GPU. Success
// invalidates the borrowed frame and generates no presentation feedback.
// A terminal failure also invalidates the frame. UNSUPPORTED leaves it intact.
// Unlike submission, this operation never substitutes or displays any pixels.
PL_API enum pl_swapchain_cancel_result pl_swapchain_cancel_frame(pl_swapchain sw);

// Submits the previously started frame. Non-blocking. This must be issued in
// lockstep with pl_swapchain_start_frame unless the acquisition was cancelled.
// There is no way to start multiple frames and submit them out-of-order. The frames submitted this way will
// generally be made visible in a first-in first-out fashion, although
// specifics depend on the mechanism used to create the pl_swapchain. (See the
// platform-specific APIs for more info).
//
// Returns whether successful. This should normally never fail, unless the
// GPU/surface has been lost or some other critical error has occurred. The
// "started" frame is consumed even in the event of failure.
//
// Note that `start_frame` and `submit_frame` form a lock pair, i.e. trying to
// call e.g. `pl_swapchain_resize` from another thread will block until
// `pl_swapchain_submit_frame` or a supported cancellation is finished.
PL_API bool pl_swapchain_submit_frame(pl_swapchain sw);

// Presentation stages which a swapchain may be able to report after a frame
// has been submitted. Support is surface-specific and must be queried with
// `pl_swapchain_get_present_feedback_capabilities`.
enum pl_swapchain_present_stage {
    // The first pixel of the submitted image has reached the presentation
    // target. On a physical display this is the start of scanout; a compositor
    // may define the target at its own presentation boundary.
    PL_SWAPCHAIN_PRESENT_STAGE_FIRST_PIXEL_OUT = 1 << 0,
};

// Result of an extended frame submission.
enum pl_swapchain_submit_result {
    // The frame was not submitted.
    PL_SWAPCHAIN_SUBMIT_FAILED = 0,
    // The frame was submitted, but no completion feedback will be produced.
    PL_SWAPCHAIN_SUBMITTED_UNTRACKED,
    // The frame was submitted and completion feedback was accepted.
    PL_SWAPCHAIN_SUBMITTED_TRACKED,
};

struct pl_swapchain_submit_params {
    // Opaque caller value returned unchanged in `pl_swapchain_present_feedback`.
    // A value of zero is valid.
    uint64_t token;

    // Bitwise combination of `enum pl_swapchain_present_stage`. Unsupported
    // stages make the successful submission untracked rather than failing it.
    uint32_t feedback_stages;
};

enum pl_swapchain_present_feedback_status {
    // Every requested stage in `completed_stages` was definitively reached.
    PL_SWAPCHAIN_PRESENT_FEEDBACK_COMPLETED = 0,
    // The presentation request will not produce completion proof, for example
    // because the native swapchain was replaced or the requested stage was
    // definitively not reached.
    PL_SWAPCHAIN_PRESENT_FEEDBACK_DISCARDED,
};

// Clock containing a returned presentation-stage timestamp. The timestamp is
// in the native units of this clock. MONOTONIC, MONOTONIC_RAW and the two
// swapchain-local clocks use nanoseconds; PERFORMANCE_COUNTER uses QPC ticks;
// DEVICE uses the device timestamp period.
enum pl_swapchain_present_clock {
    PL_SWAPCHAIN_PRESENT_CLOCK_UNKNOWN = 0,
    PL_SWAPCHAIN_PRESENT_CLOCK_MONOTONIC,
    PL_SWAPCHAIN_PRESENT_CLOCK_MONOTONIC_RAW,
    PL_SWAPCHAIN_PRESENT_CLOCK_PERFORMANCE_COUNTER,
    PL_SWAPCHAIN_PRESENT_CLOCK_PRESENT_STAGE_LOCAL,
    PL_SWAPCHAIN_PRESENT_CLOCK_SWAPCHAIN_LOCAL,
    PL_SWAPCHAIN_PRESENT_CLOCK_DEVICE,
};

// Simultaneous samples which correlate the presentation clock to the host
// clock used by the application. `clock_timestamp` uses the same domain,
// identity and units as `pl_swapchain_present_feedback.timestamp`.
// `host_timestamp` uses `host_clock`; MONOTONIC and MONOTONIC_RAW are in
// nanoseconds and PERFORMANCE_COUNTER is in QPC ticks. `max_deviation_ns` is
// the maximum deviation between the two samples in nanoseconds. A zero
// `clock_timestamp`, `host_timestamp`, or UNKNOWN host clock means that no
// correlation was available for this report.
struct pl_swapchain_present_clock_correlation {
    uint64_t clock_timestamp;
    uint64_t host_timestamp;
    enum pl_swapchain_present_clock host_clock;
    // Native identifier for the host clock, or zero when the host domain does
    // not require one.
    uint64_t host_clock_id;
    uint64_t max_deviation_ns;
};

struct pl_swapchain_present_feedback {
    uint64_t token;
    uint32_t completed_stages;
    enum pl_swapchain_present_feedback_status status;
    // Timestamp for FIRST_PIXEL_OUT when that stage completed, otherwise zero.
    uint64_t timestamp;
    enum pl_swapchain_present_clock clock;
    // Native identifier distinguishing multiple clocks of the same kind.
    uint64_t clock_id;
    // Optional mapping from the native presentation clock to the platform's
    // application clock. This has one cross-platform meaning: CLOCK_MONOTONIC
    // on POSIX systems and QPC on Windows.
    struct pl_swapchain_present_clock_correlation correlation;
};

// Returns the presentation stages supported by this swapchain and its current
// surface. The returned mask may change after swapchain recreation.
PL_API uint32_t pl_swapchain_get_present_feedback_capabilities(pl_swapchain sw);

// Submits the previously started frame and optionally requests asynchronous
// presentation feedback. This consumes the started frame in all cases, just
// like `pl_swapchain_submit_frame`.
PL_API enum pl_swapchain_submit_result pl_swapchain_submit_frame_ex(
    pl_swapchain sw, const struct pl_swapchain_submit_params *params);

// Non-blockingly drains up to `max_feedback` completed or discarded
// presentation reports. Returns the number written to `out_feedback`.
PL_API int pl_swapchain_poll_present_feedback(
    pl_swapchain sw, struct pl_swapchain_present_feedback *out_feedback,
    int max_feedback);

// Performs a "buffer swap", or some generalization of the concept. In layman's
// terms, this blocks until the execution of the Nth previously submitted frame
// has been "made complete" in some sense. (The N derives from the swapchain's
// built-in latency. See `pl_swapchain_latency` for more information).
//
// Users should include this call in their rendering loops in order to make
// sure they aren't submitting rendering commands faster than the GPU can
// process them, which would potentially lead to a queue overrun or exhaust
// memory.
//
// An example loop might look like this:
//
//     while (rendering) {
//         struct pl_swapchain_frame frame;
//         bool ok = pl_swapchain_start_frame(swapchain, &frame);
//         if (!ok) {
//             /* wait some time, or decide to stop rendering */
//             continue;
//         }
//
//         /* do some rendering with frame.fbo */
//
//         ok = pl_swapchain_submit_frame(swapchain);
//         if (!ok)
//             break;
//
//         pl_swapchain_swap_buffers(swapchain);
//     }
//
// The duration this function blocks for, if at all, may be very inconsistent
// and should not be used as an authoritative source of vsync timing
// information without sufficient smoothing/filtering (and if so, the time that
// `start_frame` blocked for should also be included).
PL_API void pl_swapchain_swap_buffers(pl_swapchain sw);

PL_API_END

#endif // LIBPLACEBO_SWAPCHAIN_H_
