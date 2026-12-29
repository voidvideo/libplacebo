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

#include <math.h>

#include "common.h"
#include "filters.h"
#include "hash.h"
#include "shaders.h"
#include "dispatch.h"
#include "frame_mixer_job.h"

#include "renderer.h"

struct cached_frame {
    uint64_t signature;
    uint64_t params_hash; // for detecting `pl_render_params` changes
    struct pl_color_space color;
    struct pl_color_space target_color; // mapping intent, including original transfer
    enum pl_frame_mixer_input input_domain;
    struct pl_color_repr repr;
    struct pl_icc_profile profile;
    pl_rect2df crop;
    pl_tex tex;
    const struct pl_hook_texture *prepared_tex;
    int comps;
    bool evict; // for garbage collection
};

struct sampler {
    pl_shader_obj upscaler_state;
    pl_shader_obj downscaler_state;
};

struct osd_vertex {
    float pos[2];
    float coord[2];
    float color[4];
};

struct icc_state {
    pl_icc_object icc;
    uint64_t error; // set to profile signature on failure
};

struct pl_renderer_t {
    pl_gpu gpu;
    pl_dispatch dp;
    pl_log log;

    // Cached feature checks (inverted)
    enum pl_render_error errors;

    // List containing signatures of disabled hooks
    PL_ARRAY(uint64_t) disabled_hooks;

    // Shader resource objects and intermediate textures (FBOs)
    pl_shader_obj tone_map_state;
    pl_shader_obj dither_state;
    pl_shader_obj grain_state[4];
    pl_shader_obj lut_state[3];
    pl_shader_obj icc_state[2];
    PL_ARRAY(pl_tex) fbos[PL_RENDER_STAGE_COUNT];
    struct sampler sampler_main;
    struct sampler sampler_contrast;
    struct sampler samplers_src[4];
    struct sampler samplers_dst[4];
    struct sampler samplers_el[4];

    // Temporary storage for vertex/index data
    PL_ARRAY(struct osd_vertex) osd_vertices;
    PL_ARRAY(uint32_t) osd_indices;
    struct pl_vertex_attrib osd_attribs[3];

    // Frame cache (for frame mixing / interpolation)
    PL_ARRAY(struct cached_frame) frames;
    PL_ARRAY(pl_tex) frame_fbos;

    // For debugging / logging purposes
    int prev_dither;

    // For backwards compatibility
    struct icc_state icc_fallback[2];
};

// Candidate-owned strict traversal. GPU handles are never fabricated: logical
// intermediates retain metadata until submit stages their actual storage.
struct prepared_render_pass {
    pl_dispatch destination;
    pl_dispatch_description description;
    pl_dispatch_preparation request;
    pl_dispatch_prepared ready;
    struct pl_renderer_dispatch_inputs diagnostic_inputs;
};

struct prepared_frame_shape {
    int w, h, d;
    pl_fmt format;
    bool sampleable, renderable, storable;
    enum pl_sampler_type sampler_type;
    struct pl_plane plane; // texture is always NULL; only scalar metadata retained
    pl_rect2df crop;
};

struct prepared_hook_state {
    const struct pl_hook *hook;
    void *data;
};

#define MAX_MIX_FRAMES 16

struct prepared_mix_variant {
    int pass_start, pass_end, texture_start, texture_end;
};

struct prepared_capture {
    const struct pl_hook_texture *texture;
    struct pl_renderer_capture image;
};

struct pl_renderer_preparation_t {
    pl_renderer rr;
    struct pl_renderer_snapshot snapshot;
    PL_ARRAY(struct prepared_render_pass) passes;
    PL_ARRAY(struct pl_hook_texture *) textures;
    PL_ARRAY(pl_shader_obj) luts;
    PL_ARRAY(struct prepared_hook_state) hook_states;
    enum pl_renderer_prepare_result result;
    const char *error;
    bool submitted;
    bool synchronous;
    bool executing;
    bool checking;
    int pass_index, texture_index;
    PL_ARRAY(struct prepared_capture) captures;
    bool captures_valid;
    pl_renderer_preparation capture_active; // borrowed only during capture execution
    enum pl_hook_stage capture_stages;
    uint8_t shader_id, frame_index;
    struct pass_state *current;
    struct prepared_frame_shape image_shape[PL_MAX_PLANES], target_shape[PL_MAX_PLANES];
    int image_planes, target_planes;
    bool mix, mix_direct, mix_valid, source_only;
    pl_fmt external_cache_format;
    enum pl_handle_type external_cache_export;
    int num_sources;
    pl_renderer_preparation *sources;
    bool *source_used;
    int capture_sources[MAX_MIX_FRAMES], num_capture_sources;
    struct prepared_mix_variant variants[MAX_MIX_FRAMES];
    uint64_t mix_signature;
    struct cached_frame mix_frame, preview_frame;
    int mix_output_pass, mix_output_texture;
    uint8_t shader_frame_index;
};

static void prepare_fail(pl_renderer_preparation p,
                         enum pl_renderer_prepare_result result,
                         const char *error);

static void *prepared_hook_state(pl_renderer_preparation p,
                                 const struct pl_hook *hook)
{
    if (!hook->prepared_state_size)
        return NULL;
    for (int i = 0; i < p->hook_states.num; i++) {
        if (p->hook_states.elem[i].hook == hook)
            return p->hook_states.elem[i].data;
    }
    if (p->checking || p->executing) {
        prepare_fail(p, PL_RENDERER_PREPARE_NOT_READY,
                     "prepared hook state graph changed");
        return NULL;
    }
    void *data = pl_zalloc(p, hook->prepared_state_size);
    if (!data) {
        prepare_fail(p, PL_RENDERER_PREPARE_FAILED,
                     "failed allocating prepared hook state");
        return NULL;
    }
    PL_ARRAY_APPEND(p, p->hook_states, ((struct prepared_hook_state) {
        .hook = hook,
        .data = data,
    }));
    return data;
}

static void reset_prepared_hook_states(pl_renderer_preparation p)
{
    for (int i = 0; i < p->hook_states.num; i++) {
        struct prepared_hook_state *state = &p->hook_states.elem[i];
        if (state->hook->reset_prepared)
            state->hook->reset_prepared(state->hook->priv, state->data,
                                        p->executing);
    }
}

enum {
    // Index into `lut_state`
    LUT_IMAGE,
    LUT_TARGET,
    LUT_PARAMS,
};

enum {
    // Index into `icc_state`
    ICC_IMAGE,
    ICC_TARGET
};

pl_renderer pl_renderer_create(pl_log log, pl_gpu gpu)
{
    pl_renderer rr = pl_alloc_ptr(NULL, rr);
    *rr = (struct pl_renderer_t) {
        .gpu  = gpu,
        .log = log,
        .dp  = pl_dispatch_create(log, gpu),
        .osd_attribs = {
            {
                .name = "pos",
                .offset = offsetof(struct osd_vertex, pos),
                .fmt = pl_find_vertex_fmt(gpu, PL_FMT_FLOAT, 2),
            }, {
                .name = "coord",
                .offset = offsetof(struct osd_vertex, coord),
                .fmt = pl_find_vertex_fmt(gpu, PL_FMT_FLOAT, 2),
            }, {
                .name = "osd_color",
                .offset = offsetof(struct osd_vertex, color),
                .fmt = pl_find_vertex_fmt(gpu, PL_FMT_FLOAT, 4),
            }
        },
    };

    assert(rr->dp);
    return rr;
}

static void sampler_destroy(pl_renderer rr, struct sampler *sampler)
{
    pl_shader_obj_destroy(&sampler->upscaler_state);
    pl_shader_obj_destroy(&sampler->downscaler_state);
}

void pl_renderer_destroy(pl_renderer *p_rr)
{
    pl_renderer rr = *p_rr;
    if (!rr)
        return;

    // Free all intermediate FBOs
    for (int n = 0; n < PL_ARRAY_SIZE(rr->fbos); n++) {
        for (int i = 0; i < rr->fbos[n].num; i++)
            pl_tex_destroy(rr->gpu, &rr->fbos[n].elem[i]);
    }
    for (int i = 0; i < rr->frames.num; i++)
        pl_tex_destroy(rr->gpu, &rr->frames.elem[i].tex);
    for (int i = 0; i < rr->frame_fbos.num; i++)
        pl_tex_destroy(rr->gpu, &rr->frame_fbos.elem[i]);

    // Free all shader resource objects
    pl_shader_obj_destroy(&rr->tone_map_state);
    pl_shader_obj_destroy(&rr->dither_state);
    for (int i = 0; i < PL_ARRAY_SIZE(rr->lut_state); i++)
        pl_shader_obj_destroy(&rr->lut_state[i]);
    for (int i = 0; i < PL_ARRAY_SIZE(rr->grain_state); i++)
        pl_shader_obj_destroy(&rr->grain_state[i]);
    for (int i = 0; i < PL_ARRAY_SIZE(rr->icc_state); i++)
        pl_shader_obj_destroy(&rr->icc_state[i]);

    // Free all samplers
    sampler_destroy(rr, &rr->sampler_main);
    sampler_destroy(rr, &rr->sampler_contrast);
    for (int i = 0; i < PL_ARRAY_SIZE(rr->samplers_src); i++)
        sampler_destroy(rr, &rr->samplers_src[i]);
    for (int i = 0; i < PL_ARRAY_SIZE(rr->samplers_dst); i++)
        sampler_destroy(rr, &rr->samplers_dst[i]);
    for (int i = 0; i < PL_ARRAY_SIZE(rr->samplers_el); i++)
        sampler_destroy(rr, &rr->samplers_el[i]);

    // Free fallback ICC profiles
    for (int i = 0; i < PL_ARRAY_SIZE(rr->icc_fallback); i++)
        pl_icc_close(&rr->icc_fallback[i].icc);

    pl_dispatch_destroy(&rr->dp);
    pl_free_ptr(p_rr);
}

size_t pl_renderer_save(pl_renderer rr, uint8_t *out)
{
    return pl_cache_save(pl_gpu_cache(rr->gpu), out, out ? SIZE_MAX : 0);
}

void pl_renderer_load(pl_renderer rr, const uint8_t *cache)
{
    pl_cache_load(pl_gpu_cache(rr->gpu), cache, SIZE_MAX);
}

void pl_renderer_flush_cache(pl_renderer rr)
{
    for (int i = 0; i < rr->frames.num; i++)
        pl_tex_destroy(rr->gpu, &rr->frames.elem[i].tex);
    rr->frames.num = 0;

    pl_reset_detected_peak(rr->tone_map_state);
}

const struct pl_render_params pl_render_fast_params = { PL_RENDER_DEFAULTS };
const struct pl_render_params pl_render_default_params = {
    PL_RENDER_DEFAULTS
    .upscaler           = &pl_filter_lanczos,
    .downscaler         = &pl_filter_hermite,
    .frame_mixer        = &pl_filter_oversample,
    .sigmoid_params     = &pl_sigmoid_default_params,
    .dither_params      = &pl_dither_default_params,
    .peak_detect_params = &pl_peak_detect_default_params,
};

const struct pl_render_params pl_render_high_quality_params = {
    PL_RENDER_DEFAULTS
    .upscaler           = &pl_filter_ewa_lanczossharp,
    .downscaler         = &pl_filter_hermite,
    .frame_mixer        = &pl_filter_oversample,
    .sigmoid_params     = &pl_sigmoid_default_params,
    .peak_detect_params = &pl_peak_detect_high_quality_params,
    .color_map_params   = &pl_color_map_high_quality_params,
    .dither_params      = &pl_dither_default_params,
    .deband_params      = &pl_deband_default_params,
};

const struct pl_filter_preset pl_frame_mixers[] = {
    { "none",           NULL,                       "No frame mixing" },
    { "linear",         &pl_filter_bilinear,        "Linear frame mixing" },
    { "oversample",     &pl_filter_oversample,      "Oversample (AKA SmoothMotion)" },
    { "mitchell_clamp", &pl_filter_mitchell_clamp,  "Clamped Mitchell spline" },
    { "hermite",        &pl_filter_hermite,         "Cubic spline (Hermite)" },
    {0}
};

const int pl_num_frame_mixers = PL_ARRAY_SIZE(pl_frame_mixers) - 1;

const struct pl_filter_preset pl_scale_filters[] = {
    {"none",                NULL,                   "Built-in sampling"},
    {"oversample",          &pl_filter_oversample,  "Oversample (Aspect-preserving NN)"},
    COMMON_FILTER_PRESETS,
    {0}
};

const int pl_num_scale_filters = PL_ARRAY_SIZE(pl_scale_filters) - 1;

// Represents a "in-flight" image, which is either a shader that's in the
// process of producing some sort of image, or a texture that needs to be
// sampled from
struct img {
    // Effective texture size, always set
    int w, h;

    // Recommended format (falls back to fbofmt otherwise), only for shaders
    pl_fmt fmt;

    // Exactly *one* of these two is set:
    pl_shader sh;
    pl_tex tex;
    const struct pl_hook_texture *prepared_tex;

    // If true, created shaders will be set to unique
    bool unique;

    // Information about what to log/disable/fallback to if the shader fails
    const char *err_msg;
    enum pl_render_error err_enum;
    pl_tex err_tex;

    // Current effective source area, will be sampled by the main scaler
    pl_rect2df rect;

    // The current effective colorspace
    struct pl_color_repr repr;
    struct pl_color_space color;
    int comps;
};

// Plane 'type', ordered by incrementing priority
enum plane_type {
    PLANE_INVALID = 0,
    PLANE_ALPHA,
    PLANE_CHROMA,
    PLANE_LUMA,
    PLANE_RGB,
    PLANE_XYZ,
};

static inline enum plane_type detect_plane_type(const struct pl_plane *plane,
                                                const struct pl_color_repr *repr)
{
    if (pl_color_system_is_ycbcr_like(repr->sys)) {
        int t = PLANE_INVALID;
        for (int c = 0; c < plane->components; c++) {
            switch (plane->component_mapping[c]) {
            case PL_CHANNEL_Y: t = PL_MAX(t, PLANE_LUMA); continue;
            case PL_CHANNEL_A: t = PL_MAX(t, PLANE_ALPHA); continue;

            case PL_CHANNEL_CB:
            case PL_CHANNEL_CR:
                t = PL_MAX(t, PLANE_CHROMA);
                continue;

            default: continue;
            }
        }

        pl_assert(t);
        return t;
    }

    // Extra test for exclusive / separated alpha plane
    if (plane->components == 1 && plane->component_mapping[0] == PL_CHANNEL_A)
        return PLANE_ALPHA;

    switch (repr->sys) {
    case PL_COLOR_SYSTEM_UNKNOWN: // fall through to RGB
    case PL_COLOR_SYSTEM_RGB: return PLANE_RGB;
    case PL_COLOR_SYSTEM_XYZ: return PLANE_XYZ;

    // For the switch completeness check
    case PL_COLOR_SYSTEM_BT_601:
    case PL_COLOR_SYSTEM_BT_709:
    case PL_COLOR_SYSTEM_SMPTE_240M:
    case PL_COLOR_SYSTEM_BT_2020_NC:
    case PL_COLOR_SYSTEM_BT_2020_C:
    case PL_COLOR_SYSTEM_BT_2100_PQ:
    case PL_COLOR_SYSTEM_BT_2100_HLG:
    case PL_COLOR_SYSTEM_DOLBYVISION:
    case PL_COLOR_SYSTEM_YCGCO:
    case PL_COLOR_SYSTEM_YCGCO_RE:
    case PL_COLOR_SYSTEM_YCGCO_RO:
    case PL_COLOR_SYSTEM_COUNT:
        break;
    }

    pl_unreachable();
}

struct pass_state {
    void *tmp;
    pl_renderer rr;
    pl_renderer_preparation preparation;
    const struct pl_render_params *params;
    struct pl_render_info info; // for info callback

    // Represents the "current" image which we're in the process of rendering.
    // This is initially set by pass_read_image, and all of the subsequent
    // rendering steps will mutate this in-place.
    struct img img;

    // Represents the "reference rect". Canonically, this is functionally
    // equivalent to `image.crop`, but also updates as the refplane evolves
    // (e.g. due to user hook prescalers)
    pl_rect2df ref_rect;

    // Integer version of `target.crop`. Semantically identical.
    pl_rect2d dst_rect;

    // Logical end-to-end rotation
    pl_rotation rotation;

    // Cached copies of the `image` / `target` for this rendering pass,
    // corrected to make sure all rects etc. are properly defaulted/inferred.
    struct pl_frame image;
    struct pl_frame target;

    // Cached copies of the `prev` / `next` frames, for deinterlacing.
    struct pl_frame prev, next;

    // Cached copy of the `image->enhancement_layer`, so we can acquire/release it.
    struct pl_frame enhancement_layer;

    // Some extra plane metadata, inferred from `planes`
    enum plane_type src_type[4];
    int src_ref, dst_ref; // index into `planes`

    // Metadata for `rr->fbos`
    pl_fmt fbofmt[5];
    bool *fbos_used;
    bool need_peak_fbo; // need indirection for peak detection

    // Map of acquired frames
    struct {
        bool target, image, prev, next, enhancement_layer;
    } acquired;
};

static void prepare_fail(pl_renderer_preparation p,
                         enum pl_renderer_prepare_result result, const char *error)
{
    if (p && p->result == PL_RENDERER_PREPARE_OK) {
        p->result = result;
        p->error = error;
    }
}

static void prepare_lut(void *priv, pl_shader_obj lut)
{
    pl_renderer_preparation p = priv;
    for (int i = 0; i < p->luts.num; i++)
        if (p->luts.elem[i] == lut)
            return;
    if (p->capture_active) {
        for (int i = 0; i < p->capture_active->luts.num; i++) {
            if (p->capture_active->luts.elem[i] == lut)
                return;
        }
    }
    if (p->checking) {
        prepare_fail(p, PL_RENDERER_PREPARE_NOT_READY, "new LUT during preflight");
        return;
    }
    PL_ARRAY_APPEND(p, p->luts, lut);
}

static pl_shader prepared_begin(void *priv, pl_dispatch destination, bool unique)
{
    pl_renderer_preparation p = priv;
    // destination identifies the eventual owner, not a source of mutable IDs.
    if (!destination) {
        prepare_fail(p, PL_RENDERER_PREPARE_INVALID, "missing dispatch owner");
        return NULL;
    }
    // Dispatch completion returns builders to the destination's pool. Acquire
    // from that same pool while retaining the candidate's explicit identity.
    pl_shader sh = pl_dispatch_begin_ex(destination, false);
    if (!sh)
        return NULL;
    pl_shader_reset(sh, pl_shader_params(
        .gpu = p->rr->gpu,
        .id = unique ? p->shader_id++ : 0,
        .index = p->shader_frame_index,
        .dynamic_constants = p->snapshot.params->dynamic_constants,
        .profile = p->snapshot.params->profile,
        .description_only = !p->executing,
        .describe_lut = prepare_lut,
        .describe_priv = p,
    ));
    return sh;
}

static pl_shader pass_shader(struct pass_state *pass, bool unique)
{
    return pass->preparation ? prepared_begin(pass->preparation, pass->rr->dp, unique)
                             : pl_dispatch_begin_ex(pass->rr->dp, unique);
}

static struct pl_renderer_dispatch_inputs diagnostic_inputs(pl_renderer_preparation p)
{
    const struct pass_state *s = p->current;
    if (!s)
        return (struct pl_renderer_dispatch_inputs) {0};
    struct pl_renderer_dispatch_inputs result = {
        .source_color = s->image.color, .target_color = s->target.color,
        .intermediate_color = s->img.color,
        .source_repr = s->image.repr, .target_repr = s->target.repr,
        .intermediate_repr = s->img.repr,
        .source_crop = s->image.crop, .target_crop = s->target.crop,
        .intermediate_width = s->img.w, .intermediate_height = s->img.h,
        .shader_frame_index = p->shader_frame_index,
    };
    result.source_repr.dovi = result.target_repr.dovi = result.intermediate_repr.dovi = NULL;
    return result;
}

// Execution must find the pass compiled for this position in the same
// dispatch owner; anything else means the graph changed since preparation.
static bool prepared_slot_matches(pl_renderer_preparation p, pl_dispatch dp, int index)
{
    if (index < p->passes.num && p->passes.elem[index].destination == dp)
        return true;
    PL_WARN(p->rr, "Prepared renderer rejection: phase=execute pass=%d prepared_passes=%d "
            "owner_matches=%d frame_index=%u", index, p->passes.num,
            index < p->passes.num && p->passes.elem[index].destination == dp,
            (unsigned) p->shader_frame_index);
    prepare_fail(p, PL_RENDERER_PREPARE_NOT_READY, "dispatch graph changed");
    return false;
}

static enum pl_dispatch_result prepared_dispatch(pl_renderer_preparation p,
    pl_dispatch dp, const struct pl_dispatch_params *finish,
    const struct pl_dispatch_compute_params *compute,
    const struct pl_tex_params *target,
    const struct pl_dispatch_vertex_params *vertex)
{
    enum pl_dispatch_result result;
    if (p->result != PL_RENDERER_PREPARE_OK) {
        pl_dispatch_abort(dp, finish ? finish->shader : compute ? compute->shader : vertex->shader);
        return PL_DISPATCH_FAILED;
    }
    int index = p->pass_index++;
    const char *failure = "prepared dispatch execution rejected";
    if (p->executing) {
        if (!prepared_slot_matches(p, dp, index)) {
            pl_dispatch_abort(dp, finish ? finish->shader : compute ? compute->shader : vertex->shader);
            return PL_DISPATCH_NOT_READY;
        }
        result = finish ? pl_dispatch_finish_prepared(dp, p->passes.elem[index].ready, finish)
                        : compute ? pl_dispatch_compute_prepared(dp, p->passes.elem[index].ready, compute)
                                  : pl_dispatch_vertex_prepared(dp, p->passes.elem[index].ready, vertex);
    } else if (p->checking) {
        // Preflight accepts an unchanged pass from its signature. Shader text
        // is rebuilt only for the diagnostic of a rejected pass.
        if (index >= p->passes.num || p->passes.elem[index].destination != dp) {
            // The graph changed; a valid description still reports NOT_READY.
            pl_dispatch_description desc = NULL;
            failure = "dispatch description rejected";
            result = finish ? pl_dispatch_describe_finish(dp, finish, target, &desc)
                            : compute ? pl_dispatch_describe_compute(dp, compute, &desc)
                                      : pl_dispatch_describe_vertex(dp, vertex, target, &desc);
            pl_dispatch_description_destroy(&desc);
            if (result == PL_DISPATCH_OK) {
                failure = index >= p->passes.num ? "dispatch pass count increased"
                                                 : "dispatch owner changed";
                result = PL_DISPATCH_NOT_READY;
            }
        } else {
            pl_dispatch_prepared ready = p->passes.elem[index].ready;
            pl_dispatch_description desc = NULL;
            pl_dispatch_description *diag = p->snapshot.diagnostic ? &desc : NULL;
            failure = "dispatch description rejected";
            result = finish ? pl_dispatch_check_finish(dp, ready, finish, target, diag)
                            : compute ? pl_dispatch_check_compute(dp, ready, compute, diag)
                                      : pl_dispatch_check_vertex(dp, ready, vertex, target, diag);
            if (result == PL_DISPATCH_NOT_READY)
                failure = "dispatch description differs from compiled pass";
            if (desc) {
                const struct pl_renderer_prepare_diagnostic diagnostic = {
                    .pass_index = index,
                    .expected = pl_dispatch_prepared_params(ready),
                    .actual = pl_dispatch_description_params(desc),
                    .expected_inputs = p->passes.elem[index].diagnostic_inputs,
                    .actual_inputs = diagnostic_inputs(p),
                };
                p->snapshot.diagnostic(p->snapshot.owner, &diagnostic);
                pl_dispatch_description_destroy(&desc);
            }
        }
    } else {
        pl_dispatch_description desc = NULL;
        failure = "dispatch description rejected";
        result = finish ? pl_dispatch_describe_finish(dp, finish, target, &desc)
                        : compute ? pl_dispatch_describe_compute(dp, compute, &desc)
                                  : pl_dispatch_describe_vertex(dp, vertex, target, &desc);
        if (result == PL_DISPATCH_OK) {
            PL_ARRAY_APPEND(p, p->passes, (struct prepared_render_pass) {
                .destination = dp, .description = desc,
                .diagnostic_inputs = p->snapshot.diagnostic ? diagnostic_inputs(p)
                    : (struct pl_renderer_dispatch_inputs) {0},
            });
        }
    }
    if (result != PL_DISPATCH_OK) {
        PL_WARN(p->rr, "Prepared renderer rejection: reason=%s phase=%s pass=%d prepared_passes=%d "
                "kind=%s result=%d frame_index=%u", failure,
                p->executing ? "execute" : p->checking ? "preflight" : "describe",
                index, p->passes.num, finish ? "raster" : compute ? "compute" : "vertex",
                result, (unsigned) p->shader_frame_index);
        prepare_fail(p, result == PL_DISPATCH_NOT_READY ? PL_RENDERER_PREPARE_NOT_READY
                                                       : PL_RENDERER_PREPARE_FAILED, failure);
    }
    return result;
}

// A vertex pass with nothing to draw. Describing and preflight treat it as any
// vertex pass, so it occupies the same prepared slot whether or not it has
// geometry. Execution consumes the slot, checks that it belongs to this
// dispatch owner, and issues no draw.
static enum pl_dispatch_result prepared_vertex_nodraw(pl_renderer_preparation p,
    pl_dispatch dp, const struct pl_tex_params *target,
    const struct pl_dispatch_vertex_params *vertex)
{
    if (!p->executing || p->result != PL_RENDERER_PREPARE_OK)
        return prepared_dispatch(p, dp, NULL, NULL, target, vertex);
    if (!prepared_slot_matches(p, dp, p->pass_index++)) {
        pl_dispatch_abort(dp, vertex->shader);
        return PL_DISPATCH_NOT_READY;
    }
    pl_dispatch_abort(dp, vertex->shader);
    return PL_DISPATCH_OK;
}

static enum pl_dispatch_result prepared_finish(void *priv, pl_dispatch dp,
    const struct pl_dispatch_params *params, const struct pl_tex_params *target)
{
    return prepared_dispatch(priv, dp, params, NULL, target, NULL);
}

static enum pl_dispatch_result prepared_compute(void *priv, pl_dispatch dp,
    const struct pl_dispatch_compute_params *params)
{
    return prepared_dispatch(priv, dp, NULL, params, NULL, NULL);
}

static const struct pl_hook_texture *prepared_texture(struct pass_state *pass,
                                                      int w, int h, pl_fmt fmt, int comps)
{
    pl_renderer_preparation p = pass->preparation;
    fmt = PL_DEF(fmt, pass->fbofmt[PL_DEF(comps, 4)]);
    if (!fmt || w <= 0 || h <= 0) {
        prepare_fail(p, PL_RENDERER_PREPARE_FAILED, "invalid intermediate texture");
        return NULL;
    }
    int index = p->texture_index++;
    if (p->checking || p->executing) {
        if (index >= p->textures.num) {
            prepare_fail(p, PL_RENDERER_PREPARE_NOT_READY, "intermediate graph changed");
            return NULL;
        }
        const struct pl_hook_texture *tex = p->textures.elem[index];
        if (tex->params.w != w || tex->params.h != h || tex->params.format != fmt) {
            prepare_fail(p, PL_RENDERER_PREPARE_NOT_READY, "intermediate layout changed");
            return NULL;
        }
        return tex;
    }
    struct pl_hook_texture *tex = pl_zalloc_ptr(p, tex);
    tex->params = (struct pl_tex_params) {
        .w = w, .h = h, .format = fmt, .sampleable = true,
        .renderable = true, .storable = fmt->caps & PL_FMT_CAP_STORABLE,
        .blit_src = fmt->caps & PL_FMT_CAP_BLITTABLE,
    };
    tex->sampler_type = PL_SAMPLER_NORMAL;
    PL_ARRAY_APPEND(p, p->textures, tex);
    return tex;
}

static bool img_source(struct pass_state *pass, struct img *img, struct pl_sample_src *src);

static void find_fbo_format(struct pass_state *pass)
{
    const struct pl_render_params *params = pass->params;
    pl_renderer rr = pass->rr;
    if (params->disable_fbos || (rr->errors & PL_RENDER_ERR_FBO) || pass->fbofmt[4])
        return;

    struct {
        enum pl_fmt_type type;
        int depth;
        enum pl_fmt_caps caps;
    } configs[] = {
        // Prefer floating point formats first
        {PL_FMT_FLOAT, 16, PL_FMT_CAP_LINEAR},
        {PL_FMT_FLOAT, 16, PL_FMT_CAP_SAMPLEABLE},

        // Otherwise, fall back to unorm/snorm, preferring linearly sampleable
        {PL_FMT_UNORM, 16, PL_FMT_CAP_LINEAR},
        {PL_FMT_SNORM, 16, PL_FMT_CAP_LINEAR},
        {PL_FMT_UNORM, 16, PL_FMT_CAP_SAMPLEABLE},
        {PL_FMT_SNORM, 16, PL_FMT_CAP_SAMPLEABLE},

        // As a final fallback, allow 8-bit FBO formats (for UNORM only)
        {PL_FMT_UNORM, 8, PL_FMT_CAP_LINEAR},
        {PL_FMT_UNORM, 8, PL_FMT_CAP_SAMPLEABLE},
    };

    pl_fmt fmt = NULL;
    for (int i = 0; i < PL_ARRAY_SIZE(configs); i++) {
        if (params->force_low_bit_depth_fbos && configs[i].depth > 8)
            continue;

        fmt = pl_find_fmt(rr->gpu, configs[i].type, 4, configs[i].depth, 0,
                          PL_FMT_CAP_RENDERABLE | configs[i].caps);
        if (!fmt)
            continue;

        pass->fbofmt[4] = fmt;

        // Probe the right variant for each number of channels, falling
        // back to the next biggest format
        for (int c = 3; c >= 1; c--) {
            pass->fbofmt[c] = pl_find_fmt(rr->gpu, configs[i].type, c,
                                        configs[i].depth, 0, fmt->caps);
            pass->fbofmt[c] = PL_DEF(pass->fbofmt[c], pass->fbofmt[c+1]);
        }
        return;
    }

    PL_WARN(rr, "Found no renderable FBO format! Most features disabled");
    rr->errors |= PL_RENDER_ERR_FBO;
}

static bool conversion_lut(const struct pl_render_params *params)
{
    return params->lut && params->lut_type == PL_LUT_CONVERSION;
}

static bool linear_mixer_input(const struct pl_render_params *params)
{
    return params->frame_mixer_input == PL_FRAME_MIXER_INPUT_LINEAR;
}

static bool mixer_input_valid(const struct pl_render_params *params)
{
    return params->frame_mixer_input >= PL_FRAME_MIXER_INPUT_COMPLETED &&
           params->frame_mixer_input <= PL_FRAME_MIXER_INPUT_LINEAR &&
           !(linear_mixer_input(params) && (conversion_lut(params) || params->disable_fbos));
}

static struct pl_color_space mapped_color(const struct pl_frame *target,
                                          const struct pl_render_params *params)
{
    struct pl_color_space color = target->color;
    if (!conversion_lut(params))
        color.transfer = PL_COLOR_TRC_LINEAR;
    return color;
}

static struct pl_color_space cache_color(const struct pl_frame *target,
                                         const struct pl_render_params *params)
{
    return linear_mixer_input(params) ? mapped_color(target, params) : target->color;
}

static bool cache_color_equal(const struct cached_frame *frame,
                              const struct pl_frame *target,
                              const struct pl_render_params *params)
{
    struct pl_color_space expected = cache_color(target, params);
    return frame->input_domain == params->frame_mixer_input &&
           pl_color_space_equal(&frame->color, &expected) &&
           pl_color_space_equal(&frame->target_color, &target->color);
}

// Only the explicit linear contract requires floating-point source storage.
// Completed RGB keeps the renderer's existing intermediate-format policy.
static pl_fmt cache_format(struct pass_state *pass)
{
    if (pass->preparation && pass->preparation->external_cache_format)
        return pass->preparation->external_cache_format;
    if (!linear_mixer_input(pass->params))
        return pass->fbofmt[4];
    return pl_find_fmt(pass->rr->gpu, PL_FMT_FLOAT, 4, 16, 0,
                      PL_FMT_CAP_RENDERABLE | PL_FMT_CAP_SAMPLEABLE |
                      PL_FMT_CAP_LINEAR);
}

static void info_callback(void *priv, const struct pl_dispatch_info *dinfo)
{
    struct pass_state *pass = priv;
    const struct pl_render_params *params = pass->params;
    if (!params->info_callback)
        return;

    pass->info.pass = dinfo;
    params->info_callback(params->info_priv, &pass->info);
    pass->info.index++;
}

static pl_tex get_fbo(struct pass_state *pass, int w, int h, pl_fmt fmt,
                      int comps, pl_debug_tag debug_tag)
{
    pl_renderer rr = pass->rr;
    if (pass->preparation) {
        prepare_fail(pass->preparation, PL_RENDERER_PREPARE_UNSUPPORTED, "unconverted FBO path");
        return NULL;
    }
    const int n = pass->info.stage;
    comps = PL_DEF(comps, 4);
    fmt = PL_DEF(fmt, pass->fbofmt[comps]);
    if (!fmt)
        return NULL;

    pl_assert(w && h);
    struct pl_tex_params params = {
        .w          = w,
        .h          = h,
        .format     = fmt,
        .sampleable = true,
        .renderable = true,
        .blit_src   = fmt->caps & PL_FMT_CAP_BLITTABLE,
        .storable   = fmt->caps & PL_FMT_CAP_STORABLE,
        .debug_tag  = debug_tag,
    };

    int best_idx = -1;
    int best_diff = 0;

    // Find the best-fitting texture out of rr->fbos
    for (int i = 0; i < rr->fbos[n].num; i++) {
        if (pass->fbos_used[i])
            continue;

        // Orthogonal distance, with penalty for format mismatches
        int diff = abs(rr->fbos[n].elem[i]->params.w - w) +
                   abs(rr->fbos[n].elem[i]->params.h - h) +
                   ((rr->fbos[n].elem[i]->params.format != fmt) ? 1000 : 0);

        if (best_idx < 0 || diff < best_diff) {
            best_idx = i;
            best_diff = diff;
        }
    }

    // No texture found at all, add a new one
    if (best_idx < 0) {
        best_idx = rr->fbos[n].num;
        PL_ARRAY_APPEND(rr, rr->fbos[n], NULL);
        pl_grow(pass->tmp, &pass->fbos_used, rr->fbos[n].num * sizeof(bool));
        pass->fbos_used[best_idx] = false;
    }

    if (!pl_tex_recreate(rr->gpu, &rr->fbos[n].elem[best_idx], &params))
        return NULL;

    pass->fbos_used[best_idx] = true;
    return rr->fbos[n].elem[best_idx];
}

// Forcibly convert an img to `tex`, dispatching where necessary
static pl_tex _img_tex(struct pass_state *pass, struct img *img, pl_debug_tag tag)
{
    if (img->tex) {
        pl_assert(!img->sh);
        return img->tex;
    }

    pl_renderer rr = pass->rr;
    if (pass->preparation) {
        prepare_fail(pass->preparation, PL_RENDERER_PREPARE_UNSUPPORTED, "unconverted image materialization");
        return NULL;
    }
    pl_tex tex = get_fbo(pass, img->w, img->h, img->fmt, img->comps, tag);
    img->fmt = NULL;

    if (!tex) {
        PL_ERR(rr, "Failed creating FBO texture! Disabling advanced rendering..");
        memset(pass->fbofmt, 0, sizeof(pass->fbofmt));
        pl_dispatch_abort(rr->dp, &img->sh);
        rr->errors |= PL_RENDER_ERR_FBO;
        return img->err_tex;
    }

    pl_assert(img->sh);
    bool ok = pl_dispatch_finish(rr->dp, pl_dispatch_params(
        .shader = &img->sh,
        .target = tex,
    ));

    const char *err_msg = img->err_msg;
    enum pl_render_error err_enum = img->err_enum;
    pl_tex err_tex = img->err_tex;
    img->err_msg = NULL;
    img->err_enum = PL_RENDER_ERR_NONE;
    img->err_tex = NULL;

    if (!ok) {
        PL_ERR(rr, "%s", PL_DEF(err_msg, "Failed dispatching intermediate pass!"));
        rr->errors |= err_enum;
        img->sh = pass_shader(pass, false);
        img->tex = err_tex;
        return img->tex;
    }

    img->tex = tex;
    return img->tex;
}

#define img_tex(pass, img) _img_tex(pass, img, PL_DEBUG_TAG)

// Materialize a logical intermediate through the selected dispatch route.
static bool img_source(struct pass_state *pass, struct img *img, struct pl_sample_src *src)
{
    if (!pass->preparation) {
        src->tex = img_tex(pass, img);
        return src->tex != NULL;
    }
    pl_renderer_preparation p = pass->preparation;
    if (img->sh) {
        const struct pl_hook_texture *tex = prepared_texture(pass, img->w, img->h,
                                                            img->fmt, img->comps);
        if (!tex) {
            pl_dispatch_abort(pass->rr->dp, &img->sh);
            return false;
        }
        if (prepared_finish(p, pass->rr->dp, pl_dispatch_params(
                .shader = &img->sh, .target = p->executing ? tex->texture : NULL,
            ), &tex->params) != PL_DISPATCH_OK)
            return false;
        img->prepared_tex = tex;
        img->fmt = NULL;
    }
    if (img->prepared_tex) {
        src->texture = &img->prepared_tex->params;
        src->sampler_type = img->prepared_tex->sampler_type;
        src->tex = p->executing ? img->prepared_tex->texture : NULL;
    } else if (img->tex) {
        src->texture = &img->tex->params;
        src->sampler_type = img->tex->sampler_type;
        src->tex = p->executing ? img->tex : NULL;
    } else {
        prepare_fail(p, PL_RENDERER_PREPARE_FAILED, "missing image transport");
        return false;
    }
    return true;
}

// Forcibly convert an img to `sh`, sampling where necessary.
static pl_shader img_sh(struct pass_state *pass, struct img *img)
{
    if (img->sh)
        return img->sh;
    struct pl_sample_src src = {0};
    if (!img_source(pass, img, &src))
        return NULL;
    img->sh = pass_shader(pass, img->unique);
    pl_shader_sample_direct(img->sh, &src);
    img->tex = NULL;
    img->prepared_tex = NULL;
    return img->sh;
}

enum sampler_type {
    SAMPLER_DIRECT,     // pick based on texture caps
    SAMPLER_NEAREST,    // direct sampling, force nearest
    SAMPLER_BICUBIC,    // fast bicubic scaling
    SAMPLER_HERMITE,    // fast hermite scaling
    SAMPLER_GAUSSIAN,   // fast gaussian scaling
    SAMPLER_COMPLEX,    // complex custom filters
    SAMPLER_OVERSAMPLE,
};

enum sampler_dir {
    SAMPLER_NOOP, // 1:1 scaling
    SAMPLER_UP,   // upscaling
    SAMPLER_DOWN, // downscaling
};

enum sampler_usage {
    SAMPLER_MAIN,
    SAMPLER_PLANE,
    SAMPLER_LOWPASS,
};

struct sampler_info {
    const struct pl_filter_config *config; // if applicable
    enum sampler_usage usage;
    enum sampler_type type;
    enum sampler_dir dir;
    enum sampler_dir dir_sep[2];
};

static struct sampler_info sample_src_info(struct pass_state *pass,
                                           const struct pl_sample_src *src,
                                           enum sampler_usage usage)
{
    const struct pl_render_params *params = pass->params;
    struct sampler_info info = { .usage = usage };
    pl_renderer rr = pass->rr;

    float rx = src->new_w / fabsf(pl_rect_w(src->rect));
    if (rx < 1.0 - 1e-6) {
        info.dir_sep[0] = SAMPLER_DOWN;
    } else if (rx > 1.0 + 1e-6) {
        info.dir_sep[0] = SAMPLER_UP;
    }

    float ry = src->new_h / fabsf(pl_rect_h(src->rect));
    if (ry < 1.0 - 1e-6) {
        info.dir_sep[1] = SAMPLER_DOWN;
    } else if (ry > 1.0 + 1e-6) {
        info.dir_sep[1] = SAMPLER_UP;
    }

    if (params->correct_subpixel_offsets) {
        if (!info.dir_sep[0] && fabsf(src->rect.x0) > 1e-6f)
            info.dir_sep[0] = SAMPLER_UP;
        if (!info.dir_sep[1] && fabsf(src->rect.y0) > 1e-6f)
            info.dir_sep[1] = SAMPLER_UP;
    }

    // We use PL_MAX so downscaling overrides upscaling when choosing scalers
    info.dir = PL_MAX(info.dir_sep[0], info.dir_sep[1]);
    switch (info.dir) {
    case SAMPLER_DOWN:
        if (usage == SAMPLER_LOWPASS) {
            info.config = &pl_filter_bicubic;
        } else if (usage == SAMPLER_PLANE && params->plane_downscaler) {
            info.config = params->plane_downscaler;
        } else {
            info.config = params->downscaler;
        }
        break;
    case SAMPLER_UP:
        if (usage == SAMPLER_PLANE && params->plane_upscaler) {
            info.config = params->plane_upscaler;
        } else {
            pl_assert(usage != SAMPLER_LOWPASS);
            info.config = params->upscaler;
        }
        break;
    case SAMPLER_NOOP:
        info.type = SAMPLER_NEAREST;
        return info;
    }

    if ((rr->errors & PL_RENDER_ERR_SAMPLING) || !info.config) {
        info.type = SAMPLER_DIRECT;
    } else if (info.config->kernel == &pl_filter_function_oversample) {
        info.type = SAMPLER_OVERSAMPLE;
    } else {
        info.type = SAMPLER_COMPLEX;

        // Try using faster replacements for GPU built-in scalers
        pl_fmt texfmt = src->tex ? src->tex->params.format :
                        src->texture ? src->texture->format : pass->fbofmt[4];
        bool can_linear = texfmt->caps & PL_FMT_CAP_LINEAR;
        bool can_fast = info.dir == SAMPLER_UP || params->skip_anti_aliasing;

        if (can_fast && !params->disable_builtin_scalers) {
            if (can_linear && pl_filter_config_eq(info.config, &pl_filter_bicubic))
                info.type = SAMPLER_BICUBIC;
            if (can_linear && pl_filter_config_eq(info.config, &pl_filter_hermite))
                info.type = SAMPLER_HERMITE;
            if (can_linear && pl_filter_config_eq(info.config, &pl_filter_gaussian))
                info.type = SAMPLER_GAUSSIAN;
            if (can_linear && pl_filter_config_eq(info.config, &pl_filter_bilinear))
                info.type = SAMPLER_DIRECT;
            if (pl_filter_config_eq(info.config, &pl_filter_nearest))
                info.type = can_linear ? SAMPLER_NEAREST : SAMPLER_DIRECT;
        }
    }

    // Disable advanced scaling without FBOs
    if (!pass->fbofmt[4] && info.type == SAMPLER_COMPLEX)
        info.type = SAMPLER_DIRECT;

    return info;
}

struct hook_context {
    struct pass_state *pass;
    enum pl_dispatch_result result;
    bool used;
};

static pl_shader hook_begin(void *priv, pl_dispatch destination, bool unique)
{
    struct hook_context *ctx = priv;
    ctx->used = true;
    pl_shader sh = ctx->pass->preparation
        ? prepared_begin(ctx->pass->preparation, destination, unique)
        : pl_dispatch_begin_ex(destination, unique);
    if (!sh)
        ctx->result = PL_DISPATCH_FAILED;
    return sh;
}

static void hook_abort(void *priv, pl_dispatch destination, pl_shader *shader)
{
    struct hook_context *ctx = priv;
    ctx->used = true;
    pl_dispatch_abort(destination, shader);
}

static enum pl_dispatch_result hook_finish(void *priv, pl_dispatch destination,
    const struct pl_dispatch_params *params, const struct pl_tex_params *target)
{
    struct hook_context *ctx = priv;
    struct pass_state *pass = ctx->pass;
    ctx->used = true;
    if (ctx->result != PL_DISPATCH_OK) {
        pl_dispatch_abort(destination, params->shader);
        return ctx->result;
    }
    return ctx->result = pass->preparation
        ? prepared_finish(pass->preparation, destination, params, target)
        : pl_dispatch_finish(destination, params) ? PL_DISPATCH_OK : PL_DISPATCH_FAILED;
}

static enum pl_dispatch_result hook_compute(void *priv, pl_dispatch destination,
    const struct pl_dispatch_compute_params *params)
{
    struct hook_context *ctx = priv;
    struct pass_state *pass = ctx->pass;
    ctx->used = true;
    if (ctx->result != PL_DISPATCH_OK) {
        pl_dispatch_abort(destination, params->shader);
        return ctx->result;
    }
    return ctx->result = pass->preparation
        ? prepared_compute(pass->preparation, destination, params)
        : pl_dispatch_compute(destination, params) ? PL_DISPATCH_OK : PL_DISPATCH_FAILED;
}

static const struct pl_hook_texture *hook_texture(void *priv, int w, int h, pl_fmt fmt)
{
    struct hook_context *ctx = priv;
    struct pass_state *pass = ctx->pass;
    ctx->used = true;
    if (ctx->result != PL_DISPATCH_OK)
        return NULL;
    struct pl_hook_texture view;
    if (pass->preparation) {
        const struct pl_hook_texture *tex = prepared_texture(pass, w, h, fmt, 4);
        if (!tex) {
            ctx->result = PL_DISPATCH_FAILED;
            return NULL;
        }
        view = *tex;
        if (!pass->preparation->executing)
            view.texture = NULL;
    } else {
        pl_tex tex = get_fbo(pass, w, h, fmt, 4, PL_DEBUG_TAG);
        if (!tex) {
            ctx->result = PL_DISPATCH_FAILED;
            return NULL;
        }
        view = (struct pl_hook_texture) {
            .texture = tex, .params = tex->params, .sampler_type = tex->sampler_type,
        };
    }
    return pl_memdup(pass->tmp, &view, sizeof(view));
}

static void dispatch_sampler(struct pass_state *pass, pl_shader sh,
                             struct sampler *sampler, enum sampler_usage usage,
                             const struct pl_tex_params *target_tex, const struct pl_sample_src *src,
                             enum pl_sampler_target target)
{
    const struct pl_render_params *params = pass->params;
    if (!sampler)
        goto fallback;

    pl_renderer rr = pass->rr;
    struct sampler_info info = sample_src_info(pass, src, usage);
    pl_shader_obj *lut = NULL;
    switch (info.dir) {
    case SAMPLER_NOOP:
        goto fallback;
    case SAMPLER_DOWN:
        lut = &sampler->downscaler_state;
        break;
    case SAMPLER_UP:
        lut = &sampler->upscaler_state;
        break;
    }

    if (info.type == SAMPLER_DIRECT)
        goto fallback;

    pl_assert(lut);
    struct pl_sample_filter_params fparams = {
        .filter      = *info.config,
        .antiring    = params->antiringing_strength,
        .no_widening = params->skip_anti_aliasing && usage != SAMPLER_LOWPASS,
        .lut         = lut,
    };

    if (target_tex) {
        fparams.no_compute = !target_tex->storable;
    } else {
        fparams.no_compute = !pass->fbofmt[4] ||
                             !(pass->fbofmt[4]->caps & PL_FMT_CAP_STORABLE);
    }

    const struct pl_sampler_override *override = params->sampler_override;
    if (override && override->sample &&
        target != PL_SAMPLER_NONE &&
        info.dir == SAMPLER_UP)
    {
        struct hook_context ctx = {.pass = pass, .result = PL_DISPATCH_OK};
        const struct pl_hook_context api = {
            .gpu = rr->gpu, .dispatch = rr->dp, .priv = &ctx, .begin = hook_begin,
            .abort = hook_abort, .finish = hook_finish,
            .compute = hook_compute, .get_tex = hook_texture,
        };
        enum pl_dispatch_result result = override->sample(override->priv, sh, target, src, &fparams, &api);
        if (ctx.result != PL_DISPATCH_OK)
            result = ctx.result;
        if (result == PL_DISPATCH_UNSUPPORTED && ctx.used)
            result = PL_DISPATCH_INVALID;
        if (result == PL_DISPATCH_OK)
            return;
        if (result != PL_DISPATCH_UNSUPPORTED) {
            PL_ERR(rr, "Custom sampler failed");
            sh->failed = true;
            if (pass->preparation)
                prepare_fail(pass->preparation, PL_RENDERER_PREPARE_FAILED,
                             "custom sampler failed");
            return;
        }
    }

    switch (info.type) {
    case SAMPLER_DIRECT:
        goto fallback;
    case SAMPLER_NEAREST:
        pl_shader_sample_nearest(sh, src);
        return;
    case SAMPLER_OVERSAMPLE:
        pl_shader_sample_oversample(sh, src, info.config->kernel->params[0]);
        return;
    case SAMPLER_BICUBIC:
        pl_shader_sample_bicubic(sh, src);
        return;
    case SAMPLER_HERMITE:
        pl_shader_sample_hermite(sh, src);
        return;
    case SAMPLER_GAUSSIAN:
        pl_shader_sample_gaussian(sh, src);
        return;
    case SAMPLER_COMPLEX:
        break; // continue below
    }

    bool ok;
    if (info.config->polar) {
        // Polar samplers are always a single function call
        ok = pl_shader_sample_polar(sh, src, &fparams);
    } else if (info.dir_sep[0] && info.dir_sep[1]) {
        // Scaling is needed in both directions
        struct pl_sample_src src1 = *src, src2 = *src;
        src1.new_w = src->tex ? src->tex->params.w : src->texture->w;
        src1.rect.x0 = 0;
        src1.rect.x1 = src1.new_w;;
        src2.rect.y0 = 0;
        src2.rect.y1 = src1.new_h;

        pl_shader tsh = pass_shader(pass, false);
        ok = pl_shader_sample_ortho2(tsh, &src1, &fparams);
        if (!ok) {
            pl_dispatch_abort(rr->dp, &tsh);
            goto done;
        }

        struct img img = {
            .sh = tsh,
            .w  = src1.new_w,
            .h  = src1.new_h,
            .comps = src->components,
        };

        ok = img_source(pass, &img, &src2);
        src2.scale = 1.0;
        ok = ok && pl_shader_sample_ortho2(sh, &src2, &fparams);
    } else {
        // Scaling is needed only in one direction
        ok = pl_shader_sample_ortho2(sh, src, &fparams);
    }

done:
    if (!ok) {
        if (pass->preparation) {
            prepare_fail(pass->preparation, PL_RENDERER_PREPARE_FAILED, "required scaler failed");
            return;
        }
        PL_ERR(rr, "Failed dispatching scaler.. disabling");
        rr->errors |= PL_RENDER_ERR_SAMPLING;
        goto fallback;
    }

    return;

fallback:
    // If all else fails, fall back to auto sampling
    pl_shader_sample_direct(sh, src);
}

// also clamps to the range implied by `repr`, for non-float formats
static void swizzle_color(pl_shader sh, int comps, const int comp_map[4],
                          bool force_alpha, const struct pl_color_repr *repr,
                          pl_fmt fmt)
{
    ident_t orig = sh_fresh(sh, "orig_color");
    GLSL("vec4 "$" = color;                 \n"
         "color = vec4(0.0, 0.0, 0.0, 1.0); \n", orig);

    // Floating point formats have no representable range to clamp to, and
    // legitimately carry values outside of [0, 1] (e.g. scRGB, linear XYZ)
    const bool clamp = fmt->type != PL_FMT_FLOAT;
    float min[4], max[4];
    pl_color_repr_limits(repr, min, max);

    static const int def_map[4] = {0, 1, 2, 3};
    comp_map = PL_DEF(comp_map, def_map);

    for (int c = 0; c < comps; c++) {
        const int idx = comp_map[c];
        if (idx < 0)
            continue;
        if (clamp) {
            GLSL("color[%d] = clamp("$"[%d], "$", "$"); \n",
                 c, orig, idx, SH_FLOAT(min[idx]), SH_FLOAT(max[idx]));
        } else {
            GLSL("color[%d] = "$"[%d]; \n", c, orig, idx);
        }
    }

    if (force_alpha)
        GLSL("color.a = clamp("$".a, 0.0, 1.0); \n", orig);
}

// `scale` adapts from `pass->dst_rect` to the plane being rendered to
static void draw_overlays(struct pass_state *pass, pl_tex fbo,
                          const struct pl_tex_params *fbo_params,
                          int comps, const int comp_map[4],
                          const struct pl_overlay *overlays, int num,
                          struct pl_color_space color,
                          const struct pl_color_repr repr, bool output_target,
                          const pl_transform2x2 *output_shift)
{
    pl_renderer rr = pass->rr;
    if (fbo)
        fbo_params = &fbo->params;
    if (num <= 0 || (rr->errors & PL_RENDER_ERR_OVERLAY))
        return;

    enum pl_fmt_caps caps = fbo_params->format->caps;
    if (!(rr->errors & PL_RENDER_ERR_BLENDING) &&
        !(caps & PL_FMT_CAP_BLENDABLE))
    {
        PL_WARN(rr, "Trying to draw an overlay to a non-blendable target. "
                "Alpha blending is disabled, results may be incorrect!");
        rr->errors |= PL_RENDER_ERR_BLENDING;
    }

    const struct pl_frame *image = pass->src_ref >= 0 ? &pass->image : NULL;
    pl_transform2x2 src_to_dst;
    if (image) {
        float rx = pl_rect_w(pass->dst_rect) / pl_rect_w(image->crop);
        float ry = pl_rect_h(pass->dst_rect) / pl_rect_h(image->crop);
        src_to_dst = (pl_transform2x2) {
            .mat.m = {{ rx, 0 }, { 0, ry }},
            .c = {
                pass->dst_rect.x0 - rx * image->crop.x0,
                pass->dst_rect.y0 - ry * image->crop.y0,
            },
        };

        if (pass->rotation % PL_ROTATION_180 == PL_ROTATION_90) {
            PL_SWAP(src_to_dst.c[0], src_to_dst.c[1]);
            src_to_dst.mat = (pl_matrix2x2) {{{ 0, ry }, { rx, 0 }}};
        }
    }

    const struct pl_frame *target = &pass->target;
    pl_rect2df dst_crop = target->crop;
    pl_rect2df_rotate(&dst_crop, -pass->rotation);
    pl_rect2df_normalize(&dst_crop);

    for (int n = 0; n < num; n++) {
        struct pl_overlay ol = overlays[n];
        // A prepared pass graph must not depend on whether an overlay has
        // geometry, so an empty overlay still takes its pass slot.
        if (!ol.num_parts && !pass->preparation)
            continue;

        if (!ol.coords) {
            ol.coords = overlays == target->overlays
                            ? PL_OVERLAY_COORDS_DST_FRAME
                            : PL_OVERLAY_COORDS_SRC_FRAME;
        }

        pl_transform2x2 tf = pl_transform2x2_identity;
        switch (ol.coords) {
            case PL_OVERLAY_COORDS_SRC_CROP:
                if (!image)
                    continue;
                tf.c[0] = image->crop.x0;
                tf.c[1] = image->crop.y0;
                // fall through
            case PL_OVERLAY_COORDS_SRC_FRAME:
                if (!image)
                    continue;
                pl_transform2x2_rmul(&src_to_dst, &tf);
                break;
            case PL_OVERLAY_COORDS_DST_CROP:
                tf.c[0] = dst_crop.x0;
                tf.c[1] = dst_crop.y0;
                break;
            case PL_OVERLAY_COORDS_DST_FRAME:
                break;
            case PL_OVERLAY_COORDS_AUTO:
            case PL_OVERLAY_COORDS_COUNT:
                pl_unreachable();
        }

        if (output_shift)
            pl_transform2x2_rmul(output_shift, &tf);

        // Construct vertex/index buffers
        rr->osd_vertices.num = 0;
        rr->osd_indices.num = 0;
        for (int i = 0; i < ol.num_parts; i++) {
            const struct pl_overlay_part *part = &ol.parts[i];

#define EMIT_VERT(x, y)                                                         \
            do {                                                                \
                float pos[2] = { part->dst.x, part->dst.y };                    \
                pl_transform2x2_apply(&tf, pos);                                \
                PL_ARRAY_APPEND(rr, rr->osd_vertices, (struct osd_vertex) {     \
                    .pos = {                                                    \
                        2.0 * (pos[0] / fbo_params->w) - 1.0,                   \
                        2.0 * (pos[1] / fbo_params->h) - 1.0,                   \
                    },                                                          \
                    .coord = {                                                  \
                        part->src.x / ol.tex->params.w,                         \
                        part->src.y / ol.tex->params.h,                         \
                    },                                                          \
                    .color = {                                                  \
                        part->color[0], part->color[1],                         \
                        part->color[2], part->color[3],                         \
                    },                                                          \
                });                                                             \
            } while (0)

            int idx_base = rr->osd_vertices.num;
            EMIT_VERT(x0, y0); // idx 0: top left
            EMIT_VERT(x1, y0); // idx 1: top right
            EMIT_VERT(x0, y1); // idx 2: bottom left
            EMIT_VERT(x1, y1); // idx 3: bottom right
            PL_ARRAY_APPEND(rr, rr->osd_indices, idx_base + 0);
            PL_ARRAY_APPEND(rr, rr->osd_indices, idx_base + 1);
            PL_ARRAY_APPEND(rr, rr->osd_indices, idx_base + 2);
            PL_ARRAY_APPEND(rr, rr->osd_indices, idx_base + 2);
            PL_ARRAY_APPEND(rr, rr->osd_indices, idx_base + 1);
            PL_ARRAY_APPEND(rr, rr->osd_indices, idx_base + 3);
        }

        // Draw parts
        pl_shader sh = pass_shader(pass, false);
        ident_t tex = sh_desc(sh, (struct pl_shader_desc) {
            .desc = {
                .name = "osd_tex",
                .type = PL_DESC_SAMPLED_TEX,
            },
            .binding = {
                .object = ol.tex,
                .sample_mode = (ol.tex->params.format->caps & PL_FMT_CAP_LINEAR)
                    ? PL_TEX_SAMPLE_LINEAR
                    : PL_TEX_SAMPLE_NEAREST,
            },
        });

        sh_describe(sh, "overlay");
        GLSL("// overlay \n");

        switch (ol.mode) {
        case PL_OVERLAY_NORMAL:
            GLSL("vec4 color = textureLod("$", coord, 0.0); \n", tex);
            break;
        case PL_OVERLAY_MONOCHROME:
            GLSL("vec4 color = osd_color; \n");
            break;
        case PL_OVERLAY_MODE_COUNT:
            pl_unreachable();
        };

        static const struct pl_color_map_params osd_params = {
            PL_COLOR_MAP_DEFAULTS
            .tone_mapping_function = &pl_tone_map_linear,
            .gamut_mapping         = &pl_gamut_map_saturation,
        };

        sh->output = PL_SHADER_SIG_COLOR;
        pl_shader_decode_color_ex(sh, pl_color_decode_args( .repr = &ol.repr ));
        if (output_target && target->icc)
            color.transfer = PL_COLOR_TRC_LINEAR;
        // Copy overlay color to infer it only if matching with the target video
        struct pl_color_space ol_color = ol.color;
        struct pl_color_space target_color = pass->target.color;
        pl_color_space_infer_map(&ol_color, &target_color);
        if (image && pl_color_space_equal(&ol_color, &image->color)) {
            const struct pl_color_map_params *cmp = pass->params->color_map_params;
            pl_shader_color_map_ex(sh, cmp, pl_color_map_args(
                .src   = ol_color,
                .dst   = color,
                .state = &rr->tone_map_state,
            ));
        } else {
            pl_shader_color_map_ex(sh, &osd_params, pl_color_map_args(ol.color, color));
        }
        if (output_target && target->icc)
            pl_icc_encode(sh, target->icc, &rr->icc_state[ICC_TARGET]);

        bool premul = repr.alpha == PL_ALPHA_PREMULTIPLIED;
        pl_shader_encode_color(sh, &repr);
        if (ol.mode == PL_OVERLAY_MONOCHROME) {
            GLSL("color.%s *= textureLod("$", coord, 0.0).r; \n",
                 premul ? "rgba" : "a", tex);
        }

        swizzle_color(sh, comps, comp_map, true, &repr, fbo_params->format);

        struct pl_blend_params blend_params = {
            .src_rgb = premul ? PL_BLEND_ONE : PL_BLEND_SRC_ALPHA,
            .src_alpha = PL_BLEND_ONE,
            .dst_rgb = PL_BLEND_ONE_MINUS_SRC_ALPHA,
            .dst_alpha = PL_BLEND_ONE_MINUS_SRC_ALPHA,
        };

        struct pl_dispatch_vertex_params vertex = {
            .shader = &sh,
            .target = fbo,
            .blend_params = (rr->errors & PL_RENDER_ERR_BLENDING)
                            ? NULL : &blend_params,
            .vertex_stride = sizeof(struct osd_vertex),
            .num_vertex_attribs = ol.mode == PL_OVERLAY_NORMAL ? 2 : 3,
            .vertex_attribs = rr->osd_attribs,
            .vertex_position_idx = 0,
            .vertex_coords = PL_COORDS_NORMALIZED,
            .vertex_type = PL_PRIM_TRIANGLE_LIST,
            .vertex_count = rr->osd_indices.num,
            .vertex_data = rr->osd_vertices.elem,
            .index_data = rr->osd_indices.elem,
            .index_fmt = PL_INDEX_UINT32,
        };
        bool ok = pass->preparation
            ? (ol.num_parts
                   ? prepared_dispatch(pass->preparation, rr->dp, NULL, NULL, fbo_params, &vertex)
                   : prepared_vertex_nodraw(pass->preparation, rr->dp, fbo_params, &vertex))
                 == PL_DISPATCH_OK
            : pl_dispatch_vertex(rr->dp, &vertex);

        if (!ok) {
            PL_ERR(rr, "Failed rendering overlays!");
            rr->errors |= PL_RENDER_ERR_OVERLAY;
            return;
        }
    }
}

static void draw_cached_overlays(struct pass_state *pass, pl_tex tex,
                                 const struct pl_tex_params *texture)
{
    float sx = texture->w / pl_rect_w(pass->dst_rect),
          sy = texture->h / pl_rect_h(pass->dst_rect);

    pl_transform2x2 shift = {
        .mat.m = {{ sx, 0, }, { 0, sy, }},
        .c = {
            -sx * pass->dst_rect.x0,
            -sy * pass->dst_rect.y0
        },
    };

    if (pass->rotation % PL_ROTATION_180 == PL_ROTATION_90) {
        PL_SWAP(shift.mat.m[0][0], shift.mat.m[0][1]);
        PL_SWAP(shift.mat.m[1][0], shift.mat.m[1][1]);
    }

    draw_overlays(pass, tex, texture, pass->img.comps, NULL,
          pass->image.overlays,
          pass->image.num_overlays,
          pass->img.color,
          pass->img.repr, !linear_mixer_input(pass->params),
          &shift);

}

static pl_tex get_hook_tex(void *priv, int width, int height)
{
    struct pass_state *pass = priv;

    return get_fbo(pass, width, height, NULL, 4, PL_DEBUG_TAG);
}

static bool pass_hook_prepared(struct pass_state *pass, struct img *img,
    enum pl_hook_stage stage, const struct pl_hook *const *hooks, int count,
    const struct pl_color_map_args *color_map)
{
    pl_renderer_preparation p = pass->preparation;
    bool applied = false;
    for (int i = 0; i < count && p->result == PL_RENDERER_PREPARE_OK; i++) {
        const struct pl_hook *hook = hooks[i];
        if (!(hook->stages & stage))
            continue;
        if (!hook->describe || !hook->execute_prepared) {
            prepare_fail(p, PL_RENDERER_PREPARE_UNSUPPORTED, "hook lacks explicit preparation callbacks");
            break;
        }
        struct pl_color_map_args mapping = color_map ? *color_map : (struct pl_color_map_args) {0};
        if (!p->executing)
            mapping.state = NULL;
        struct hook_context ctx = {.pass = pass, .result = PL_DISPATCH_OK};
        const struct pl_hook_context context = {
            .gpu = pass->rr->gpu, .dispatch = pass->rr->dp, .priv = &ctx,
            .begin = hook_begin, .abort = hook_abort, .finish = hook_finish,
            .compute = hook_compute, .get_tex = hook_texture,
        };
        struct pl_hook_prepare_params hp = {
            .gpu = pass->rr->gpu, .dispatch = pass->rr->dp, .context = &context,
            .state = prepared_hook_state(p, hook),
            .stage = stage,
            .rect = img->rect, .repr = img->repr, .color = img->color,
            .orig_repr = &pass->image.repr, .orig_color = &pass->image.color,
            .components = img->comps, .width = img->w, .height = img->h,
            .src_rect = pass->ref_rect, .dst_rect = pass->dst_rect,
            .color_map = color_map ? &mapping : NULL,
            .color_map_params = color_map ? pass->params->color_map_params : NULL,
        };
        if (color_map && color_map->input->working_space == PL_COLOR_WORKING_NATIVE) {
            hp.repr = color_map->input->repr;
            hp.color = color_map->input->color;
        }
        if (hook->prepared_state_size && !hp.state)
            break;
        if (hook->input == PL_HOOK_SIG_TEX) {
            struct pl_sample_src src = {0};
            if (!img_source(pass, img, &src))
                break;
            hp.tex = (struct pl_hook_texture) {
                .texture = src.tex,
                .params = src.tex ? src.tex->params : *src.texture,
                .sampler_type = src.tex ? src.tex->sampler_type : src.sampler_type,
            };
            hp.tex.params.initial_data = NULL;
        } else if (hook->input == PL_HOOK_SIG_COLOR) {
            hp.sh = img_sh(pass, img);
            if (!hp.sh)
                break;
        } else if (hook->input != PL_HOOK_SIG_NONE) {
            prepare_fail(p, PL_RENDERER_PREPARE_INVALID, "invalid hook input signature");
            break;
        }
        struct pl_hook_prepare_result res = p->executing
            ? hook->execute_prepared(hook->priv, &hp) : hook->describe(hook->priv, &hp);
        if (ctx.result != PL_DISPATCH_OK)
            res.status = ctx.result;
        if (res.status != PL_DISPATCH_OK) {
            prepare_fail(p, res.status == PL_DISPATCH_NOT_READY ? PL_RENDERER_PREPARE_NOT_READY :
                            res.status == PL_DISPATCH_UNSUPPORTED ? PL_RENDERER_PREPARE_UNSUPPORTED
                                                                 : PL_RENDERER_PREPARE_FAILED,
                         "explicit hook callback failed");
            break;
        }
        if (color_map && res.output == PL_HOOK_SIG_NONE) {
            prepare_fail(p, PL_RENDERER_PREPARE_INVALID, "color hook must return color or texture");
            break;
        }
        if (res.output == PL_HOOK_SIG_NONE) {
            applied = true;
            continue;
        }
        int w, h;
        if (res.output == PL_HOOK_SIG_TEX) {
            if (!res.tex.params.format || (p->executing && !res.tex.texture)) {
                prepare_fail(p, PL_RENDERER_PREPARE_INVALID, "hook returned invalid texture transport");
                break;
            }
            w = res.tex.params.w;
            h = res.tex.params.h;
        } else if (res.output == PL_HOOK_SIG_COLOR && res.sh) {
            w = PL_DEF(res.sh->output_w, img->w);
            h = PL_DEF(res.sh->output_h, img->h);
        } else {
            prepare_fail(p, PL_RENDERER_PREPARE_INVALID, "hook returned invalid output signature");
            break;
        }
        if (w <= 0 || h <= 0 || (!pl_hook_stage_resizable(stage) &&
            (w != img->w || h != img->h || !pl_rect2d_eq(res.rect, img->rect)))) {
            prepare_fail(p, PL_RENDERER_PREPARE_INVALID, "hook output dimensions are incompatible");
            break;
        }
        bool unique = img->unique;
        *img = (struct img) {
            .w = w, .h = h, .repr = res.repr, .color = res.color,
            .comps = res.components, .rect = res.rect, .unique = unique,
        };
        if (res.output == PL_HOOK_SIG_COLOR) {
            img->sh = res.sh;
        } else {
            struct pl_hook_texture *view = pl_memdup(pass->tmp, &res.tex, sizeof(res.tex));
            view->params.initial_data = NULL;
            if (!p->executing)
                view->texture = NULL;
            img->prepared_tex = view;
        }
        applied = true;
    }
    return applied;
}

// Returns if any hook was applied (even if there were errors)
static bool pass_hook_list(struct pass_state *pass, struct img *img,
                           enum pl_hook_stage stage,
                           const struct pl_hook *const *hooks, int num_hooks,
                           const struct pl_color_map_args *color_map)
{
    const struct pl_render_params *params = pass->params;
    pl_renderer rr = pass->rr;
    if (!pass->fbofmt[4] || !stage)
        return false;
    if (pass->preparation)
        return pass_hook_prepared(pass, img, stage, hooks, num_hooks, color_map);

    bool ret = false;

    for (int n = 0; n < num_hooks; n++) {
        const struct pl_hook *hook = hooks[n];
        if (!(hook->stages & stage))
            continue;

        // Hopefully the list of disabled hooks is small, search linearly.
        for (int i = 0; i < rr->disabled_hooks.num; i++) {
            if (rr->disabled_hooks.elem[i] != hook->signature)
                continue;
            PL_TRACE(rr, "Skipping hook %d (0x%"PRIx64") stage 0x%x",
                     n, hook->signature, stage);
            goto hook_skip;
        }

        PL_TRACE(rr, "Dispatching hook %d (0x%"PRIx64") stage 0x%x",
                 n, hook->signature, stage);
        struct pl_hook_params hparams = {
            .gpu = rr->gpu,
            .dispatch = rr->dp,
            .get_tex = get_hook_tex,
            .priv = pass,
            .stage = stage,
            .rect = img->rect,
            .repr = img->repr,
            .color = img->color,
            .orig_repr = &pass->image.repr,
            .orig_color = &pass->image.color,
            .components = img->comps,
            .src_rect = pass->ref_rect,
            .dst_rect = pass->dst_rect,
            .color_map = color_map,
            .color_map_params = color_map ? params->color_map_params : NULL,
        };
        if (color_map && color_map->input->working_space == PL_COLOR_WORKING_NATIVE) {
            hparams.repr = color_map->input->repr;
            hparams.color = color_map->input->color;
        }

        // TODO: Add some sort of `test` API function to the hooks that allows
        // us to skip having to touch the `img` state at all for no-ops

        switch (hook->input) {
        case PL_HOOK_SIG_NONE:
            break;

        case PL_HOOK_SIG_TEX: {
            hparams.tex = img_tex(pass, img);
            if (!hparams.tex) {
                PL_ERR(rr, "Failed dispatching shader prior to hook!");
                goto hook_error;
            }
            break;
        }

        case PL_HOOK_SIG_COLOR:
            hparams.sh = img_sh(pass, img);
            if (!hparams.sh)
                goto hook_error;
            break;

        case PL_HOOK_SIG_COUNT:
            pl_unreachable();
        }

        struct pl_hook_res res = hook->hook(hook->priv, &hparams);
        if (res.failed) {
            PL_ERR(rr, "Failed executing hook, disabling");
            goto hook_error;
        }

        if (color_map && res.output == PL_HOOK_SIG_NONE) {
            PL_ERR(rr, "Color hook must return color or texture");
            goto hook_error;
        }
        bool resizable = pl_hook_stage_resizable(stage);
        switch (res.output) {
        case PL_HOOK_SIG_NONE:
            break;

        case PL_HOOK_SIG_TEX:
            if (!resizable) {
                if (res.tex->params.w != img->w ||
                    res.tex->params.h != img->h ||
                    !pl_rect2d_eq(res.rect, img->rect))
                {
                    PL_ERR(rr, "User hook tried resizing non-resizable stage!");
                    goto hook_error;
                }
            }

            *img = (struct img) {
                .tex    = res.tex,
                .repr   = res.repr,
                .color  = res.color,
                .comps  = res.components,
                .rect   = res.rect,
                .w      = res.tex->params.w,
                .h      = res.tex->params.h,
                .unique = img->unique,
            };
            break;

        case PL_HOOK_SIG_COLOR:
            if (!resizable) {
                if ((res.sh->output_w && res.sh->output_w != img->w) ||
                    (res.sh->output_h && res.sh->output_h != img->h) ||
                    !pl_rect2d_eq(res.rect, img->rect))
                {
                    PL_ERR(rr, "User hook tried resizing non-resizable stage!");
                    goto hook_error;
                }
            }

            *img = (struct img) {
                .sh       = res.sh,
                .repr     = res.repr,
                .color    = res.color,
                .comps    = res.components,
                .rect     = res.rect,
                .w        = PL_DEF(res.sh->output_w, img->w),
                .h        = PL_DEF(res.sh->output_h, img->h),
                .unique   = img->unique,
                .err_enum = PL_RENDER_ERR_HOOKS,
                .err_msg  = "Failed applying user hook",
                .err_tex  = hparams.tex, // if any
            };
            break;

        case PL_HOOK_SIG_COUNT:
            pl_unreachable();
        }

        // a hook was performed successfully
        ret = true;

hook_skip:
        continue;
hook_error:
        PL_ARRAY_APPEND(rr, rr->disabled_hooks, hook->signature);
        rr->errors |= PL_RENDER_ERR_HOOKS;
    }

    // Make sure the state remains as valid as possible, even if the resulting
    // shaders might end up nonsensical, to prevent segfaults
    if (!img->tex && !img->sh)
        img->sh = pass_shader(pass, false);
    return ret;
}

// Diagnostic copies follow normal stage hooks, using the same prepared
// dispatch route. Materialization changes only an explicitly requested graph.
static void capture_stage(struct pass_state *pass, struct img *img,
                          enum pl_hook_stage stage)
{
    pl_renderer_preparation p = pass->preparation;
    if (!p || !(p->capture_stages & stage) ||
        p->result != PL_RENDERER_PREPARE_OK)
        return;
    pl_fmt fmt = pl_find_fmt(pass->rr->gpu, PL_FMT_FLOAT, 4, 32, 32,
        PL_FMT_CAP_RENDERABLE | PL_FMT_CAP_SAMPLEABLE | PL_FMT_CAP_HOST_READABLE);
    if (!fmt) {
        prepare_fail(p, PL_RENDERER_PREPARE_UNSUPPORTED, "stage capture requires readable RGBA float");
        return;
    }
    // Shader intermediates are float32 computations. Do not insert an extra
    // float16 rounding step into playback merely to observe one stage.
    if (img->sh)
        img->fmt = fmt;
    struct pl_sample_src src = {0};
    if (!img_source(pass, img, &src))
        return;
    const struct pl_hook_texture *tex = prepared_texture(pass, img->w, img->h, fmt, 4);
    if (!tex)
        return;
    // Description owns this entry; submission later creates the actual image.
    if (!p->checking && !p->executing)
        ((struct pl_hook_texture *) tex)->params.host_readable = true;
    pl_shader sh = pass_shader(pass, false);
    if (!pl_shader_sample_direct(sh, &src)) {
        pl_dispatch_abort(pass->rr->dp, &sh);
        prepare_fail(p, PL_RENDERER_PREPARE_FAILED, "stage capture sampling failed");
        return;
    }
    if (prepared_finish(p, pass->rr->dp, pl_dispatch_params(
            .shader = &sh, .target = p->executing ? tex->texture : NULL),
            &tex->params) != PL_DISPATCH_OK)
        return;
    struct pl_renderer_capture capture = {
        .stage = stage, .texture = p->executing ? tex->texture : NULL,
        .repr = img->repr, .color = img->color,
        .rect = img->rect, .components = img->comps,
    };
    if (!p->checking && !p->executing) {
        PL_ARRAY_APPEND(p, p->captures, ((struct prepared_capture) {tex, capture}));
    } else {
        for (int i = 0; i < p->captures.num; i++) {
            if (p->captures.elem[i].texture == tex) {
                if (p->executing)
                    p->captures.elem[i].image = capture;
                return;
            }
        }
        prepare_fail(p, PL_RENDERER_PREPARE_NOT_READY, "stage capture graph changed");
    }
}

static bool pass_hook(struct pass_state *pass, struct img *img,
                      enum pl_hook_stage stage)
{
    bool applied = pass_hook_list(pass, img, stage, pass->params->hooks,
                                 pass->params->num_hooks, NULL);
    capture_stage(pass, img, stage);
    return applied;
}

static void hdr_update_peak(struct pass_state *pass)
{
    const struct pl_render_params *params = pass->params;
    pl_renderer rr = pass->rr;

    // Use pass->image than pass->img to deal with cases that input is HDR
    // content but already linearized when scaling.
    if (!params->peak_detect_params || !pl_color_space_is_hdr(&pass->image.color))
        goto cleanup;

    if (rr->errors & PL_RENDER_ERR_PEAK_DETECT)
        goto cleanup;

    if (pass->fbofmt[4] && !(pass->fbofmt[4]->caps & PL_FMT_CAP_STORABLE))
        goto cleanup;

    if (!rr->gpu->limits.max_ssbo_size)
        goto cleanup;

    float max_peak = pl_color_transfer_nominal_peak(pass->image.color.transfer) *
                     PL_COLOR_SDR_WHITE;
    if (pass->image.color.transfer == PL_COLOR_TRC_HLG)
        max_peak = pass->img.color.hdr.max_luma;
    if (max_peak <= pass->target.color.hdr.max_luma + 1e-6)
        goto cleanup; // no adaptation needed

    if (pl_hdr_metadata_contains(&pass->img.color.hdr, PL_HDR_METADATA_HDR10PLUS) &&
        pl_hdr_metadata_contains(&pass->img.color.hdr, PL_HDR_METADATA_CIE_Y))
        goto cleanup; // metadata already present

    enum pl_hdr_metadata_type metadata = PL_HDR_METADATA_ANY;
    if (params->color_map_params)
        metadata = params->color_map_params->metadata;

    if (metadata && metadata != PL_HDR_METADATA_CIE_Y)
        goto cleanup; // metadata will be unused

    const struct pl_color_map_params *cpars = params->color_map_params;
    bool uses_ootf = cpars && cpars->tone_mapping_function == &pl_tone_map_st2094_40;
    if (uses_ootf && pass->img.color.hdr.ootf.num_anchors)
        goto cleanup; // HDR10+ OOTF is being used

    if (params->lut && params->lut_type == PL_LUT_CONVERSION)
        goto cleanup; // LUT handles tone mapping

    if (!pass->fbofmt[4] && !params->peak_detect_params->allow_delayed) {
        PL_WARN(rr, "Disabling peak detection because "
                "`pl_peak_detect_params.allow_delayed` is false, but lack of "
                "FBOs forces the result to be delayed.");
        rr->errors |= PL_RENDER_ERR_PEAK_DETECT;
        goto cleanup;
    }

    bool ok = pl_shader_detect_peak(img_sh(pass, &pass->img), pass->img.color,
                                    &rr->tone_map_state, params->peak_detect_params);
    if (!ok) {
        PL_WARN(rr, "Failed creating HDR peak detection shader.. disabling");
        rr->errors |= PL_RENDER_ERR_PEAK_DETECT;
        goto cleanup;
    }

    pass->need_peak_fbo = !params->peak_detect_params->allow_delayed;
    return;

cleanup:
    // No peak detection required or supported, so clean up the state to avoid
    // confusing it with later frames where peak detection is enabled again
    pl_reset_detected_peak(rr->tone_map_state);
}

bool pl_renderer_get_hdr_metadata(pl_renderer rr,
                                  struct pl_hdr_metadata *metadata)
{
    return pl_get_detected_hdr_metadata(rr->tone_map_state, metadata);
}

struct plane_state {
    enum plane_type type;
    struct pl_plane plane;
    struct img img; // for per-plane shaders
    pl_fmt fmt; // per-plane format after merge
    float plane_w, plane_h; // logical plane dimensions
};

static const char *plane_type_names[] = {
    [PLANE_INVALID] = "invalid",
    [PLANE_ALPHA]   = "alpha",
    [PLANE_CHROMA]  = "chroma",
    [PLANE_LUMA]    = "luma",
    [PLANE_RGB]     = "rgb",
    [PLANE_XYZ]     = "xyz",
};

static void log_plane_info(pl_renderer rr, const struct plane_state *st)
{
    const struct pl_plane *plane = &st->plane;
    PL_TRACE(rr, "    Type: %s", plane_type_names[st->type]);

    switch (plane->components) {
    case 0:
        PL_TRACE(rr, "    Components: (none)");
        break;
    case 1:
        PL_TRACE(rr, "    Components: {%d}",
                 plane->component_mapping[0]);
        break;
    case 2:
        PL_TRACE(rr, "    Components: {%d %d}",
                 plane->component_mapping[0],
                 plane->component_mapping[1]);
        break;
    case 3:
        PL_TRACE(rr, "    Components: {%d %d %d}",
                 plane->component_mapping[0],
                 plane->component_mapping[1],
                 plane->component_mapping[2]);
        break;
    case 4:
        PL_TRACE(rr, "    Components: {%d %d %d %d}",
                 plane->component_mapping[0],
                 plane->component_mapping[1],
                 plane->component_mapping[2],
                 plane->component_mapping[3]);
        break;
    }

    PL_TRACE(rr, "    Rect: {%f %f} -> {%f %f}",
             st->img.rect.x0, st->img.rect.y0, st->img.rect.x1, st->img.rect.y1);

    PL_TRACE(rr, "    Bits: %d (used) / %d (sampled), shift %d",
             st->img.repr.bits.color_depth,
             st->img.repr.bits.sample_depth,
             st->img.repr.bits.bit_shift);
}

// Returns true if debanding was applied
static bool plane_deband(struct pass_state *pass, struct img *img, float neutral[3])
{
    const struct pl_render_params *params = pass->params;
    const struct pl_frame *image = &pass->image;
    pl_renderer rr = pass->rr;
    if ((rr->errors & PL_RENDER_ERR_DEBANDING) ||
        !params->deband_params || !pass->fbofmt[4])
    {
        return false;
    }

    struct pl_color_repr repr = img->repr;
    struct pl_sample_src src = {
        .components = img->comps,
        .scale = pl_color_repr_normalize(&repr),
    };
    if (!img_source(pass, img, &src))
        return false;

    // Divide the deband grain scale by the effective current colorspace nominal
    // peak, to make sure the output intensity of the grain is as independent
    // of the source as possible, even though it happens this early in the
    // process (well before any linearization / output adaptation)
    struct pl_deband_params dparams = *params->deband_params;
    dparams.grain /= image->color.hdr.max_luma / PL_COLOR_SDR_WHITE;
    memcpy(dparams.grain_neutral, neutral, sizeof(dparams.grain_neutral));

    img->tex = NULL;
    img->prepared_tex = NULL;
    img->sh = pass_shader(pass, true);
    pl_shader_deband(img->sh, &src, &dparams);
    img->err_msg = "Failed applying debanding... disabling!";
    img->err_enum = PL_RENDER_ERR_DEBANDING;
    img->err_tex = src.tex;
    img->repr = repr;
    return true;
}

// Returns true if grain was applied
static bool plane_film_grain(struct pass_state *pass, int plane_idx,
                             struct plane_state *st,
                             const struct plane_state *ref)
{
    const struct pl_frame *image = &pass->image;
    pl_renderer rr = pass->rr;
    if (rr->errors & PL_RENDER_ERR_FILM_GRAIN)
        return false;

    struct img *img = &st->img;
    struct pl_plane *plane = &st->plane;
    struct pl_color_repr repr = image->repr;
    bool is_orig_repr = pl_color_repr_equal(&st->img.repr, &image->repr);
    if (!is_orig_repr) {
        // Propagate the original color depth to the film grain algorithm, but
        // update the sample depth and effective bit shift based on the state
        // of the current texture, which is guaranteed to already be
        // normalized.
        pl_assert(st->img.repr.bits.bit_shift == 0);
        repr.bits.sample_depth = st->img.repr.bits.sample_depth;
        repr.bits.bit_shift = repr.bits.sample_depth - repr.bits.color_depth;
    }

    struct pl_film_grain_params grain_params = {
        .data = image->film_grain,
        .luma_tex = ref->plane.texture,
        .repr = &repr,
        .components = plane->components,
    };

    switch (image->film_grain.type) {
    case PL_FILM_GRAIN_NONE: return false;
    case PL_FILM_GRAIN_H274: break;
    case PL_FILM_GRAIN_AV1:
        grain_params.luma_tex = ref->plane.texture;
        for (int c = 0; c < ref->plane.components; c++) {
            if (ref->plane.component_mapping[c] == PL_CHANNEL_Y)
                grain_params.luma_comp = c;
        }
        break;
    default: pl_unreachable();
    }

    for (int c = 0; c < plane->components; c++)
        grain_params.component_mapping[c] = plane->component_mapping[c];

    if (!pl_needs_film_grain(&grain_params))
        return false;

    if (!pass->fbofmt[plane->components]) {
        PL_ERR(rr, "Film grain required but no renderable format available.. "
              "disabling!");
        rr->errors |= PL_RENDER_ERR_FILM_GRAIN;
        return false;
    }

    struct pl_sample_src src = {0};
    if (!img_source(pass, img, &src))
        return false;
    grain_params.tex = src.tex;
    grain_params.texture = src.texture;

    img->sh = pass_shader(pass, true);
    if (!pl_shader_film_grain(img->sh, &rr->grain_state[plane_idx], &grain_params)) {
        pl_dispatch_abort(rr->dp, &img->sh);
        rr->errors |= PL_RENDER_ERR_FILM_GRAIN;
        return false;
    }

    img->tex = NULL;
    img->prepared_tex = NULL;
    img->err_msg = "Failed applying film grain.. disabling!";
    img->err_enum = PL_RENDER_ERR_FILM_GRAIN;
    img->err_tex = grain_params.tex;
    if (is_orig_repr)
        img->repr = repr;
    return true;
}

static const enum pl_hook_stage plane_hook_stages[] = {
    [PLANE_ALPHA]   = PL_HOOK_ALPHA_INPUT,
    [PLANE_CHROMA]  = PL_HOOK_CHROMA_INPUT,
    [PLANE_LUMA]    = PL_HOOK_LUMA_INPUT,
    [PLANE_RGB]     = PL_HOOK_RGB_INPUT,
    [PLANE_XYZ]     = PL_HOOK_XYZ_INPUT,
};

static const enum pl_hook_stage plane_scaled_hook_stages[] = {
    [PLANE_ALPHA]   = PL_HOOK_ALPHA_SCALED,
    [PLANE_CHROMA]  = PL_HOOK_CHROMA_SCALED,
    [PLANE_LUMA]    = 0, // never hooked
    [PLANE_RGB]     = 0,
    [PLANE_XYZ]     = 0,
};

static enum pl_lut_type guess_frame_lut_type(const struct pl_frame *frame,
                                             bool reversed)
{
    if (!frame->lut)
        return PL_LUT_UNKNOWN;
    if (frame->lut_type)
        return frame->lut_type;

    enum pl_color_system sys_in = frame->lut->repr_in.sys;
    enum pl_color_system sys_out = frame->lut->repr_out.sys;
    if (reversed)
        PL_SWAP(sys_in, sys_out);

    if (sys_in == PL_COLOR_SYSTEM_RGB && sys_out == sys_in)
        return PL_LUT_NORMALIZED;

    if (sys_in == frame->repr.sys && sys_out == PL_COLOR_SYSTEM_RGB)
        return PL_LUT_CONVERSION;

    // Unknown, just fall back to the default
    return PL_LUT_NATIVE;
}

static pl_fmt merge_fmt(struct pass_state *pass, const struct img *a,
                        const struct img *b)
{
    pl_renderer rr = pass->rr;
    pl_fmt fmta = a->tex ? a->tex->params.format : PL_DEF(a->fmt, pass->fbofmt[a->comps]);
    pl_fmt fmtb = b->tex ? b->tex->params.format : PL_DEF(b->fmt, pass->fbofmt[b->comps]);
    pl_assert(fmta && fmtb);
    if (fmta->type != fmtb->type)
        return NULL;

    int num_comps = PL_MIN(4, a->comps + b->comps);
    int min_depth = PL_MAX(a->repr.bits.sample_depth, b->repr.bits.sample_depth);

    // Only return formats that support all relevant caps of both formats
    const enum pl_fmt_caps mask = PL_FMT_CAP_SAMPLEABLE | PL_FMT_CAP_LINEAR;
    enum pl_fmt_caps req_caps = (fmta->caps & mask) | (fmtb->caps & mask);
    enum pl_fmt_type req_type = fmta->type;

    // If we have integer formats on input, convert now to FBO format.
    if (req_type == PL_FMT_UINT)
        return pass->fbofmt[num_comps];

    return pl_find_fmt(rr->gpu, req_type, num_comps, min_depth, 0, req_caps);
}

// Applies a series of rough heuristics to figure out whether we expect any
// performance gains from plane merging. This is basically a series of checks
// for operations that we *know* benefit from merged planes
static bool want_merge(struct pass_state *pass,
                       const struct plane_state *st,
                       const struct plane_state *ref)
{
    const struct pl_render_params *params = pass->params;
    const pl_renderer rr = pass->rr;
    if (!pass->fbofmt[4])
        return false;

    // Debanding
    if (!(rr->errors & PL_RENDER_ERR_DEBANDING) && params->deband_params)
        return true;

    // Other plane hooks, which are generally nontrivial
    enum pl_hook_stage stage = plane_hook_stages[st->type];
    for (int i = 0; i < params->num_hooks; i++) {
        if (params->hooks[i]->stages & stage)
            return true;
    }

    // Non-trivial scaling
    struct pl_sample_src src = {
        .new_w = ref->img.w,
        .new_h = ref->img.h,
        .rect = {
            .x1 = st->img.w,
            .y1 = st->img.h,
        },
    };

    struct sampler_info info = sample_src_info(pass, &src, SAMPLER_PLANE);
    if (info.type == SAMPLER_COMPLEX)
        return true;

    // Film grain synthesis, can be merged for compatible channels, saving on
    // redundant sampling of the grain/offset textures
    struct pl_film_grain_params grain_params = {
        .data = pass->image.film_grain,
        .repr = (struct pl_color_repr *) &st->img.repr,
        .components = st->plane.components,
    };

    for (int c = 0; c < st->plane.components; c++)
        grain_params.component_mapping[c] = st->plane.component_mapping[c];

    if (!(rr->errors & PL_RENDER_ERR_FILM_GRAIN) &&
        pl_needs_film_grain(&grain_params))
    {
        return true;
    }

    return false;
}

static int frame_ref(const struct pl_frame *frame);

#ifdef PL_HAVE_DOVI
// Build a sub-shader that samples the enhancement layer planes and returns
// the (color-repr-normalized) EL signal.
static pl_shader sample_el(struct pass_state *pass, const struct pl_frame *el)
{
    pl_renderer rr = pass->rr;
    pl_shader sh = pass_shader(pass, true);
    if (!sh_require(sh, PL_SHADER_SIG_NONE, 0, 0))
        return NULL;

    // The EL is upscaled and aligned to the BL plane, accounting for two
    // independent sitings:
    //
    //  1. Chroma: passed in metadata, no mystery here, most likely top-left for
    //     all UHD HEVC content.
    //  2. Layer: the EL luma grid relative to the BL grid. Here there is no
    //     metadata, but for all the samples it is consistently co-sited
    //     horizontally, centered vertically; "left"-sited.
    //
    // TODO: This function currently is dovi specific, if different types of
    //       EL should be supported, it should be refactored, fine for now though.
    pl_tex ref_tex = pass->image.planes[pass->src_ref].texture;
    const pl_rect2df bl_crop = pass->image.crop;

    pl_tex el_ref = el->planes[frame_ref(el)].texture;
    if (!el_ref) {
        pl_dispatch_abort(rr->dp, &sh);
        return NULL;
    }

    float layer_x = 0, layer_y = 0;
    if (el_ref->params.w < ref_tex->params.w || el_ref->params.h < ref_tex->params.h) {
        float lx, ly;
        pl_chroma_location_offset(PL_CHROMA_LEFT, &lx, &ly);
        if (el_ref->params.w < ref_tex->params.w)
            layer_x = lx;
        if (el_ref->params.h < ref_tex->params.h)
            layer_y = ly;
    }

    float lrx = (float) el_ref->params.w / ref_tex->params.w,
          lry = (float) el_ref->params.h / ref_tex->params.h;
    float rlx = lrx >= 1 ? roundf(lrx) : 1.0 / roundf(1.0 / lrx),
          rly = lry >= 1 ? roundf(lry) : 1.0 / roundf(1.0 / lry);

    struct pl_color_repr el_repr = el->repr;
    float el_scale = pl_color_repr_normalize(&el_repr);

#pragma GLSL vec4 color = vec4(0.0), tmp;

    for (int i = 0; i < el->num_planes; i++) {
        const struct pl_plane *plane = &el->planes[i];
        if (!plane->texture)
            continue;

        // Sample this plane straight from the base layer `crop`, with both
        // chroma and layer sitings folded in, for correct alignment.
        float rx = (float) plane->texture->params.w / el_ref->params.w,
              ry = (float) plane->texture->params.h / el_ref->params.h;
        float rrx = rlx * (rx >= 1 ? roundf(rx) : 1.0 / roundf(1.0 / rx)),
              rry = rly * (ry >= 1 ? roundf(ry) : 1.0 / roundf(1.0 / ry));
        float sx = layer_x + plane->shift_x / rlx,
              sy = layer_y + plane->shift_y / rly;

        struct pl_sample_src src = {
            .tex          = !pass->preparation || pass->preparation->executing ? plane->texture : NULL,
            .texture      = &plane->texture->params,
            .components   = plane->components,
            .address_mode = plane->address_mode,
            .new_w        = pass->img.w,
            .new_h        = pass->img.h,
            .rect = {
                .x0 = (bl_crop.x0 - sx) * rrx,
                .y0 = (bl_crop.y0 - sy) * rry,
                .x1 = (bl_crop.x1 - sx) * rrx,
                .y1 = (bl_crop.y1 - sy) * rry,
            },
        };

        PL_TRACE(rr, "EL plane %d: %dx%d -> %dx%d (EL ref %dx%d, BL ref %dx%d) "
                 "shift {%.3f %.3f} rect {%.3f %.3f %.3f %.3f}",
                 i, plane->texture->params.w, plane->texture->params.h,
                 pass->img.w, pass->img.h, el_ref->params.w, el_ref->params.h,
                 ref_tex->params.w, ref_tex->params.h, sx, sy,
                 src.rect.x0, src.rect.y0, src.rect.x1, src.rect.y1);

        pl_shader plane_sh = pass_shader(pass, true);
        dispatch_sampler(pass, plane_sh, &rr->samplers_el[i], SAMPLER_PLANE,
                         NULL, &src, PL_SAMPLER_NONE);

        ident_t sub = sh_subpass(sh, plane_sh);
        pl_dispatch_abort(rr->dp, &plane_sh);
        if (!sub) {
            pl_dispatch_abort(rr->dp, &sh);
            return NULL;
        }

#pragma GLSL tmp = vec4(${float: el_scale}) * $sub();
        for (int c = 0; c < src.components; c++) {
            int idx = plane->component_mapping[c];
            if (idx < 0 || idx > 2)
                continue;
#pragma GLSL color[${const int: idx}] = tmp[${const int: c}];
        }
    }

    sh_describe(sh, "enhancement layer");
    return sh;
}
#endif // PL_HAVE_DOVI

// This scales and merges all of the source images, and initializes pass->img.
static bool pass_read_image(struct pass_state *pass)
{
    const struct pl_render_params *params = pass->params;
    struct pl_frame *image = &pass->image;
    pl_renderer rr = pass->rr;

    struct plane_state planes[4];
    struct plane_state *ref = &planes[pass->src_ref];
    pl_assert(pass->src_ref >= 0 && pass->src_ref < image->num_planes);

    for (int i = 0; i < image->num_planes; i++) {
        planes[i] = (struct plane_state) {
            .type = detect_plane_type(&image->planes[i], &image->repr),
            .plane = image->planes[i],
            .img = {
                .w = image->planes[i].texture->params.w,
                .h = image->planes[i].texture->params.h,
                .tex = image->planes[i].texture,
                .repr = image->repr,
                .color = image->color,
                .comps = image->planes[i].components,
            },
            .fmt = image->planes[i].texture->params.format,
        };

        // Explicitly skip alpha channel when overridden
        if (image->repr.alpha == PL_ALPHA_NONE) {
            if (planes[i].type == PLANE_ALPHA) {
                planes[i].type = PLANE_INVALID;
                continue;
            } else {
                for (int j = 0; j < planes[i].plane.components; j++) {
                    if (planes[i].plane.component_mapping[j] == PL_CHANNEL_A)
                        planes[i].plane.component_mapping[j] = PL_CHANNEL_NONE;
                }
            }
        }

        // Deinterlace plane if needed
        if (image->field != PL_FIELD_NONE && params->deinterlace_params &&
            pass->fbofmt[4] && !(rr->errors & PL_RENDER_ERR_DEINTERLACING))
        {
            struct img *img = &planes[i].img;
            struct pl_deinterlace_source src = {
                .cur.top  = img->tex,
                .prev.top = image->prev ? image->prev->planes[i].texture : NULL,
                .next.top = image->next ? image->next->planes[i].texture : NULL,
                .field    = image->field,
                .first_field = image->first_field,
                .component_mask = (1 << img->comps) - 1,
            };

            img->tex = NULL;
            img->sh = pass_shader(pass, true);
            pl_shader_deinterlace(img->sh, &src, params->deinterlace_params);
            img->err_msg = "Failed deinterlacing plane.. disabling!";
            img->err_enum = PL_RENDER_ERR_DEINTERLACING;
            img->err_tex = planes[i].plane.texture;
        }
    }

    // Original ref texture, even after preprocessing
    pl_tex ref_tex = ref->plane.texture;

    // Merge all compatible planes into 'combined' shaders
    for (int i = 0; i < image->num_planes; i++) {
        struct plane_state *sti = &planes[i];
        if (!sti->type)
            continue;
        if (!want_merge(pass, sti, ref))
            continue;

        bool did_merge = false;
        for (int j = i+1; j < image->num_planes; j++) {
            struct plane_state *stj = &planes[j];
            bool merge = sti->type == stj->type &&
                         sti->img.w == stj->img.w &&
                         sti->img.h == stj->img.h &&
                         sti->plane.shift_x == stj->plane.shift_x &&
                         sti->plane.shift_y == stj->plane.shift_y;
            if (!merge)
                continue;

            pl_fmt fmt = merge_fmt(pass, &sti->img, &stj->img);
            if (!fmt)
                continue;

            PL_TRACE(rr, "Merging plane %d into plane %d", j, i);
            pl_shader sh = sti->img.sh;
            if (!sh) {
                sh = sti->img.sh = pass_shader(pass, true);
                pl_shader_sample_direct(sh, pl_sample_src( .tex = sti->img.tex ));
                sti->img.tex = NULL;
            }

            pl_shader psh = NULL;
            if (!stj->img.sh) {
                psh = pass_shader(pass, true);
                pl_shader_sample_direct(psh, pl_sample_src( .tex = stj->img.tex ));
            }

            ident_t sub = sh_subpass(sh, psh ? psh : stj->img.sh);
            pl_dispatch_abort(rr->dp, &psh);
            if (!sub)
                break; // skip merging

            int comp_map[4] = {-1, -1, -1, -1};
            for (int ic = 0; ic < sti->img.comps; ic++) {
                int map = sti->plane.component_mapping[sti->fmt->sample_order[ic]];
                if (map == PL_CHANNEL_NONE)
                    continue;
                comp_map[fmt->sample_order[ic]] = map;
            }

            sh_describe(sh, "merging planes");
            GLSL("{                 \n"
                 "vec4 tmp = "$"(); \n", sub);
            for (int jc = 0; jc < stj->img.comps; jc++) {
                int map = stj->plane.component_mapping[stj->fmt->sample_order[jc]];
                if (map == PL_CHANNEL_NONE)
                    continue;
                int ic = sti->img.comps++;
                pl_assert(ic < 4);
                GLSL("color[%d] = tmp[%d]; \n", ic, jc);
                sti->plane.components = sti->img.comps;
                comp_map[fmt->sample_order[ic]] = map;
            }
            GLSL("} \n");

            sti->img.fmt = fmt;
            sti->fmt = fmt;
            memcpy(sti->plane.component_mapping, comp_map, sizeof(comp_map));
            pl_dispatch_abort(rr->dp, &stj->img.sh);
            *stj = (struct plane_state) {0};
            did_merge = true;
        }

        if (!did_merge)
            continue;

        struct pl_sample_src merged = {0};
        if (!img_source(pass, &sti->img, &merged)) {
            PL_ERR(rr, "Failed dispatching plane merging shader, disabling FBOs!");
            memset(pass->fbofmt, 0, sizeof(pass->fbofmt));
            rr->errors |= PL_RENDER_ERR_FBO;
            return false;
        }
    }

    // If plane was not merged, convert it alone.
    for (int i = 0; i < image->num_planes; i++) {
        struct plane_state *st = &planes[i];
        if (!want_merge(pass, st, ref))
            continue;

        if (st->img.tex && st->img.tex->params.format->type == PL_FMT_UINT) {
            st->img.sh = img_sh(pass, &st->img);
            if (!st->img.sh)
                return false;
            st->img.err_msg = "Integer conversion failed";
            sh_describe(st->img.sh, "integer conversion");
            st->img.fmt = NULL; // pick float format instead
        }
    }

    int bits = image->repr.bits.sample_depth;
    float out_scale = bits ? (1llu << bits) / ((1llu << bits) - 1.0f) : 1.0f;
    float neutral_luma = 0.0, neutral_chroma = 0.5f * out_scale;
    if (pl_color_levels_guess(&image->repr) == PL_COLOR_LEVELS_LIMITED)
        neutral_luma = 16 / 256.0f * out_scale;
    if (!pl_color_system_is_ycbcr_like(image->repr.sys))
        neutral_chroma = neutral_luma;

    // Compute the sampling rc of each plane
    for (int i = 0; i < image->num_planes; i++) {
        struct plane_state *st = &planes[i];
        if (!st->type)
            continue;

        float rx = (float) st->plane.texture->params.w / ref_tex->params.w,
              ry = (float) st->plane.texture->params.h / ref_tex->params.h;

        // Only accept integer scaling ratios. This accounts for the fact that
        // fractionally subsampled planes get rounded up to the nearest integer
        // size, which we want to discard.
        float rrx = rx >= 1 ? roundf(rx) : 1.0 / roundf(1.0 / rx),
              rry = ry >= 1 ? roundf(ry) : 1.0 / roundf(1.0 / ry);

        float sx = st->plane.shift_x,
              sy = st->plane.shift_y;

        st->img.rect = (pl_rect2df) {
            .x0 = (image->crop.x0 - sx) * rrx,
            .y0 = (image->crop.y0 - sy) * rry,
            .x1 = (image->crop.x1 - sx) * rrx,
            .y1 = (image->crop.y1 - sy) * rry,
        };

        st->plane_w = ref_tex->params.w * rrx;
        st->plane_h = ref_tex->params.h * rry;

        PL_TRACE(rr, "Plane %d:", i);
        log_plane_info(rr, st);

        float neutral[3] = {0.0};
        for (int c = 0, idx = 0; c < st->plane.components; c++) {
            switch (st->plane.component_mapping[c]) {
            case PL_CHANNEL_Y: neutral[idx++] = neutral_luma; break;
            case PL_CHANNEL_U: // fall through
            case PL_CHANNEL_V: neutral[idx++] = neutral_chroma; break;
            }
        }

        // The order of operations (deband -> film grain -> user hooks) is
        // chosen to maximize quality. Note that film grain requires unmodified
        // plane sizes, so it has to be before user hooks. As for debanding,
        // it's reduced in quality after e.g. plane scalers as well. It's also
        // made less effective by performing film grain synthesis first.

        if (plane_deband(pass, &st->img, neutral)) {
            PL_TRACE(rr, "After debanding:");
            log_plane_info(rr, st);
        }

        if (plane_film_grain(pass, i, st, ref)) {
            PL_TRACE(rr, "After film grain:");
            log_plane_info(rr, st);
        }

        if (pass_hook(pass, &st->img, plane_hook_stages[st->type])) {
            st->plane.texture = st->img.tex;
            st->plane_w = st->img.w;
            st->plane_h = st->img.h;
            PL_TRACE(rr, "After user hooks:");
            log_plane_info(rr, st);
        }
    }

    pl_shader sh = pass_shader(pass, true);
    sh_require(sh, PL_SHADER_SIG_NONE, 0, 0);

    // Initialize the color to black
    GLSL("vec4 color = vec4("$", vec2("$"), 1.0);   \n"
         "// pass_read_image                        \n"
         "{                                         \n"
         "vec4 tmp;                                 \n",
         SH_FLOAT(neutral_luma), SH_FLOAT(neutral_chroma));

    // For quality reasons, explicitly drop subpixel offsets from the ref rect
    // and re-add them as part of `pass->img.rect`, always rounding towards 0.
    // Additionally, drop anamorphic subpixel mismatches.
    const pl_rect2df ref_rc = ref->img.rect;
    pl_rect2d ref_rounded;
    ref_rounded.x0 = truncf(ref_rc.x0);
    ref_rounded.y0 = truncf(ref_rc.y0);
    ref_rounded.x1 = ref_rounded.x0 + roundf(pl_rect_w(ref_rc));
    ref_rounded.y1 = ref_rounded.y0 + roundf(pl_rect_h(ref_rc));

    PL_TRACE(rr, "Rounded reference rect: {%d %d %d %d}",
             ref_rounded.x0, ref_rounded.y0,
             ref_rounded.x1, ref_rounded.y1);

    float off_x = ref_rc.x0 - ref_rounded.x0,
          off_y = ref_rc.y0 - ref_rounded.y0,
          stretch_x = pl_rect_w(ref_rounded) / pl_rect_w(ref_rc),
          stretch_y = pl_rect_h(ref_rounded) / pl_rect_h(ref_rc);

    for (int i = 0; i < image->num_planes; i++) {
        struct plane_state *st = &planes[i];
        const struct pl_plane *plane = &st->plane;
        if (!st->type)
            continue;

        float scale_x = pl_rect_w(st->img.rect) / pl_rect_w(ref_rc),
              scale_y = pl_rect_h(st->img.rect) / pl_rect_h(ref_rc),
              base_x = st->img.rect.x0 - scale_x * off_x,
              base_y = st->img.rect.y0 - scale_y * off_y;

        struct pl_sample_src src = {
            .components = plane->components,
            .address_mode = plane->address_mode,
            .scale      = pl_color_repr_normalize(&st->img.repr),
            .new_w      = pl_rect_w(ref_rounded),
            .new_h      = pl_rect_h(ref_rounded),
            .rect = {
                base_x,
                base_y,
                base_x + stretch_x * pl_rect_w(st->img.rect),
                base_y + stretch_y * pl_rect_h(st->img.rect),
            },
        };

        if (plane->flipped) {
            src.rect.y0 = st->plane_h - src.rect.y0;
            src.rect.y1 = st->plane_h - src.rect.y1;
        }

        PL_TRACE(rr, "Aligning plane %d: {%f %f %f %f} -> {%f %f %f %f}%s",
                 i, st->img.rect.x0, st->img.rect.y0,
                 st->img.rect.x1, st->img.rect.y1,
                 src.rect.x0, src.rect.y0,
                 src.rect.x1, src.rect.y1,
                 plane->flipped ? " (flipped) " : "");

        st->img.unique = true;
        pl_rect2d unscaled = { .x1 = src.new_w, .y1 = src.new_h };
        if (st->img.sh && st->img.w == src.new_w && st->img.h == src.new_h &&
            pl_rect2d_eq(src.rect, unscaled))
        {
            // Image rects are already equal, no indirect scaling needed
        } else {
            if (!img_source(pass, &st->img, &src))
                return false;
            st->img.tex = NULL;
            st->img.prepared_tex = NULL;
            st->img.sh = pass_shader(pass, true);
            dispatch_sampler(pass, st->img.sh, &rr->samplers_src[i],
                             SAMPLER_PLANE, NULL, &src,
                             st->type == PLANE_CHROMA ? PL_SAMPLER_CHROMA : PL_SAMPLER_NONE);
            st->img.err_enum |= PL_RENDER_ERR_SAMPLING;
            st->img.rect.x0 = st->img.rect.y0 = 0.0f;
            st->img.w = st->img.rect.x1 = src.new_w;
            st->img.h = st->img.rect.y1 = src.new_h;
            src.scale = 1.0;
        }

        pass_hook(pass, &st->img, plane_scaled_hook_stages[st->type]);
        ident_t sub = sh_subpass(sh, img_sh(pass, &st->img));
        if (!sub) {
            struct pl_sample_src materialized = {0};
            if (!img_source(pass, &st->img, &materialized)) {
                pl_dispatch_abort(rr->dp, &sh);
                return false;
            }

            sub = sh_subpass(sh, img_sh(pass, &st->img));
            pl_assert(sub);
        }

        GLSL("tmp = vec4("$") * "$"(); \n", SH_FLOAT(src.scale), sub);
        for (int c = 0; c < src.components; c++) {
            if (plane->component_mapping[c] < 0)
                continue;
            GLSL("color[%d] = tmp[%d];\n", plane->component_mapping[c],
                 st->fmt->sample_order[c]);
        }

        // we don't need it anymore
        pl_dispatch_abort(rr->dp, &st->img.sh);
    }

    GLSL("}\n");

    pass->img = (struct img) {
        .sh     = sh,
        .w      = pl_rect_w(ref_rounded),
        .h      = pl_rect_h(ref_rounded),
        .repr   = ref->img.repr,
        .color  = image->color,
        .comps  = ref->img.repr.alpha == PL_ALPHA_NONE ? 3 : 4,
        .rect   = {
            off_x,
            off_y,
            off_x + pl_rect_w(ref_rc),
            off_y + pl_rect_h(ref_rc),
        },
    };

    // Update the reference rect to our adjusted image coordinates
    pass->ref_rect = pass->img.rect;

    pass_hook(pass, &pass->img, PL_HOOK_NATIVE);

    // Apply LUT logic and colorspace conversion
    enum pl_lut_type lut_type = guess_frame_lut_type(image, false);
    sh = img_sh(pass, &pass->img);
    if (!sh)
        return false;
    bool needs_conversion = true;

    if (lut_type == PL_LUT_NATIVE || lut_type == PL_LUT_CONVERSION) {
        // Fix bit depth normalization before applying LUT
        float scale = pl_color_repr_normalize(&pass->img.repr);
        GLSL("color *= vec4("$"); \n", SH_FLOAT(scale));
        pl_shader_custom_lut(sh, image->lut, &rr->lut_state[LUT_IMAGE]);

        if (lut_type == PL_LUT_CONVERSION) {
            pass->img.repr.sys = PL_COLOR_SYSTEM_RGB;
            pass->img.repr.levels = PL_COLOR_LEVELS_FULL;
            needs_conversion = false;
        }
    }

    if (needs_conversion) {
        if (pass->img.repr.sys == PL_COLOR_SYSTEM_XYZ) {
            pl_shader_linearize(sh, &pass->img.color);
            pass->img.color.transfer = PL_COLOR_TRC_LINEAR;
        }

        pl_shader el_sh = NULL;
#ifdef PL_HAVE_DOVI
        bool compose_el = image->enhancement_layer &&
                          pass->img.repr.sys == PL_COLOR_SYSTEM_DOLBYVISION &&
                          pass->img.repr.dovi &&
                          pass->img.repr.dovi->nlq_active;
        if (compose_el) {
            el_sh = sample_el(pass, image->enhancement_layer);
            if (!el_sh) {
                PL_ERR(rr, "Failed sampling enhancement layer; "
                           "falling back to base-layer-only rendering");
                rr->errors |= PL_RENDER_ERR_SAMPLING;
            }
        }
#endif
        pl_shader_decode_color_ex(sh, pl_color_decode_args(
            .repr              = &pass->img.repr,
            .color_adjustment  = params->color_adjustment,
            .enhancement_layer = el_sh,
        ));
        pl_dispatch_abort(rr->dp, &el_sh);
    }

    if (lut_type == PL_LUT_NORMALIZED)
        pl_shader_custom_lut(sh, image->lut, &rr->lut_state[LUT_IMAGE]);

    // A main PL_LUT_CONVERSION LUT overrides ICC profiles
    bool main_lut_override = params->lut && params->lut_type == PL_LUT_CONVERSION;
    if (image->icc && !main_lut_override) {
        pl_shader_set_alpha(sh, &pass->img.repr, PL_ALPHA_INDEPENDENT);
        pl_icc_decode(sh, image->icc, &rr->icc_state[ICC_IMAGE], &pass->img.color);
    }

    // Pre-multiply alpha channel before the rest of the pipeline, to avoid
    // bleeding colors from transparent regions into non-transparent regions
    pl_shader_set_alpha(sh, &pass->img.repr, PL_ALPHA_PREMULTIPLIED);

    pass_hook(pass, &pass->img, PL_HOOK_RGB);
    sh = NULL;
    return true;
}

static bool pass_scale_main(struct pass_state *pass)
{
    const struct pl_render_params *params = pass->params;
    pl_renderer rr = pass->rr;

    pl_fmt fbofmt = pass->fbofmt[pass->img.comps];
    if (!fbofmt) {
        PL_TRACE(rr, "Skipping main scaler (no FBOs)");
        return true;
    }

    const pl_rect2df new_rect = {
        .x1 = abs(pl_rect_w(pass->dst_rect)),
        .y1 = abs(pl_rect_h(pass->dst_rect)),
    };

    struct img *img = &pass->img;
    struct pl_sample_src src = {
        .components = img->comps,
        .new_w      = pl_rect_w(new_rect),
        .new_h      = pl_rect_h(new_rect),
        .rect       = img->rect,
    };

    const struct pl_frame *image = &pass->image;
    bool need_fbo = false;

    // Force FBO indirection if this shader is non-resizable
    int out_w, out_h;
    if (img->sh && pl_shader_output_size(img->sh, &out_w, &out_h))
        need_fbo |= out_w != src.new_w || out_h != src.new_h;

    struct sampler_info info = sample_src_info(pass, &src, SAMPLER_MAIN);
    bool use_sigmoid = info.dir == SAMPLER_UP && params->sigmoid_params;
    bool use_linear  = info.dir == SAMPLER_DOWN;

    // Opportunistically update peak here if it would save performance
    if (info.dir == SAMPLER_UP)
        hdr_update_peak(pass);

    // We need to enable the full rendering pipeline if there are any user
    // shaders / hooks that might depend on it.
    uint64_t scaling_hooks = PL_HOOK_PRE_KERNEL | PL_HOOK_POST_KERNEL;
    uint64_t linear_hooks = PL_HOOK_LINEAR | PL_HOOK_SIGMOID;

    for (int i = 0; i < params->num_hooks; i++) {
        if (params->hooks[i]->stages & (scaling_hooks | linear_hooks)) {
            need_fbo = true;
            if (params->hooks[i]->stages & linear_hooks)
                use_linear = true;
            if (params->hooks[i]->stages & PL_HOOK_SIGMOID)
                use_sigmoid = true;
        }
    }

    if (info.dir == SAMPLER_NOOP && !need_fbo) {
        pl_assert(src.new_w == img->w && src.new_h == img->h);
        PL_TRACE(rr, "Skipping main scaler (would be no-op)");
        goto done;
    }

    if (info.type == SAMPLER_DIRECT && !need_fbo) {
        img->w = src.new_w;
        img->h = src.new_h;
        img->rect = new_rect;
        PL_TRACE(rr, "Skipping main scaler (free sampling)");
        goto done;
    }

    // Hard-disable both sigmoidization and linearization when required
    if (params->disable_linear_scaling || fbofmt->component_depth[0] < 16)
        use_sigmoid = use_linear = false;

    // Avoid sigmoidization for HDR content because it clips to [0,1]
    if (pl_color_space_is_hdr(&img->color)) {
        use_sigmoid = false;
        if (fbofmt->type != PL_FMT_FLOAT)
            use_linear = false; // linear HDR needs out-of-range signals
    }

    if (!(use_linear || use_sigmoid) && img->color.transfer == PL_COLOR_TRC_LINEAR) {
        img->color.transfer = image->color.transfer;
        if (image->color.transfer == PL_COLOR_TRC_LINEAR)
            img->color.transfer = PL_COLOR_TRC_GAMMA22; // arbitrary fallback
        pl_shader_delinearize(img_sh(pass, img), &img->color);
    }

    if (use_linear || use_sigmoid) {
        pl_shader_linearize(img_sh(pass, img), &img->color);
        img->color.transfer = PL_COLOR_TRC_LINEAR;
        pass_hook(pass, img, PL_HOOK_LINEAR);
    }

    if (use_sigmoid) {
        pl_shader_sigmoidize(img_sh(pass, img), params->sigmoid_params);
        pass_hook(pass, img, PL_HOOK_SIGMOID);
    }

    pass_hook(pass, img, PL_HOOK_PRE_KERNEL);

    if (!img_source(pass, img, &src))
        return false;
    pass->need_peak_fbo = false;

    pl_shader sh = pass_shader(pass, true);
    dispatch_sampler(pass, sh, &rr->sampler_main, SAMPLER_MAIN, NULL, &src, PL_SAMPLER_IMAGE);
    img->tex  = NULL;
    img->prepared_tex = NULL;
    img->sh   = sh;
    img->w    = src.new_w;
    img->h    = src.new_h;
    img->rect = new_rect;

    pass_hook(pass, img, PL_HOOK_POST_KERNEL);

    if (use_sigmoid)
        pl_shader_unsigmoidize(img_sh(pass, img), params->sigmoid_params);

done:
    if (info.dir != SAMPLER_UP)
        hdr_update_peak(pass);
    pass_hook(pass, img, PL_HOOK_SCALED);
    return true;
}

static struct pl_hook_texture get_feature_map(struct pass_state *pass)
{
    const struct pl_render_params *params = pass->params;
    pl_renderer rr = pass->rr;
    const struct pl_color_map_params *cparams = params->color_map_params;
    cparams = PL_DEF(cparams, &pl_color_map_default_params);
    if (!cparams->contrast_recovery || cparams->contrast_smoothness <= 1)
        return (struct pl_hook_texture) {0};
    if (!pass->fbofmt[4])
        return (struct pl_hook_texture) {0};
    if (!pl_color_space_is_hdr(&pass->img.color))
        return (struct pl_hook_texture) {0};
    if (rr->errors & (PL_RENDER_ERR_SAMPLING | PL_RENDER_ERR_CONTRAST_RECOVERY))
        return (struct pl_hook_texture) {0};
    if (pass->img.color.hdr.max_luma <= pass->target.color.hdr.max_luma + 1e-6)
        return (struct pl_hook_texture) {0}; // no adaptation needed
    if (params->lut && params->lut_type == PL_LUT_CONVERSION)
        return (struct pl_hook_texture) {0}; // LUT handles tone mapping

    struct img *img = &pass->img;
    struct pl_sample_src image_src = {0};
    if (!img_source(pass, img, &image_src))
        return (struct pl_hook_texture) {0};

    const float ratio = cparams->contrast_smoothness;
    const int cr_w = ceilf(abs(pl_rect_w(pass->dst_rect)) / ratio);
    const int cr_h = ceilf(abs(pl_rect_h(pass->dst_rect)) / ratio);
    struct pl_hook_texture inter = {0}, output = {0};
    if (pass->preparation) {
        const struct pl_hook_texture *tex = prepared_texture(pass, img->w, img->h, NULL, 1);
        if (!tex)
            goto error;
        inter = *tex;
        tex = prepared_texture(pass, cr_w, cr_h, NULL, 1);
        if (!tex)
            goto error;
        output = *tex;
        if (!pass->preparation->executing)
            inter.texture = output.texture = NULL;
    } else {
        inter.texture = get_fbo(pass, img->w, img->h, NULL, 1, PL_DEBUG_TAG);
        output.texture = get_fbo(pass, cr_w, cr_h, NULL, 1, PL_DEBUG_TAG);
        if (!inter.texture || !output.texture)
            goto error;
        inter.params = inter.texture->params;
        output.params = output.texture->params;
    }

    pl_shader sh = pass_shader(pass, false);
    pl_shader_sample_direct(sh, &image_src);
    pl_shader_extract_features(sh, img->color);
    struct pl_dispatch_params dispatch = { .shader = &sh, .target = inter.texture };
    bool ok = pass->preparation
        ? prepared_finish(pass->preparation, rr->dp, &dispatch, &inter.params) == PL_DISPATCH_OK
        : pl_dispatch_finish(rr->dp, &dispatch);
    if (!ok)
        goto error;

    const struct pl_sample_src src = {
        .tex          = inter.texture,
        .texture      = &inter.params,
        .rect         = img->rect,
        .address_mode = PL_TEX_ADDRESS_MIRROR,
        .components   = 1,
        .new_w        = cr_w,
        .new_h        = cr_h,
    };

    sh = pass_shader(pass, false);
    dispatch_sampler(pass, sh, &rr->sampler_contrast, SAMPLER_LOWPASS, &output.params, &src, PL_SAMPLER_NONE);
    dispatch.target = output.texture;
    ok = pass->preparation
        ? prepared_finish(pass->preparation, rr->dp, &dispatch, &output.params) == PL_DISPATCH_OK
        : pl_dispatch_finish(rr->dp, &dispatch);
    if (!ok)
        goto error;

    return output;

error:
    PL_ERR(rr, "Failed extracting luma for contrast recovery, disabling");
    rr->errors |= PL_RENDER_ERR_CONTRAST_RECOVERY;
    return (struct pl_hook_texture) {0};
}

static bool color_domain_valid(const struct pl_color_domain *domain)
{
    if (domain->working_space < 0 || domain->working_space >= PL_COLOR_WORKING_COUNT ||
        domain->repr.alpha < 0 || domain->repr.alpha >= PL_ALPHA_MODE_COUNT ||
        !isfinite(domain->linear_scale) || domain->linear_scale < 0)
        return false;
    if (domain->working_space != PL_COLOR_WORKING_NATIVE)
        return true;
    return domain->repr.sys >= 0 && domain->repr.sys < PL_COLOR_SYSTEM_COUNT &&
        domain->repr.levels >= 0 && domain->repr.levels < PL_COLOR_LEVELS_COUNT &&
        domain->color.primaries >= 0 && domain->color.primaries < PL_COLOR_PRIM_COUNT &&
        domain->color.transfer >= 0 && domain->color.transfer < PL_COLOR_TRC_COUNT &&
        (domain->repr.sys != PL_COLOR_SYSTEM_DOLBYVISION || domain->repr.dovi);
}

static bool color_hooks_valid(const struct pl_render_params *params)
{
    if (params->num_hooks < 0 || (params->num_hooks && !params->hooks))
        return false;
    for (int i = 0; i < params->num_hooks; i++) {
        const struct pl_hook *h = params->hooks[i];
        if (!h)
            return false;
        if (!(h->stages & (PL_HOOK_TONE_MAP | PL_HOOK_GAMUT_MAP | PL_HOOK_COLOR_CONVERT)))
            continue;
        if ((h->input != PL_HOOK_SIG_COLOR && h->input != PL_HOOK_SIG_TEX) ||
            (h->stages != PL_HOOK_TONE_MAP && h->stages != PL_HOOK_GAMUT_MAP &&
             h->stages != PL_HOOK_COLOR_CONVERT) ||
            !color_domain_valid(&h->color_input) || !color_domain_valid(&h->color_output))
            return false;
    }
    return true;
}

static const struct pl_hook *color_stage_first(const struct pl_render_params *params,
                                               enum pl_hook_stage stage)
{
    for (int i = 0; i < params->num_hooks; i++)
        if (params->hooks[i]->stages == stage)
            return params->hooks[i];
    return NULL;
}

static bool pass_color_stage(struct pass_state *pass, struct img *img,
    enum pl_hook_stage stage, struct pl_color_domain *current,
    const struct pl_color_map_args *args)
{
    for (int i = 0; i < pass->params->num_hooks; i++) {
        const struct pl_hook *hook = pass->params->hooks[i];
        if (hook->stages != stage)
            continue;
        pl_shader sh = img_sh(pass, img);
        if (!sh)
            return false;
        pl_shader_color_convert_ex(sh, current, &hook->color_input);
        struct pl_color_map_args mapping = *args;
        mapping.input = &hook->color_input;
        mapping.output = &hook->color_output;
        if (!pass_hook_list(pass, img, stage, &hook, 1, &mapping)) {
            PL_ERR(pass->rr, "Replacement color hook failed its shader contract");
            pl_shader failed_sh = img_sh(pass, img);
            if (failed_sh)
                failed_sh->failed = true;
            return false;
        }
        *current = hook->color_output;
    }
    return true;
}

static bool pass_finish_colors(struct pass_state *pass, const struct pl_color_domain *input,
                               const struct pl_color_map_args *mapping);

// Tone/gamut-map once, then either complete source color or retain linear RGB.
static bool pass_map_colors(struct pass_state *pass)
{
    const struct pl_render_params *params = pass->params;
    const struct pl_frame *image = &pass->image;
    const struct pl_frame *target = &pass->target;
    pl_renderer rr = pass->rr;

    struct img *img = &pass->img;
    pl_shader sh = img_sh(pass, img);
    if (!sh)
        return false;

    bool prelinearized = false;
    bool need_conversion = true;
    assert(image->color.primaries == img->color.primaries);
    if (img->color.transfer == PL_COLOR_TRC_LINEAR) {
        if (img->repr.alpha == PL_ALPHA_PREMULTIPLIED) {
            // Very annoying edge case: since prelinerization happens with
            // premultiplied alpha, but color mapping happens with independent
            // alpha, we need to go back to non-linear representation *before*
            // alpha mode conversion, to avoid distortion
            img->color.transfer = image->color.transfer;
            pl_shader_delinearize(sh, &img->color);
        } else {
            prelinearized = true;
        }
    } else if (img->color.transfer != image->color.transfer) {
        if (image->color.transfer == PL_COLOR_TRC_LINEAR) {
            // Another annoying edge case: if the input is linear light, but we
            // decide to un-linearize it for scaling purposes, we need to
            // re-linearize before passing it into `pl_shader_color_map`
            pl_shader_linearize(sh, &img->color);
            img->color.transfer = PL_COLOR_TRC_LINEAR;
        }
    }

    // Do all processing in independent alpha, to avoid nonlinear distortions
    pl_shader_set_alpha(sh, &img->repr, PL_ALPHA_INDEPENDENT);

    // Apply color blindness simulation if requested
    if (params->cone_params)
        pl_shader_cone_distort(sh, img->color, params->cone_params);

    if (params->lut) {
        struct pl_color_space lut_in = params->lut->color_in;
        struct pl_color_space lut_out = params->lut->color_out;
        switch (params->lut_type) {
        case PL_LUT_UNKNOWN:
        case PL_LUT_NATIVE:
            pl_color_space_merge(&lut_in, &image->color);
            pl_color_space_merge(&lut_out, &image->color);
            break;
        case PL_LUT_CONVERSION:
            pl_color_space_merge(&lut_in, &image->color);
            need_conversion = false; // conversion LUT the highest priority
            break;
        case PL_LUT_NORMALIZED:
            if (!prelinearized) {
                // PL_LUT_NORMALIZED wants linear input data
                pl_shader_linearize(sh, &img->color);
                img->color.transfer = PL_COLOR_TRC_LINEAR;
                prelinearized = true;
            }
            pl_color_space_merge(&lut_in, &img->color);
            pl_color_space_merge(&lut_out, &img->color);
            break;
        }

        pl_shader_color_map_ex(sh, params->color_map_params, pl_color_map_args(
            .src = image->color,
            .dst = lut_in,
            .prelinearized = prelinearized,
        ));

        if (params->lut_type == PL_LUT_NORMALIZED) {
            GLSLF("color.rgb *= vec3(1.0/"$"); \n",
                  SH_FLOAT(pl_color_transfer_nominal_peak(lut_in.transfer)));
        }

        pl_shader_custom_lut(sh, params->lut, &rr->lut_state[LUT_PARAMS]);

        if (params->lut_type == PL_LUT_NORMALIZED) {
            GLSLF("color.rgb *= vec3("$"); \n",
                  SH_FLOAT(pl_color_transfer_nominal_peak(lut_out.transfer)));
        }

        if (params->lut_type != PL_LUT_CONVERSION) {
            pl_shader_color_map_ex(sh, params->color_map_params, pl_color_map_args(
                .src = lut_out,
                .dst = img->color,
            ));
        }
    }

    if (need_conversion) {
        struct pl_color_space target_csp = target->color;
        if (target->icc)
            target_csp.transfer = PL_COLOR_TRC_LINEAR;

        if (pass->need_peak_fbo) {
            struct pl_sample_src peak_src = {0};
            if (!img_source(pass, img, &peak_src))
                return false;
        }

        // Feature extraction belongs to native tone mapping. The injected
        // mapper owns its tone operation, while sharing the surrounding
        // native color pipeline and target conversion.
        if (!color_hooks_valid(params)) {
            PL_ERR(rr, "Invalid replacement color hook contract");
            pl_shader failed_sh = img_sh(pass, img);
            if (failed_sh)
                failed_sh->failed = true;
            return false;
        }
        const struct pl_color_repr decoded_repr = img->repr;
        const struct pl_hook *tone = color_stage_first(params, PL_HOOK_TONE_MAP);
        const struct pl_hook *gamut = color_stage_first(params, PL_HOOK_GAMUT_MAP);
        const struct pl_hook *convert = color_stage_first(params, PL_HOOK_COLOR_CONVERT);
        struct pl_hook_texture feature_map = tone
            ? (struct pl_hook_texture) {0} : get_feature_map(pass);
        struct pl_color_domain current = {.color = img->color};
        if (prelinearized)
            current.color.transfer = PL_COLOR_TRC_LINEAR;
        const struct pl_color_domain target_domain = {.color = linear_mixer_input(params)
            ? mapped_color(target, params) : target_csp};
        struct pl_color_map_args args = {
            .src = image->color, .dst = target_csp,
            .state = &rr->tone_map_state,
            .feature_map = feature_map.texture,
            .feature_map_texture = feature_map.params.format ? &feature_map.params : NULL,
        };
        if (!pass_color_stage(pass, img, PL_HOOK_TONE_MAP, &current, &args))
            return false;
        sh = img_sh(pass, img);
        if (!sh)
            return false;
        args.input = &current;
        args.skip_tone_mapping = tone != NULL;
        args.skip_gamut_mapping = gamut != NULL;
        args.output = gamut ? &gamut->color_input :
                      !linear_mixer_input(params) && convert ? &convert->color_input : &target_domain;
        // With both mapping stages replaced, connect their declared domains
        // directly; in particular Jab-to-Jab emits no RGB conversion.
        if (tone && gamut)
            pl_shader_color_convert_ex(sh, &current, args.output);
        else
            pl_shader_color_map_ex(sh, params->color_map_params, &args);
        current = *args.output;
        if (!pass_color_stage(pass, img, PL_HOOK_GAMUT_MAP, &current, &args))
            return false;
        img->repr = decoded_repr;
        if (!linear_mixer_input(params))
            return pass_finish_colors(pass, &current, &args);
        sh = img_sh(pass, img);
        if (!sh)
            return false;
        pl_shader_color_convert_ex(sh, &current, &target_domain);

    } else {
        // Preserve the existing composite-LUT path, including its target LUT
        // and its precedence over native mapping, replacement hooks and ICC.
        enum pl_lut_type lut_type = guess_frame_lut_type(target, true);
        if (lut_type == PL_LUT_NORMALIZED || lut_type == PL_LUT_CONVERSION)
            pl_shader_custom_lut(sh, target->lut, &rr->lut_state[LUT_TARGET]);
    }

    img->color = mapped_color(target, params);
    return !pl_shader_is_failed(sh);
}

// Map source colors, then run the MAPPED stage once on every path.
static bool pass_prepare_colors(struct pass_state *pass)
{
    if (!pass_map_colors(pass))
        return false;
    pass_hook(pass, &pass->img, PL_HOOK_MAPPED);
    return !pass->img.sh || !pl_shader_is_failed(pass->img.sh);
}

// Finish a native linear source/mix exactly once, before output representation.
static bool pass_finish_colors(struct pass_state *pass, const struct pl_color_domain *input,
                               const struct pl_color_map_args *mapping)
{
    if (conversion_lut(pass->params))
        return true;

    struct img *img = &pass->img;
    const struct pl_frame *target = &pass->target;
    pl_renderer rr = pass->rr;
    pl_shader sh = img_sh(pass, img);
    if (!sh)
        return false;
    pl_shader_set_alpha(sh, &img->repr, PL_ALPHA_INDEPENDENT);
    const struct pl_color_repr decoded_repr = img->repr;
    struct pl_color_domain current = input ? *input : (struct pl_color_domain) {.color = img->color};
    struct pl_color_domain output = {.color = target->color};
    if (target->icc)
        output.color.transfer = PL_COLOR_TRC_LINEAR;
    const struct pl_color_map_args args = {
        .src = pass->image.color, .dst = target->color,
        .state = &rr->tone_map_state,
    };
    if (!pass_color_stage(pass, img, PL_HOOK_COLOR_CONVERT, &current, mapping ? mapping : &args))
        return false;
    sh = img_sh(pass, img);
    if (!sh)
        return false;
    pl_shader_color_convert_ex(sh, &current, &output);
    if (target->icc)
        pl_icc_encode(sh, target->icc, &rr->icc_state[ICC_TARGET]);
    enum pl_lut_type lut_type = guess_frame_lut_type(target, true);
    if (lut_type == PL_LUT_NORMALIZED || lut_type == PL_LUT_CONVERSION)
        pl_shader_custom_lut(sh, target->lut, &rr->lut_state[LUT_TARGET]);
    img->repr = decoded_repr;
    img->color = target->color;
    return !pl_shader_is_failed(sh);
}

// Returns true if error diffusion was successfully performed
static bool pass_error_diffusion(struct pass_state *pass, pl_shader *sh,
                                 int new_depth, int comps, int out_w, int out_h)
{
    const struct pl_render_params *params = pass->params;
    pl_renderer rr = pass->rr;
    if (!params->error_diffusion || (rr->errors & PL_RENDER_ERR_ERROR_DIFFUSION))
        return false;

    size_t shmem_req = pl_error_diffusion_shmem_req(params->error_diffusion, out_h);
    if (shmem_req > rr->gpu->glsl.max_shmem_size) {
        PL_TRACE(rr, "Disabling error diffusion due to shmem requirements (%zu) "
                 "exceeding capabilities (%zu)", shmem_req, rr->gpu->glsl.max_shmem_size);
        return false;
    }

    pl_fmt fmt = pass->fbofmt[comps];
    if (!fmt || !(fmt->caps & PL_FMT_CAP_STORABLE)) {
        PL_ERR(rr, "Error diffusion requires storable FBOs but GPU does not "
               "provide them... disabling!");
        goto error;
    }

    struct pl_error_diffusion_params edpars = {
        .new_depth = new_depth,
        .kernel = params->error_diffusion,
    };

    // Use the same texture layout for description and execution.
    struct pl_hook_texture input = {0}, output = {0};
    if (pass->preparation) {
        const struct pl_hook_texture *tex = prepared_texture(pass, out_w, out_h, fmt, comps);
        if (!tex)
            goto error;
        input = *tex;
        tex = prepared_texture(pass, out_w, out_h, fmt, comps);
        if (!tex)
            goto error;
        output = *tex;
        if (!pass->preparation->executing)
            input.texture = output.texture = NULL;
    } else {
        input.texture = get_fbo(pass, out_w, out_h, fmt, comps, PL_DEBUG_TAG);
        output.texture = get_fbo(pass, out_w, out_h, fmt, comps, PL_DEBUG_TAG);
        if (!input.texture || !output.texture)
            goto error;
        input.params = input.texture->params;
        output.params = output.texture->params;
    }
    edpars.input_tex = input.texture;
    edpars.output_tex = output.texture;
    edpars.input_texture = &input.params;
    edpars.output_texture = &output.params;

    pl_shader dsh = pass_shader(pass, false);
    if (!pl_shader_error_diffusion(dsh, &edpars)) {
        pl_dispatch_abort(rr->dp, &dsh);
        goto error;
    }

    // Everything was okay, run the shaders
    struct pl_dispatch_params dispatch = { .shader = sh, .target = input.texture };
    bool ok = pass->preparation
        ? prepared_finish(pass->preparation, rr->dp, &dispatch, &input.params) == PL_DISPATCH_OK
        : pl_dispatch_finish(rr->dp, &dispatch);

    if (ok) {
        struct pl_dispatch_compute_params compute = {
            .shader = &dsh,
            .dispatch_size = {1, 1, 1},
        };
        ok = pass->preparation
            ? prepared_compute(pass->preparation, rr->dp, &compute) == PL_DISPATCH_OK
            : pl_dispatch_compute(rr->dp, &compute);
    }

    *sh = pass_shader(pass, false);
    pl_shader_sample_direct(*sh, pl_sample_src(
        .tex = ok ? output.texture : input.texture,
        .texture = ok ? &output.params : &input.params,
    ));
    return ok;

error:
    rr->errors |= PL_RENDER_ERR_ERROR_DIFFUSION;
    return false;
}

static struct pl_hook_texture pass_blur(struct pass_state *pass,
                        struct pl_hook_texture src_tex, int comps,
                        float radius)
{
    pl_renderer rr = pass->rr;
    if (radius <= 0.0f || (src_tex.params.w == 1 && src_tex.params.h == 1))
        return src_tex;

    #define MAX_BLUR_PASSES 10
    struct pl_hook_texture tmp[MAX_BLUR_PASSES+1] = {0};
    ident_t pos, tex;

    const float a_min = 1.0, a_max = 1.8;
    int passes = ceilf(logf(1.0 + radius * radius / (a_max * a_max)) / logf(4.0f));
    passes = PL_CLAMP(passes, 2, MAX_BLUR_PASSES);

    float offset = radius / sqrtf(powf(4, passes) - 1.0f);
    if (offset < a_min && passes > 2)
        offset = radius / sqrtf(powf(4, --passes) - 1.0f);
    if (offset > a_max && passes < MAX_BLUR_PASSES)
        offset = radius / sqrtf(powf(4, ++passes) - 1.0f);

    int w = src_tex.params.w;
    int h = src_tex.params.h;
    for (int i = 0; i < passes + 1; i++) {
        if (pass->preparation) {
            const struct pl_hook_texture *intermediate = prepared_texture(pass, w, h, NULL, comps);
            if (!intermediate)
                goto error;
            tmp[i] = *intermediate;
            if (!pass->preparation->executing)
                tmp[i].texture = NULL;
        } else {
            tmp[i].texture = get_fbo(pass, w, h, NULL, comps, PL_DEBUG_TAG);
            if (!tmp[i].texture)
                goto error;
            tmp[i].params = tmp[i].texture->params;
        }
        if (w == 1 && h == 1) {
            passes = i;
            break;
        }
        w = PL_MAX(w / 2, 1);
        h = PL_MAX(h / 2, 1);
    }

    struct pl_hook_texture prev = src_tex;
    w = prev.params.w;
    h = prev.params.h;

    for (int i = 0; i < passes; i++) {
        pl_shader sh = pass_shader(pass, false);
        sh_describef(sh, "blur downscale pass %d", i+1);
        sh->output = PL_SHADER_SIG_COLOR;

        tex = sh_bind_metadata(sh, prev.texture, &prev.params, PL_SAMPLER_NORMAL,
                      PL_TEX_ADDRESS_MIRROR, PL_TEX_SAMPLE_LINEAR,
                      "prev", NULL, &pos, NULL);
        if (!tex)
            goto error;


    #pragma GLSL /* pass_blur */                                                \
        vec4 color;                                                             \
        {                                                                       \
            vec2 step = vec2(${float: offset / w}, ${float: offset / h});       \
            color  = textureLod($tex, $pos, 0.0) * 4.0;                         \
            color += textureLod($tex, $pos - step, 0.0);                        \
            color += textureLod($tex, $pos + step, 0.0);                        \
            color += textureLod($tex, $pos - vec2(step.x, -step.y), 0.0);       \
            color += textureLod($tex, $pos + vec2(step.x, -step.y), 0.0);       \
            color /= 8.0;                                                       \
        }

        struct pl_dispatch_params dispatch = {
            .shader = &sh,
            .target = tmp[i+1].texture,
        };
        bool ok = pass->preparation
            ? prepared_finish(pass->preparation, rr->dp, &dispatch, &tmp[i+1].params) == PL_DISPATCH_OK
            : pl_dispatch_finish(rr->dp, &dispatch);
        if (!ok)
            goto error;

        prev = tmp[i+1];
        w = prev.params.w;
        h = prev.params.h;
    }

    if (w == 1 && h == 1)
        return prev; // upscaling won't change result

    for (int i = passes - 1; i >= 0; i--) {
        pl_shader sh = pass_shader(pass, false);
        sh_describef(sh, "blur upscale pass %d", passes - i);
        sh->output = PL_SHADER_SIG_COLOR;

        tex = sh_bind_metadata(sh, prev.texture, &prev.params, PL_SAMPLER_NORMAL,
                      PL_TEX_ADDRESS_MIRROR, PL_TEX_SAMPLE_LINEAR,
                      "prev", NULL, &pos, NULL);
        if (!tex)
            goto error;


    #pragma GLSL /* pass_blur */                                                \
        vec4 color;                                                             \
        {                                                                       \
            vec2 step = vec2(${float: offset / w}, ${float: offset / h});       \
            vec2 step2 = step + step;                                           \
            color  = textureLod($tex, $pos - vec2(step2.x, 0.0), 0.0);          \
            color += textureLod($tex, $pos + vec2(step2.x, 0.0), 0.0);          \
            color += textureLod($tex, $pos - vec2(0.0, step2.y), 0.0);          \
            color += textureLod($tex, $pos + vec2(0.0, step2.y), 0.0);          \
            color += textureLod($tex, $pos + vec2(-step.x, -step.y), 0.0) * 2.0;\
            color += textureLod($tex, $pos + vec2( step.x, -step.y), 0.0) * 2.0;\
            color += textureLod($tex, $pos + vec2(-step.x,  step.y), 0.0) * 2.0;\
            color += textureLod($tex, $pos + vec2( step.x,  step.y), 0.0) * 2.0;\
            color /= 12.0;                                                      \
        }

        struct pl_dispatch_params dispatch = {
            .shader = &sh,
            .target = tmp[i].texture,
        };
        bool ok = pass->preparation
            ? prepared_finish(pass->preparation, rr->dp, &dispatch, &tmp[i].params) == PL_DISPATCH_OK
            : pl_dispatch_finish(rr->dp, &dispatch);
        if (!ok)
            goto error;

        prev = tmp[i];
        w = prev.params.w;
        h = prev.params.h;
    }

    return prev;

error:
    rr->errors |= PL_RENDER_ERR_BLUR;
    return (struct pl_hook_texture) {0};
}

#define CLEAR_COL(params)                                                       \
    (float[4]) {                                                                \
        (params)->background_color[0],                                          \
        (params)->background_color[1],                                          \
        (params)->background_color[2],                                          \
        1.0 - (params)->background_transparency,                                \
    }

static uint8_t plane_comps(const struct pl_plane *plane,
                           const struct pl_render_params *params)
{
    uint8_t comps = 0;
    for (int c = 0; c < plane->components; c++) {
        if (plane->component_mapping[c] < 0)
            continue;
        comps |= 1 << plane->component_mapping[c];
    }
    if (params->blend_params) /* preserve alpha if blending */
        comps |= 1 << PL_CHANNEL_A;
    return comps;
}

static void frame_clear_tiles(pl_gpu gpu, const struct pl_frame *frame,
                              const float tile_colors[2][3], int tile_size,
                              struct pass_state *pass);

static void clear_target(struct pass_state *pass, const struct pl_hook_texture *background,
                         float bg_scale, const struct pl_render_params *params)
{
    pl_renderer rr = pass->rr;
    const struct pl_frame *target = &pass->target;

    enum pl_clear_mode border = params->border;
    if (params->skip_target_clearing)
        border = PL_CLEAR_SKIP;
    if (border == PL_CLEAR_BLUR && !background)
        border = PL_CLEAR_COLOR;

    switch (border) {
    case PL_CLEAR_COLOR:
        if (!pass->preparation || pass->preparation->executing)
            pl_frame_clear_rgba(rr->gpu, target, CLEAR_COL(params));
        break;
    case PL_CLEAR_TILES:
        frame_clear_tiles(rr->gpu, target, params->tile_colors, params->tile_size, pass);
        break;
    case PL_CLEAR_BLUR:
        for (int p = 0; p < target->num_planes; p++) {
            const struct pl_plane *plane = &target->planes[p];
            pl_shader sh = pass_shader(pass, false);
            sh->output_w = plane->texture->params.w;
            sh->output_h = plane->texture->params.h;

            if (pass->rotation % PL_ROTATION_180 == PL_ROTATION_90) {
                PL_SWAP(sh->output_w, sh->output_h);
                sh->transpose = true;
            }

            pl_rect2df rect = pass->img.rect;
            pl_rect2df_aspect_set(&rect, (float) sh->output_w / sh->output_h, 0.0);
            if (pass->dst_rect.x1 < pass->dst_rect.x0)
                PL_SWAP(rect.x0, rect.x1);
            if (pass->dst_rect.y1 < pass->dst_rect.y0)
                PL_SWAP(rect.y0, rect.y1);

            sh_describe(sh, "draw border");
            pl_shader_sample_direct(sh, pl_sample_src(
                .tex  = background->texture,
                .texture = &background->params,
                .rect = rect,
            ));

            GLSL("color.%s *= vec%d(1.0 / "$"); \n",
                 params->blend_params ? "rgb" : "rgba",
                 params->blend_params ? 3 : 4,
                 SH_FLOAT(bg_scale));

            swizzle_color(sh, plane->components, plane->component_mapping,
                          params->blend_params, &target->repr,
                          plane->texture->params.format);

            struct pl_dispatch_params dispatch = {
                .shader         = &sh,
                .target         = plane->texture,
                .blend_params   = params->blend_params,
            };
            if (pass->preparation)
                prepared_finish(pass->preparation, rr->dp, &dispatch, NULL);
            else
                pl_dispatch_finish(rr->dp, &dispatch);
        }
        break;
    case PL_CLEAR_SKIP: break;
    case PL_CLEAR_MODE_COUNT: pl_unreachable();
    }
}

static void translate_srgb_color(float out_color[3], const float in_color[3],
                                 const struct pl_color_space *csp)
{
    struct pl_color_space srgb = pl_color_space_srgb;

    const struct pl_raw_primaries *src_prim = pl_raw_primaries_get(srgb.primaries);
    const struct pl_raw_primaries *dst_prim = pl_raw_primaries_get(csp->primaries);

    switch (csp->transfer) {
    case PL_COLOR_TRC_BT_1886:
    case PL_COLOR_TRC_SRGB:
    case PL_COLOR_TRC_GAMMA22:
        // Re-use input transfer curve to avoid small adaptations
        srgb.transfer = csp->transfer;
        srgb.hdr.min_luma = csp->hdr.min_luma;
        break;
    default:
        // In all other cases, use infinite contrast sRGB, to avoid unwanted
        // black level changes
        srgb.hdr.min_luma = PL_COLOR_HDR_BLACK;
        break;
    }

    // The colors are display-referred, so on SDR targets map sRGB white onto
    // the target white, regardless of the target's absolute luminance
    if (!pl_color_transfer_is_hdr(csp->transfer))
        srgb.hdr.max_luma = csp->hdr.max_luma;

    memcpy(out_color, in_color, sizeof(float[3]));
    pl_color_linearize(&srgb, out_color);
    pl_matrix3x3 tr = pl_get_color_mapping_matrix(src_prim, dst_prim,
                                                  PL_INTENT_RELATIVE_COLORIMETRIC);
    pl_matrix3x3_apply(&tr, out_color);
    pl_color_delinearize(csp, out_color);
}

static bool pass_output_target(struct pass_state *pass)
{
    const struct pl_render_params *params = pass->params;
    const struct pl_frame *image = &pass->image;
    const struct pl_frame *target = &pass->target;
    const struct pl_plane *ref = &target->planes[pass->dst_ref];
    pl_renderer rr = pass->rr;

    struct img *img = &pass->img;

    // Source overlays belong to the source image, before display calibration.
    // Cached sources already contain them; direct rendering needs the same
    // linear composition before entering the common output finishing stage.
    bool source_overlays_cached = pass->info.stage == PL_RENDER_STAGE_BLEND;
    if (!source_overlays_cached && image->num_overlays && linear_mixer_input(params)) {
        img->fmt = cache_format(pass);
        if (!img->fmt) {
            PL_ERR(rr, "Linear source overlays require a floating-point texture");
            return false;
        }
        pl_shader_set_alpha(img_sh(pass, img), &img->repr, PL_ALPHA_PREMULTIPLIED);
        struct pl_sample_src source = {0};
        if (!img_source(pass, img, &source))
            return false;
        draw_cached_overlays(pass, source.tex,
                             source.tex ? &source.tex->params : source.texture);
        source_overlays_cached = true;
    }
    if (linear_mixer_input(params) && !pass_finish_colors(pass, NULL, NULL))
        return false;

    bool need_clear = pl_frame_is_cropped(target);
    struct pl_hook_texture border_tex = {0};
    if (need_clear && params->border == PL_CLEAR_BLUR &&
        !(rr->errors & PL_RENDER_ERR_BLUR))
    {
        struct pl_sample_src src = {0};
        if (!img_source(pass, img, &src)) {
            PL_ERR(rr, "Output requires blurred borders, but FBOs are "
                "unavailable. This combination is unsupported.");
            return false;
        }

        struct pl_hook_texture tex = {
            .texture = src.tex,
            .params = src.tex ? src.tex->params : *src.texture,
        };
        border_tex = pass_blur(pass, tex, img->comps, params->blur_radius);
        if (!border_tex.params.format) {
            PL_ERR(rr, "Failed to generate blurred borders.");
            return false;
        }
    }

    if (params->corner_rounding > 0.0f) {
        const float out_w2 = fabsf(pl_rect_w(target->crop)) / 2.0f;
        const float out_h2 = fabsf(pl_rect_h(target->crop)) / 2.0f;
        const float radius = fminf(params->corner_rounding, 1.0f) *
                             fminf(out_w2, out_h2);
        const struct pl_rect2df relpos = {
            .x0 = -out_w2, .y0 = -out_h2,
            .x1 =  out_w2, .y1 =  out_h2,
        };

        pl_shader sh = img_sh(pass, img);
        if (!sh)
            return false;
        GLSL("float radius = "$";                           \n"
             "vec2 size2 = vec2("$", "$");                  \n"
             "vec2 relpos = "$";                            \n"
             "vec2 rd = abs(relpos) - size2 + vec2(radius); \n"
             "float rdist = length(max(rd, 0.0)) - radius;  \n"
             "float border = smoothstep(2.0f, 0.0f, rdist); \n",
             SH_FLOAT_DYN(radius),
             SH_FLOAT_DYN(out_w2), SH_FLOAT_DYN(out_h2),
             sh_attr_vec2(sh, "relpos", &relpos));

        switch (img->repr.alpha) {
        case PL_ALPHA_UNKNOWN:
        case PL_ALPHA_NONE:
            GLSL("color.a = border; \n");
            img->repr.alpha = PL_ALPHA_INDEPENDENT;
            img->comps = 4;
            break;
        case PL_ALPHA_INDEPENDENT:
            GLSL("color.a *= border; \n");
            break;
        case PL_ALPHA_PREMULTIPLIED:
            GLSL("color *= border; \n");
            break;
        case PL_ALPHA_MODE_COUNT:
            pl_unreachable();
        }
    }

    pl_rect2d dst_rect = pass->dst_rect;
    if (params->distort_params) {
        struct pl_distort_params dpars = *params->distort_params;
        if (dpars.alpha_mode) {
            pl_shader_set_alpha(img_sh(pass, img), &img->repr, dpars.alpha_mode);
            img->repr.alpha = dpars.alpha_mode;
            img->comps = 4;
        }
        struct pl_sample_src src = {0};
        if (!img_source(pass, img, &src))
            return false;
        // Expand canvas to fit result of distortion
        const float ar = pl_rect2df_aspect(&target->crop);
        const float sx = fminf(ar, 1.0f);
        const float sy = fminf(1.0f / ar, 1.0f);
        pl_rect2df bb = pl_transform2x2_bounds(&dpars.transform, &(pl_rect2df) {
            .x0 = -sx, .x1 = sx,
            .y0 = -sy, .y1 = sy,
        });

        // Clamp to output size and adjust as needed when constraining output
        pl_rect2df tmp = target->crop;
        pl_rect2df_stretch(&tmp, pl_rect_w(bb) / (2*sx), pl_rect_h(bb) / (2*sy));
        const float tmp_w = pl_rect_w(tmp), tmp_h = pl_rect_h(tmp);
        int canvas_w = ref->texture->params.w,
            canvas_h = ref->texture->params.h;
        if (pass->rotation % PL_ROTATION_180 == PL_ROTATION_90)
            PL_SWAP(canvas_w, canvas_h);
        tmp.x0 = PL_CLAMP(tmp.x0, 0.0f, canvas_w);
        tmp.x1 = PL_CLAMP(tmp.x1, 0.0f, canvas_w);
        tmp.y0 = PL_CLAMP(tmp.y0, 0.0f, canvas_h);
        tmp.y1 = PL_CLAMP(tmp.y1, 0.0f, canvas_h);
        if (dpars.constrain) {
            const float rx = pl_rect_w(tmp) / tmp_w;
            const float ry = pl_rect_h(tmp) / tmp_h;
            pl_rect2df_stretch(&tmp, fminf(ry / rx, 1.0f), fminf(rx / ry, 1.0f));
        }
        dst_rect.x0 = roundf(tmp.x0);
        dst_rect.x1 = roundf(tmp.x1);
        dst_rect.y0 = roundf(tmp.y0);
        dst_rect.y1 = roundf(tmp.y1);
        dpars.unscaled = true;
        img->w = abs(pl_rect_w(dst_rect));
        img->h = abs(pl_rect_h(dst_rect));
        img->tex = NULL;
        img->prepared_tex = NULL;
        img->sh = pass_shader(pass, false);
        dpars.texture = src.texture;
        pl_shader_distort(img->sh, src.tex, img->w, img->h, &dpars);
    }

    pass_hook(pass, img, PL_HOOK_PRE_OUTPUT);
    pl_shader sh = img_sh(pass, img);
    if (!sh)
        return false;

    enum pl_clear_mode background = params->background;
    if (params->blend_against_tiles)
        background = PL_CLEAR_TILES;
    else if (params->skip_target_clearing)
        background = PL_CLEAR_SKIP;

    /* Avoid unnecessary round trip through premultiplied alpha */
    bool has_alpha = target->repr.alpha != PL_ALPHA_NONE || params->blend_params;
    if (params->background_transparency >= 1.0 && has_alpha)
        background = PL_CLEAR_SKIP;

    bool need_blend = background != PL_CLEAR_SKIP || !has_alpha;
    if (img->comps == 4 && need_blend) {
        pl_shader_set_alpha(sh, &img->repr, PL_ALPHA_PREMULTIPLIED);

        // Snap alpha value to 0 or 1 when it's close. This avoids blending in
        // tiles/noise when alpha value is not exact value, due to resampling.
        if (background == PL_CLEAR_COLOR || background == PL_CLEAR_TILES) {
            const float eps = 1.0f / 1024.0f; // one fp16 ULP near unity
            GLSL("color.a = mix(color.a * step("$", color.a), 1.0, "
                 "              step("$", color.a)); \n",
                 SH_FLOAT(eps), SH_FLOAT(1.0f - eps));
        }

        switch (background) {
        case PL_CLEAR_COLOR:;
            float bg_color[3];
            translate_srgb_color(bg_color, params->background_color, &target->color);
            GLSL("color += (1.0 - color.a) * vec4("$", "$", "$", "$"); \n",
                 SH_FLOAT(bg_color[0]),
                 SH_FLOAT(bg_color[1]),
                 SH_FLOAT(bg_color[2]),
                 SH_FLOAT(1.0 - params->background_transparency));
            if (!params->background_transparency || !has_alpha) {
                img->repr.alpha = PL_ALPHA_NONE;
                img->comps = 3;
            }
            break;
        case PL_CLEAR_TILES:;
            static const float zero[2][3] = {0};
            float color[2][3];
            if (memcmp(params->tile_colors, zero, sizeof(zero)) == 0) {
                translate_srgb_color(color[0], pl_render_default_params.tile_colors[0], &target->color);
                translate_srgb_color(color[1], pl_render_default_params.tile_colors[1], &target->color);
            } else {
                translate_srgb_color(color[0], params->tile_colors[0], &target->color);
                translate_srgb_color(color[1], params->tile_colors[1], &target->color);
            }

            GLSL("vec2 outcoord = gl_FragCoord.xy * "$";                    \n"
                 "bvec2 tile = lessThan(fract(outcoord), vec2(0.5));        \n"
                 "vec3 tile_color = tile.x == tile.y ? vec3("$", "$", "$")  \n"
                 "                                   : vec3("$", "$", "$"); \n"
                 "color.rgb += (1.0 - color.a) * tile_color;                \n"
                 "color.a = 1.0;                                            \n",
                 SH_FLOAT(1.0 / PL_DEF(params->tile_size, pl_render_default_params.tile_size)),
                 SH_FLOAT(color[0][0]), SH_FLOAT(color[0][1]), SH_FLOAT(color[0][2]),
                 SH_FLOAT(color[1][0]), SH_FLOAT(color[1][1]), SH_FLOAT(color[1][2]));
            img->repr.alpha = PL_ALPHA_NONE;
            img->comps = 3;
            break;
        case PL_CLEAR_SKIP: break;
        case PL_CLEAR_BLUR: // invalid for background
        case PL_CLEAR_MODE_COUNT: pl_unreachable();
        }
    }

    // Apply the color scale separately, after encoding is done, to make sure
    // that the intermediate FBO (if any) has the correct precision.
    struct pl_color_repr repr = target->repr;
    float scale = pl_color_repr_normalize(&repr);

    // If the alpha mode is already applied, don't double-apply it
    if (img->repr.alpha == repr.alpha || img->comps < 4) {
        repr.alpha = PL_ALPHA_NONE;
    } else {
        // `pl_shader_encode_color` expects independent alpha
        pl_shader_set_alpha(sh, &img->repr, PL_ALPHA_INDEPENDENT);
    }

    enum pl_lut_type lut_type = guess_frame_lut_type(target, true);
    if (lut_type != PL_LUT_CONVERSION) {
        pl_shader_encode_color(sh, &repr);
        if (repr.sys == PL_COLOR_SYSTEM_XYZ) {
            img->color.transfer = PL_COLOR_TRC_ST428;
            pl_shader_delinearize(sh, &img->color);
        }
    }
    if (lut_type == PL_LUT_NATIVE)
        pl_shader_custom_lut(sh, target->lut, &rr->lut_state[LUT_TARGET]);

    // Rotation handling
    if (pass->rotation % PL_ROTATION_180 == PL_ROTATION_90) {
        PL_SWAP(dst_rect.x0, dst_rect.y0);
        PL_SWAP(dst_rect.x1, dst_rect.y1);
        PL_SWAP(img->w, img->h);
        sh->transpose = true;
    }

    pass_hook(pass, img, PL_HOOK_OUTPUT);
    sh = NULL;
    if (pass->preparation && pass->preparation->result != PL_RENDERER_PREPARE_OK)
        return false;

    bool flipped_x = dst_rect.x1 < dst_rect.x0,
         flipped_y = dst_rect.y1 < dst_rect.y0;

    if (need_clear)
        clear_target(pass, border_tex.params.format ? &border_tex : NULL, scale, params);

    for (int p = 0; p < target->num_planes; p++) {
        const struct pl_plane *plane = &target->planes[p];
        float rx = (float) plane->texture->params.w / ref->texture->params.w,
              ry = (float) plane->texture->params.h / ref->texture->params.h;

        // Only accept integer scaling ratios. This accounts for the fact
        // that fractionally subsampled planes get rounded up to the
        // nearest integer size, which we want to over-render.
        float rrx = rx >= 1 ? roundf(rx) : 1.0 / roundf(1.0 / rx),
              rry = ry >= 1 ? roundf(ry) : 1.0 / roundf(1.0 / ry);
        float sx = plane->shift_x, sy = plane->shift_y;

        pl_rect2df plane_rectf = {
            .x0 = (dst_rect.x0 - sx) * rrx,
            .y0 = (dst_rect.y0 - sy) * rry,
            .x1 = (dst_rect.x1 - sx) * rrx,
            .y1 = (dst_rect.y1 - sy) * rry,
        };

        // Normalize to make the math easier
        pl_rect2df_normalize(&plane_rectf);

        // Round the output rect
        int rx0 = floorf(plane_rectf.x0), ry0 = floorf(plane_rectf.y0),
            rx1 =  ceilf(plane_rectf.x1), ry1 =  ceilf(plane_rectf.y1);

        PL_TRACE(rr, "Subsampled target %d: {%f %f %f %f} -> {%d %d %d %d}",
                 p, plane_rectf.x0, plane_rectf.y0,
                 plane_rectf.x1, plane_rectf.y1,
                 rx0, ry0, rx1, ry1);

        if (target->num_planes > 1) {

            // Planar output, so we need to sample from an intermediate FBO
            struct pl_sample_src src = {
                .new_w      = rx1 - rx0,
                .new_h      = ry1 - ry0,
                .rect = {
                    .x0 = (rx0 - plane_rectf.x0) / rrx,
                    .x1 = (rx1 - plane_rectf.x0) / rrx,
                    .y0 = (ry0 - plane_rectf.y0) / rry,
                    .y1 = (ry1 - plane_rectf.y0) / rry,
                },
                .component_mask = plane_comps(plane, params),
            };

            if (!img_source(pass, img, &src)) {
                PL_ERR(rr, "Output requires multiple planes, but FBOs are "
                       "unavailable. This combination is unsupported.");
                return false;
            }

            PL_TRACE(rr, "Sampling %dx%d img aligned from {%f %f %f %f}",
                     pass->img.w, pass->img.h,
                     src.rect.x0, src.rect.y0,
                     src.rect.x1, src.rect.y1);

            sh = pass_shader(pass, false);
            dispatch_sampler(pass, sh, &rr->samplers_dst[p], SAMPLER_PLANE,
                             &plane->texture->params, &src, PL_SAMPLER_NONE);

        } else {

            // Single plane, so we can directly re-use the img shader unless
            // it's incompatible with the FBO capabilities
            pl_shader plane_sh = img_sh(pass, img);
            if (!plane_sh)
                return false;
            bool is_comp = pl_shader_is_compute(plane_sh);
            if (is_comp && !plane->texture->params.storable) {
                struct pl_sample_src intermediate = {0};
                if (!img_source(pass, img, &intermediate)) {
                    PL_ERR(rr, "Rendering requires compute shaders, but output "
                           "is not storable, and FBOs are unavailable. This "
                           "combination is unsupported.");
                    return false;
                }
            }

            sh = img_sh(pass, img);
            if (!sh)
                return false;
            img->sh = NULL;

        }

        // Ignore dithering for > 16-bit outputs by default, since it makes
        // little sense to do so (and probably just adds errors)
        int depth = target->repr.bits.color_depth, applied_dither = 0;
        if (depth && (depth < 16 || params->force_dither)) {
            if (pass_error_diffusion(pass, &sh, depth, plane->components,
                                     rx1 - rx0, ry1 - ry0))
            {
                applied_dither = depth;
            } else if (params->dither_params) {
                struct pl_dither_params dparams = *params->dither_params;
                if (!params->disable_dither_gamma_correction)
                    dparams.transfer = target->color.transfer;
                pl_shader_dither(sh, depth, &rr->dither_state, &dparams);
                applied_dither = depth;
            }
        }

        if ((!pass->preparation || pass->preparation->executing) &&
            applied_dither != rr->prev_dither) {
            if (applied_dither) {
                PL_INFO(rr, "Dithering to %d bit depth", applied_dither);
            } else {
                PL_INFO(rr, "Dithering disabled");
            }
            rr->prev_dither = applied_dither;
        }

        enum pl_fmt_type type = plane->texture->params.format->type;
        const int sample_depth = PL_DEF(target->repr.bits.sample_depth,
                                        target->repr.bits.color_depth);

        if (sample_depth && type != PL_FMT_FLOAT) {
            const char *comps = params->blend_params ? "rgb" : "rgba";
            const int bit_shift = target->repr.bits.bit_shift;

            // Snap MSB-aligned formats (e.g. P010) to the sample grid, so the unused
            // low bits are zero instead of carrying sub-LSB error. Note that
            // SNORM normalizes to [-1, 1], so we subtract one bit
            const bool snorm = plane->texture->params.format->type == PL_FMT_SNORM;
            const float grid = ((1ull << (sample_depth - snorm)) - 1) /
                                (float) (1ull << bit_shift);
            GLSL("color.%s = round(color.%s * "$") * "$"; \n",
                 comps, comps, SH_FLOAT(grid / scale), SH_FLOAT(1.0f / grid));
        }

        swizzle_color(sh, plane->components, plane->component_mapping,
                      params->blend_params, &target->repr,
                      plane->texture->params.format);

        pl_rect2d plane_rect = {
            .x0 = flipped_x ? rx1 : rx0,
            .x1 = flipped_x ? rx0 : rx1,
            .y0 = flipped_y ? ry1 : ry0,
            .y1 = flipped_y ? ry0 : ry1,
        };

        pl_transform2x2 tscale = {
            .mat = {{{ rrx, 0.0 }, { 0.0, rry }}},
            .c = { -sx, -sy },
        };

        if (plane->flipped) {
            int plane_h = rry * ref->texture->params.h;
            plane_rect.y0 = plane_h - plane_rect.y0;
            plane_rect.y1 = plane_h - plane_rect.y1;
            tscale.mat.m[1][1] = -tscale.mat.m[1][1];
            tscale.c[1] += plane->texture->params.h;
        }

        struct pl_dispatch_params dispatch = {
            .shader = &sh,
            .target = plane->texture,
            .blend_params = params->blend_params,
            .rect = plane_rect,
        };
        bool ok = pass->preparation
            ? prepared_finish(pass->preparation, rr->dp, &dispatch, NULL) == PL_DISPATCH_OK
            : pl_dispatch_finish(rr->dp, &dispatch);

        if (!ok)
            return false;

        if (!source_overlays_cached) {
            draw_overlays(pass, plane->texture, NULL, plane->components,
                          plane->component_mapping, image->overlays,
                          image->num_overlays, target->color, target->repr, true,
                          &tscale);
        }

        draw_overlays(pass, plane->texture, NULL, plane->components,
                      plane->component_mapping, target->overlays,
                      target->num_overlays, target->color, target->repr, true,
                      &tscale);
    }

    *img = (struct img) {0};
    return true;
}

#define require(expr) pl_require(rr, expr)
#define validate_plane(plane, param)                                            \
  do {                                                                          \
      require((plane).texture);                                                 \
      require((plane).texture->params.param);                                   \
      require((plane).components > 0 && (plane).components <= 4);               \
      for (int c = 0; c < (plane).components; c++) {                            \
          require((plane).component_mapping[c] >= PL_CHANNEL_NONE &&            \
                  (plane).component_mapping[c] <= PL_CHANNEL_A);                \
      }                                                                         \
  } while (0)

#define validate_overlay(overlay)                                               \
  do {                                                                          \
      require((overlay).tex);                                                   \
      require((overlay).tex->params.sampleable);                                \
      require((overlay).num_parts >= 0);                                        \
      for (int n = 0; n < (overlay).num_parts; n++) {                           \
          const struct pl_overlay_part *p = &(overlay).parts[n];                \
          require(pl_rect_w(p->dst) && pl_rect_h(p->dst));                      \
      }                                                                         \
  } while (0)

#define validate_deinterlace_ref(image, ref)                                    \
  do {                                                                          \
      require((image)->num_planes == (ref)->num_planes);                        \
      const struct pl_tex_params *imgp, *refp;                                  \
      for (int p = 0; p < (image)->num_planes; p++) {                           \
          validate_plane((ref)->planes[p], sampleable);                         \
          imgp = &(image)->planes[p].texture->params;                           \
          refp = &(ref)->planes[p].texture->params;                             \
          require(imgp->w == refp->w);                                          \
          require(imgp->h == refp->h);                                          \
          require(imgp->format->num_components == refp->format->num_components);\
      }                                                                         \
  } while (0)

// Perform some basic validity checks on incoming structs to help catch invalid
// API usage. This is not an exhaustive check. In particular, enums are not
// bounds checked. This is because most functions accepting enums already
// abort() in the default case, and because it's not the intent of this check
// to catch all instances of memory corruption - just common logic bugs.
static bool validate_structs(pl_renderer rr,
                             const struct pl_frame *image,
                             const struct pl_frame *target)
{
    // Rendering to/from a frame with no planes is technically allowed, but so
    // pointless that it's more likely to be a user error worth catching.
    require(target->num_planes > 0 && target->num_planes <= PL_MAX_PLANES);
    for (int i = 0; i < target->num_planes; i++)
        validate_plane(target->planes[i], renderable);
    require(!pl_rect_w(target->crop) == !pl_rect_h(target->crop));
    require(target->num_overlays >= 0);
    for (int i = 0; i < target->num_overlays; i++)
        validate_overlay(target->overlays[i]);

    if (!image)
        return true;

    require(image->num_planes > 0 && image->num_planes <= PL_MAX_PLANES);
    for (int i = 0; i < image->num_planes; i++)
        validate_plane(image->planes[i], sampleable);
    require(!pl_rect_w(image->crop) == !pl_rect_h(image->crop));
    require(image->num_overlays >= 0);
    for (int i = 0; i < image->num_overlays; i++)
        validate_overlay(image->overlays[i]);

    if (image->field != PL_FIELD_NONE) {
        require(image->first_field != PL_FIELD_NONE);
        if (image->prev)
            validate_deinterlace_ref(image, image->prev);
        if (image->next)
            validate_deinterlace_ref(image, image->next);
    }

    return true;

error:
    return false;
}

// returns index
static int frame_ref(const struct pl_frame *frame)
{
    pl_assert(frame->num_planes);
    for (int i = 0; i < frame->num_planes; i++) {
        switch (detect_plane_type(&frame->planes[i], &frame->repr)) {
        case PLANE_RGB:
        case PLANE_LUMA:
        case PLANE_XYZ:
            return i;
        case PLANE_CHROMA:
        case PLANE_ALPHA:
            continue;
        case PLANE_INVALID:
            pl_unreachable();
        }
    }

    return 0;
}

static void fix_refs_and_rects(struct pass_state *pass)
{
    struct pl_frame *target = &pass->target;
    pl_rect2df *dst = &target->crop;
    pass->dst_ref = frame_ref(target);
    pl_tex dst_ref = target->planes[pass->dst_ref].texture;
    int dst_w = dst_ref->params.w, dst_h = dst_ref->params.h;

    if ((!dst->x0 && !dst->x1) || (!dst->y0 && !dst->y1)) {
        dst->x1 = dst_w;
        dst->y1 = dst_h;
    }

    if (pass->src_ref < 0) {
        // Simplified version of the below code which only rounds the target
        // rect but doesn't retroactively apply the crop to the image
        pass->rotation = pl_rotation_normalize(-target->rotation);
        pl_rect2df_rotate(dst, -pass->rotation);
        if (pass->rotation % PL_ROTATION_180 == PL_ROTATION_90)
            PL_SWAP(dst_w, dst_h);

        *dst = (pl_rect2df) {
            .x0 = roundf(PL_CLAMP(dst->x0, 0.0, dst_w)),
            .y0 = roundf(PL_CLAMP(dst->y0, 0.0, dst_h)),
            .x1 = roundf(PL_CLAMP(dst->x1, 0.0, dst_w)),
            .y1 = roundf(PL_CLAMP(dst->y1, 0.0, dst_h)),
        };

        pass->dst_rect = (pl_rect2d) {
            dst->x0, dst->y0, dst->x1, dst->y1,
        };

        return;
    }

    struct pl_frame *image = &pass->image;
    pl_rect2df *src = &image->crop;
    pass->src_ref = frame_ref(image);
    pl_tex src_ref = image->planes[pass->src_ref].texture;

    if ((!src->x0 && !src->x1) || (!src->y0 && !src->y1)) {
        src->x1 = src_ref->params.w;
        src->y1 = src_ref->params.h;
    };

    // Compute end-to-end rotation
    pass->rotation = pl_rotation_normalize(image->rotation - target->rotation);
    pl_rect2df_rotate(dst, -pass->rotation); // normalize by counter-rotating
    if (pass->rotation % PL_ROTATION_180 == PL_ROTATION_90)
        PL_SWAP(dst_w, dst_h);

    // Keep track of whether the end-to-end rendering is flipped
    bool flipped_x = (src->x0 > src->x1) != (dst->x0 > dst->x1),
         flipped_y = (src->y0 > src->y1) != (dst->y0 > dst->y1);

    // Normalize both rects to make the math easier
    pl_rect2df_normalize(src);
    pl_rect2df_normalize(dst);

    // Round the output rect and clip it to the framebuffer dimensions
    float rx0 = roundf(PL_CLAMP(dst->x0, 0.0, dst_w)),
          ry0 = roundf(PL_CLAMP(dst->y0, 0.0, dst_h)),
          rx1 = roundf(PL_CLAMP(dst->x1, 0.0, dst_w)),
          ry1 = roundf(PL_CLAMP(dst->y1, 0.0, dst_h));

    // Adjust the src rect corresponding to the rounded crop
    float scale_x = pl_rect_w(*src) / pl_rect_w(*dst),
          scale_y = pl_rect_h(*src) / pl_rect_h(*dst),
          base_x = src->x0,
          base_y = src->y0;

    src->x0 = base_x + (rx0 - dst->x0) * scale_x;
    src->x1 = base_x + (rx1 - dst->x0) * scale_x;
    src->y0 = base_y + (ry0 - dst->y0) * scale_y;
    src->y1 = base_y + (ry1 - dst->y0) * scale_y;

    // Update dst_rect to the rounded values and re-apply flip if needed. We
    // always do this in the `dst` rather than the `src`` because this allows
    // e.g. polar sampling compute shaders to work.
    *dst = (pl_rect2df) {
        .x0 = flipped_x ? rx1 : rx0,
        .y0 = flipped_y ? ry1 : ry0,
        .x1 = flipped_x ? rx0 : rx1,
        .y1 = flipped_y ? ry0 : ry1,
    };

    // Copies of the above, for convenience
    pass->ref_rect = *src;
    pass->dst_rect = (pl_rect2d) {
        dst->x0, dst->y0, dst->x1, dst->y1,
    };
}

static void fix_frame(struct pl_frame *frame)
{
    pl_tex tex = frame->planes[frame_ref(frame)].texture;

    if (frame->repr.sys == PL_COLOR_SYSTEM_XYZ) {
        // XYZ is implicity converted to linear DCI-P3 in pl_color_repr_decode
        frame->color.primaries = PL_COLOR_PRIM_DCI_P3;
        frame->color.transfer = PL_COLOR_TRC_ST428;
    }

    // If the primaries are not known, guess them based on the resolution
    if (tex && !frame->color.primaries)
        frame->color.primaries = pl_color_primaries_guess(tex->params.w, tex->params.h);

    bool has_alpha = false;
    for (int p = 0; p < frame->num_planes; p++) {
        for (int c = 0; c < frame->planes[p].components; c++)
            has_alpha |= frame->planes[p].component_mapping[c] == PL_CHANNEL_A;
    }

    if (!has_alpha)
        frame->repr.alpha = PL_ALPHA_NONE;

    // For UNORM formats, we can infer the sampled bit depth from the texture
    // itself. This is ignored for other format types, because the logic
    // doesn't really work out for them anyways, and it's best not to do
    // anything too crazy unless the user provides explicit details.
    struct pl_bit_encoding *bits = &frame->repr.bits;
    if (!bits->sample_depth && tex && tex->params.format->type == PL_FMT_UNORM) {
        // Just assume the first component's depth is canonical. This works in
        // practice, since for cases like rgb565 we want to use the lower depth
        // anyway. Plus, every format has at least one component.
        bits->sample_depth = tex->params.format->component_depth[0];

        // If we don't know the color depth, assume it spans the full range of
        // the texture. Otherwise, clamp it to the texture depth.
        bits->color_depth = PL_DEF(bits->color_depth, bits->sample_depth);
        bits->color_depth = PL_MIN(bits->color_depth, bits->sample_depth);

        // If the texture depth is higher than the known color depth, assume
        // the colors were left-shifted.
        bits->bit_shift += bits->sample_depth - bits->color_depth;
    }
}

static bool acquire_frame(struct pass_state *pass, struct pl_frame *frame,
                          bool *acquired)
{
    if (!frame || !frame->acquire || *acquired)
        return true;

    *acquired = true;
    return frame->acquire(pass->rr->gpu, frame);
}

static void release_frame(struct pass_state *pass, struct pl_frame *frame,
                          bool *acquired)
{
    if (frame && frame->release && *acquired)
        frame->release(pass->rr->gpu, frame);
    *acquired = false;
}

static void pass_uninit(struct pass_state *pass)
{
    pl_renderer rr = pass->rr;
    // Dispatch callbacks borrow this stack frame. Clear them before it dies,
    // including empty/failed renders which may dispatch before pass_begin_frame.
    pl_dispatch_callback(rr->dp, NULL, NULL);
    pl_dispatch_abort(rr->dp, &pass->img.sh);
    release_frame(pass, &pass->enhancement_layer, &pass->acquired.enhancement_layer);
    release_frame(pass, &pass->next, &pass->acquired.next);
    release_frame(pass, &pass->prev, &pass->acquired.prev);
    release_frame(pass, &pass->image, &pass->acquired.image);
    release_frame(pass, &pass->target, &pass->acquired.target);
    pl_free_ptr(&pass->tmp);
}

static void icc_fallback(struct pass_state *pass, struct pl_frame *frame,
                         struct icc_state *fallback)
{
    if (!frame || frame->icc || !frame->profile.data)
        return;

    // Don't re-attempt opening already failed profiles
    if (fallback->error && fallback->error == frame->profile.signature)
        return;

#ifdef PL_HAVE_LCMS
    pl_renderer rr = pass->rr;
    struct pl_icc_params *params = pl_icc_params();
    // When frame max_luma is not set it, default SDR white value is forced.
    // Luminance value encoded in ICC is ignored. Using ICC luminance in our case
    // makes no much sense, as we want to put image at reference white anyway,
    // which likely will be different from ICC luminance.
    if (frame->color.hdr.max_luma > 0.0f)
        params->max_luma = frame->color.hdr.max_luma;
    if (pl_icc_update(rr->log, &fallback->icc, &frame->profile, params)) {
        frame->icc = fallback->icc;
    } else {
        PL_WARN(rr, "Failed opening ICC profile... ignoring");
        fallback->error = frame->profile.signature;
    }
#endif
}

static void pass_fix_frames(struct pass_state *pass)
{
    pl_renderer rr = pass->rr;
    struct pl_frame *image = pass->src_ref < 0 ? NULL : &pass->image;
    struct pl_frame *target = &pass->target;

    fix_refs_and_rects(pass);

    // Fallback for older ICC profile API
    icc_fallback(pass, image,  &rr->icc_fallback[ICC_IMAGE]);
    icc_fallback(pass, target, &rr->icc_fallback[ICC_TARGET]);

    // Force colorspace metadata to ICC profile values, if present
    if (image && image->icc) {
        image->color.primaries = image->icc->containing_primaries;
        image->color.hdr = image->icc->csp.hdr;
        if (image->icc->csp.transfer)
            image->color.transfer = image->icc->csp.transfer;
    }

    if (target->icc) {
        target->color.primaries = target->icc->containing_primaries;
        target->color.hdr = target->icc->csp.hdr;
        if (target->icc->csp.transfer)
            target->color.transfer = target->icc->csp.transfer;
    }

    // Infer the target color space info based on the image's
    if (image) {
        fix_frame(image);
        pl_color_space_infer_map(&image->color, &target->color);
        fix_frame(target); // do this only after infer_map
    } else {
        fix_frame(target);
        pl_color_space_infer(&target->color);
    }

    // Note the different defaults for the image and target, because files
    // are usually independent but windowing systems usually expect
    // premultiplied.
    if (image && image->repr.alpha == PL_ALPHA_UNKNOWN)
        image->repr.alpha = PL_ALPHA_INDEPENDENT;

    if (target->repr.alpha == PL_ALPHA_UNKNOWN)
        target->repr.alpha = PL_ALPHA_PREMULTIPLIED;
}

void pl_frames_infer(pl_renderer rr, struct pl_frame *image,
                     struct pl_frame *target)
{
    struct pass_state pass = {
        .rr     = rr,
        .image  = *image,
        .target = *target,
    };

    pass_fix_frames(&pass);
    *image  = pass.image;
    *target = pass.target;
}

static bool pass_acquire_frames(struct pass_state *pass, bool acquire_image)
{
    struct pl_frame *image = pass->src_ref < 0 ? NULL : &pass->image;
    struct pl_frame *target = &pass->target;

    if (!acquire_frame(pass, target, &pass->acquired.target))
        return false;
    if (acquire_image && image) {
        if (!acquire_frame(pass, image, &pass->acquired.image))
            return false;

        const struct pl_render_params *params = pass->params;
        const struct pl_deinterlace_params *deint = params->deinterlace_params;
        bool needs_refs = image->field != PL_FIELD_NONE && deint &&
                          pl_deinterlace_needs_refs(deint->algo);

        if (image->prev && needs_refs) {
            // Move into local copy so we can acquire/release it
            pass->prev = *image->prev;
            image->prev = &pass->prev;
            if (!acquire_frame(pass, &pass->prev, &pass->acquired.prev))
                return false;
        }
        if (image->next && needs_refs) {
            pass->next = *image->next;
            image->next = &pass->next;
            if (!acquire_frame(pass, &pass->next, &pass->acquired.next))
                return false;
        }
        if (image->enhancement_layer) {
            bool acquire_el = false;
#ifdef PL_HAVE_DOVI
            acquire_el = image->repr.sys == PL_COLOR_SYSTEM_DOLBYVISION &&
                         image->repr.dovi && image->repr.dovi->nlq_active;
#endif
            if (acquire_el) {
                pass->enhancement_layer = *image->enhancement_layer;
                image->enhancement_layer = &pass->enhancement_layer;
                if (!acquire_frame(pass, &pass->enhancement_layer,
                                   &pass->acquired.enhancement_layer))
                    return false;
            } else {
                // EL was attached but won't be composed, drop it.
                image->enhancement_layer = NULL;
            }
        }
    }

    return true;
}

static bool pass_init(struct pass_state *pass, bool acquire_image)
{
    if (!mixer_input_valid(pass->params)) {
        PL_ERR(pass->rr, "Invalid frame mixer input contract (linear RGB requires FBOs and cannot use a conversion LUT)");
        return false;
    }

    if (pass->preparation) {
        if (!validate_structs(pass->rr, pass->src_ref < 0 ? NULL : &pass->image, &pass->target))
            return false;
        find_fbo_format(pass);
        if (linear_mixer_input(pass->params) && (!pass->fbofmt[4] || !cache_format(pass))) {
            PL_ERR(pass->rr, "Linear frame mixer input requires floating-point cache storage");
            return false;
        }
        pass_fix_frames(pass);
        pass->tmp = pl_tmp(NULL);
        return true;
    }
    if (!pass_acquire_frames(pass, acquire_image))
        goto error;
    struct pl_frame *image = pass->src_ref < 0 ? NULL : &pass->image;
    struct pl_frame *target = &pass->target;

    if (!validate_structs(pass->rr, acquire_image ? image : NULL, target))
        goto error;

    find_fbo_format(pass);
    if (linear_mixer_input(pass->params) && (!pass->fbofmt[4] || !cache_format(pass))) {
        PL_ERR(pass->rr, "Linear frame mixer input requires floating-point cache storage");
        goto error;
    }
    pass_fix_frames(pass);

    pass->tmp = pl_tmp(NULL);
    return true;

error:
    pass_uninit(pass);
    return false;
}

static void pass_begin_frame(struct pass_state *pass)
{
    pl_renderer rr = pass->rr;
    const struct pl_render_params *params = pass->params;

    pl_dispatch_callback(rr->dp, pass, info_callback);
    pl_dispatch_reset_frame(rr->dp);

    for (int i = 0; i < params->num_hooks; i++) {
        if (params->hooks[i]->reset)
            params->hooks[i]->reset(params->hooks[i]->priv);
    }

    size_t size = rr->fbos[pass->info.stage].num * sizeof(bool);
    pass->fbos_used = pl_realloc(pass->tmp, pass->fbos_used, size);
    memset(pass->fbos_used, 0, size);
}

static void pass_empty_overlays(struct pass_state *pass)
{
    clear_target(pass, NULL, 0.0f, pass->params);
    if (!pass->target.num_overlays)
        return;

    if (!pass->preparation)
        pass_begin_frame(pass);
    struct pl_frame *target = &pass->target;
    pl_tex ref = target->planes[pass->dst_ref].texture;
    for (int p = 0; p < target->num_planes; p++) {
        const struct pl_plane *plane = &target->planes[p];
        // Math replicated from `pass_output_target`
        float rx = (float) plane->texture->params.w / ref->params.w,
              ry = (float) plane->texture->params.h / ref->params.h;
        float rrx = rx >= 1 ? roundf(rx) : 1.0 / roundf(1.0 / rx),
              rry = ry >= 1 ? roundf(ry) : 1.0 / roundf(1.0 / ry);
        float sx = plane->shift_x, sy = plane->shift_y;

        pl_transform2x2 tscale = {
            .mat = {{{ rrx, 0.0 }, { 0.0, rry }}},
            .c = { -sx, -sy },
        };

        if (plane->flipped) {
            tscale.mat.m[1][1] = -tscale.mat.m[1][1];
            tscale.c[1] += plane->texture->params.h;
        }

        draw_overlays(pass, plane->texture, NULL, plane->components,
                      plane->component_mapping, target->overlays,
                      target->num_overlays, target->color, target->repr, true,
                      &tscale);
    }

}

static bool draw_empty_overlays(pl_renderer rr, const struct pl_frame *ptarget,
                                const struct pl_render_params *params)
{
    struct pass_state pass = {
        .rr = rr, .params = params, .src_ref = -1, .target = *ptarget,
        .info.stage = PL_RENDER_STAGE_BLEND, .info.count = 0,
    };
    if (!pass_init(&pass, false))
        return false;
    pass_empty_overlays(&pass);
    pass_uninit(&pass);
    return true;
}

bool pl_render_image(pl_renderer rr, const struct pl_frame *pimage,
                     const struct pl_frame *ptarget,
                     const struct pl_render_params *params)
{
    params = PL_DEF(params, &pl_render_default_params);
    pl_dispatch_mark_dynamic(rr->dp, params->dynamic_constants);
    pl_dispatch_profile(rr->dp, params->profile);
    if (!pimage)
        return draw_empty_overlays(rr, ptarget, params);

    struct pass_state pass = {
        .rr = rr,
        .params = params,
        .image = *pimage,
        .target = *ptarget,
        .info.stage = PL_RENDER_STAGE_FRAME,
    };

    if (!pass_init(&pass, true))
        return false;

    // No-op (empty crop)
    if (!pl_rect_w(pass.dst_rect) || !pl_rect_h(pass.dst_rect)) {
        pass_uninit(&pass);
        return draw_empty_overlays(rr, ptarget, params);
    }

    pass_begin_frame(&pass);
    if (!pass_read_image(&pass))
        goto error;
    if (!pass_scale_main(&pass))
        goto error;
    if (!pass_prepare_colors(&pass) || !pass_output_target(&pass))
        goto error;

    pass_uninit(&pass);
    return true;

error:
    PL_ERR(rr, "Failed rendering image!");
    pass_uninit(&pass);
    return false;
}

const struct pl_frame *pl_frame_mix_current(const struct pl_frame_mix *mix)
{
    const struct pl_frame *cur = NULL;
    for (int i = 0; i < mix->num_frames; i++) {
        if (mix->timestamps[i] > 0.0f)
            break;
        cur = mix->frames[i];
    }

    return cur;
}

const struct pl_frame *pl_frame_mix_nearest(const struct pl_frame_mix *mix)
{
    if (!mix->num_frames)
        return NULL;

    const struct pl_frame *best = mix->frames[0];
    float best_dist = fabsf(mix->timestamps[0]);
    for (int i = 1; i < mix->num_frames; i++) {
        float dist = fabsf(mix->timestamps[i]);
        if (dist < best_dist) {
            best = mix->frames[i];
            best_dist = dist;
            continue;
        } else {
            break;
        }
    }

    return best;
}

struct params_info {
    uint64_t hash;
    bool trivial;
};

static struct params_info render_params_info(const struct pl_render_params *params_orig)
{
    struct pl_render_params params = *params_orig;
    struct params_info info = {
        .trivial = true,
        .hash = 0,
    };

#define HASH_PTR(ptr, def, ptr_trivial)                                         \
    do {                                                                        \
        if (ptr) {                                                              \
            pl_hash_merge(&info.hash, pl_mem_hash(ptr, sizeof(*ptr)));          \
            info.trivial &= (ptr_trivial);                                      \
            ptr = NULL;                                                         \
        } else if ((def) != NULL) {                                             \
            pl_hash_merge(&info.hash, pl_mem_hash(def, sizeof(*ptr)));          \
        }                                                                       \
    } while (0)

#define HASH_FILTER(scaler)                                                     \
    do {                                                                        \
        if ((scaler == &pl_filter_bilinear || scaler == &pl_filter_nearest) &&  \
            params.skip_anti_aliasing)                                          \
        {                                                                       \
            /* treat as NULL */                                                 \
        } else if (scaler) {                                                    \
            struct pl_filter_config filter = *scaler;                           \
            HASH_PTR(filter.kernel, NULL, false);                               \
            HASH_PTR(filter.window, NULL, false);                               \
            pl_hash_merge(&info.hash, pl_var_hash(filter));                     \
            scaler = NULL;                                                      \
        }                                                                       \
    } while (0)

    HASH_PTR(params.sampler_override, NULL, false);

    HASH_FILTER(params.upscaler);
    HASH_FILTER(params.downscaler);

    HASH_PTR(params.deband_params, NULL, false);
    HASH_PTR(params.sigmoid_params, NULL, false);
    HASH_PTR(params.deinterlace_params, NULL, false);
    HASH_PTR(params.cone_params, NULL, true);
    HASH_PTR(params.icc_params, &pl_icc_default_params, true);
    HASH_PTR(params.color_adjustment, &pl_color_adjustment_neutral, true);
    HASH_PTR(params.color_map_params, &pl_color_map_default_params, true);
    HASH_PTR(params.peak_detect_params, NULL, false);

    // Hash all hooks
    for (int i = 0; i < params.num_hooks; i++) {
        const struct pl_hook *hook = params.hooks[i];
        if (hook->stages == PL_HOOK_OUTPUT)
            continue; // ignore hooks only relevant to pass_output_target
        pl_hash_merge(&info.hash, pl_var_hash(*hook));
        info.trivial = false;
    }
    params.hooks = NULL;

    // Hash the LUT by only looking at the signature
    if (params.lut) {
        pl_hash_merge(&info.hash, params.lut->signature);
        pl_hash_merge(&info.hash, params.lut->interpolation);
        info.trivial = false;
        params.lut = NULL;
    }

#define CLEAR(field) field = (__typeof__(field)) {0}

    // Clear out fields only relevant to pl_render_image_mix
    CLEAR(params.frame_mixer);
    CLEAR(params.preserve_mixing_cache);
    CLEAR(params.skip_caching_single_frame);

    // Clear out fields only relevant to pass_output_target
    CLEAR(params.background);
    CLEAR(params.border);
    CLEAR(params.skip_target_clearing);
    CLEAR(params.blend_against_tiles);
    memset(params.background_color, 0, sizeof(params.background_color));
    CLEAR(params.background_transparency);
    memset(params.tile_colors, 0, sizeof(params.tile_colors));
    CLEAR(params.tile_size);
    CLEAR(params.blend_params);
    CLEAR(params.distort_params);
    CLEAR(params.dither_params);
    CLEAR(params.error_diffusion);
    CLEAR(params.force_dither);
    CLEAR(params.corner_rounding);

    // Clear out other irrelevant fields
    CLEAR(params.dynamic_constants);
    CLEAR(params.info_callback);
    CLEAR(params.info_priv);

    pl_hash_merge(&info.hash, pl_var_hash(params));
    return info;
}

// Shared output builder for cached frame presentation and ordinary mixing.

static bool pass_mix_output(struct pass_state *pass, const struct cached_frame *frames,
                            const float *weights, int fidx, float wsum, int out_w, int out_h)
{
    pl_shader sh = pass_shader(pass, false);
    sh_describef(sh, "frame mixing (%d frame%s)", fidx, fidx > 1 ? "s" : "");
    sh->output = PL_SHADER_SIG_COLOR;
    sh->output_w = out_w;
    sh->output_h = out_h;

    GLSL("vec4 color;                   \n"
         "// pl_render_image_mix        \n"
         "{                             \n");

    // With a single frame there is nothing to mix, so we can skip the
    // linearize/delinearize roundtrip.
    bool mixing = fidx > 1;
    struct pl_color_space mix_csp = cache_color(&pass->target, pass->params);
    if (mixing) {
        mix_csp.transfer = PL_COLOR_TRC_LINEAR;
        GLSL("vec4 mix_color = vec4(0.0); \n");
    }

    int comps = 0;
    for (int i = 0; i < fidx; i++) {
        const struct pl_tex_params *tpars = frames[i].prepared_tex
            ? &frames[i].prepared_tex->params : &frames[i].tex->params;

        // Use linear sampling if desired and possible
        enum pl_tex_sample_mode sample_mode = PL_TEX_SAMPLE_NEAREST;
        if ((tpars->w != out_w || tpars->h != out_h) &&
            (tpars->format->caps & PL_FMT_CAP_LINEAR))
        {
            sample_mode = PL_TEX_SAMPLE_LINEAR;
        }

        ident_t pos, tex = sh_bind_metadata(sh, frames[i].tex, tpars,
            frames[i].prepared_tex ? frames[i].prepared_tex->sampler_type
                                   : frames[i].tex->sampler_type,
            PL_TEX_ADDRESS_CLAMP, sample_mode, "frame", NULL, &pos, NULL);

        GLSL("color = textureLod("$", "$", 0.0); \n", tex, pos);

        // Usually a no-op. Handles mixed-colorspace frames when
        // preserve_mixing_cache spans target changes. ICC diffs ignored.
        struct pl_color_repr frame_repr = frames[i].repr;
        struct pl_color_space frame_csp = frames[i].color;
        // Ignore differences in HDR metadata, which may cause shader or LUT
        // recompilation. Without a preserved cache, frames are re-rendered
        // against the target's current HDR metadata.
        frame_csp.hdr = mix_csp.hdr;
        if (!pl_color_space_equal(&frame_csp, &mix_csp)) {
            pl_shader_set_alpha(sh, &frame_repr, PL_ALPHA_INDEPENDENT);
            pl_shader_color_map_ex(sh, NULL, pl_color_map_args(frame_csp, mix_csp));
        }
        pl_shader_set_alpha(sh, &frame_repr, PL_ALPHA_PREMULTIPLIED);

        if (mixing) {
            float weight = weights[i] / wsum;
            GLSL("mix_color += vec4("$") * color; \n", SH_FLOAT_DYN(weight));
        }
        comps = PL_MAX(comps, frames[i].comps);
    }

    if (mixing)
        GLSL("color = mix_color; \n");
    GLSL("} \n");

    // Dispatch this to the destination
    pass->img = (struct img) {
        .sh = sh,
        .w = out_w,
        .h = out_h,
        .comps = comps,
        .color = mix_csp,
        .rect = { 0, 0, out_w, out_h },
        .repr = {
            .sys = PL_COLOR_SYSTEM_RGB,
            .levels = PL_COLOR_LEVELS_PC,
            .alpha = comps >= 4 ? PL_ALPHA_PREMULTIPLIED : PL_ALPHA_NONE,
        },
    };

    // Completed RGB keeps the existing linear-light blend and target encoding.
    if (!linear_mixer_input(pass->params) && mixing) {
        pass->img.color = pass->target.color;
        pl_shader_set_alpha(sh, &pass->img.repr, PL_ALPHA_INDEPENDENT);
        pl_shader_color_map_ex(sh, NULL,
                               pl_color_map_args(mix_csp, pass->img.color));
    }

    return pass_output_target(pass);
}

static struct pl_filter_config mix_filter(const struct pl_frame_mix *images,
                                          const struct pl_render_params *params)
{
    // Blur frame mixer according to vsync ratio (source / display)
    struct pl_filter_config mixer = {0};
    if (params->frame_mixer) {
        mixer = *params->frame_mixer;
        mixer.blur = PL_DEF(mixer.blur, 1.0);
        for (int i = 1; i < images->num_frames; i++) {
            if (images->timestamps[i] >= 0.0 && images->timestamps[i - 1] < 0) {
                float frame_dur = images->timestamps[i] - images->timestamps[i - 1];
                float sample_dur = PL_MAX(frame_dur, images->vsync_duration);
                if (sample_dur > 1.0f && !params->skip_anti_aliasing)
                    mixer.blur *= sample_dur;
                break;
            }
        }
    }

    return mixer;
}

static bool mix_frame_weight(const struct pl_frame_mix *images,
                             const struct pl_frame *refimg,
                             const struct pl_filter_config *filter,
                             int i, bool single_frame, float *out_weight)
{
    const struct pl_frame *img = images->frames[i];
    float rts = images->timestamps[i];
    struct pl_filter_config mixer = *filter;
    float weight;
    if (single_frame) {

        // Only render the refimg, ignore others
        if (img == refimg) {
            weight = 1.0;
        } else {
            return false;
        }

    // For backwards compatibility, treat !kernel as oversample
    } else if (!mixer.kernel || mixer.kernel == &pl_filter_function_oversample) {

        // Compute the visible interval [rts, end] of this frame
        float end = i+1 < images->num_frames ? images->timestamps[i+1] : INFINITY;
        if (rts > images->vsync_duration || end < 0.0) {
            return false;
        } else {
            rts = PL_MAX(rts, 0.0);
            end = PL_MIN(end, images->vsync_duration);
            pl_assert(end >= rts);
        }

        // Weight is the fraction of vsync interval that frame is visible
        weight = (end - rts) / images->vsync_duration;

        if (weight < (mixer.kernel ? mixer.kernel->params[0] : 0.0f)) {
            weight = 0.0;
        }

    } else {

        const float radius = pl_filter_radius_bound(&mixer);
        if (fabsf(rts) >= radius) {
            return false;
        }

        // Weight is directly sampled from the filter
        weight = pl_filter_sample(&mixer, rts);

    }

    *out_weight = weight;
    return true;
}

bool pl_render_image_mix(pl_renderer rr, const struct pl_frame_mix *images,
                         const struct pl_frame *ptarget,
                         const struct pl_render_params *params)
{
    if (!images->num_frames)
        return pl_render_image(rr, NULL, ptarget, params);

    params = PL_DEF(params, &pl_render_default_params);
    struct params_info par_info = render_params_info(params);
    pl_dispatch_mark_dynamic(rr->dp, params->dynamic_constants);
    pl_dispatch_profile(rr->dp, params->profile);

    require(images->num_frames >= 1);
    require(images->vsync_duration > 0.0);
    for (int i = 0; i < images->num_frames - 1; i++)
        require(images->timestamps[i] <= images->timestamps[i+1]);

    const struct pl_frame *refimg = pl_frame_mix_nearest(images);
    struct pass_state pass = {
        .rr = rr,
        .params = params,
        .image = *refimg,
        .target = *ptarget,
        .info.stage = PL_RENDER_STAGE_BLEND,
    };

    if (rr->errors & PL_RENDER_ERR_FRAME_MIXING) {
        if (linear_mixer_input(params)) {
            PL_ERR(rr, "Linear frame mixer input cannot use a disabled frame mixer");
            return false;
        }
        goto fallback;
    }
    if (!pass_init(&pass, false))
        return false;
    if (!pass.fbofmt[4])
        goto fallback;

    const struct pl_frame *target = &pass.target;
    int out_w = abs(pl_rect_w(pass.dst_rect)),
        out_h = abs(pl_rect_h(pass.dst_rect));
    if (!out_w || !out_h)
        goto fallback;

    int fidx = 0;
    struct cached_frame frames[MAX_MIX_FRAMES];
    float weights[MAX_MIX_FRAMES];
    float wsum = 0.0;

    // Garbage collect the cache by evicting all frames from the cache that are
    // not determined to still be required
    for (int i = 0; i < rr->frames.num; i++)
        rr->frames.elem[i].evict = true;

    struct pl_filter_config mixer = mix_filter(images, params);

    // Traverse the input frames and determine/prepare the ones we need
    bool single_frame = !params->frame_mixer || images->num_frames == 1;
retry:
    for (int i = 0; i < images->num_frames; i++) {
        uint64_t sig = images->signatures[i];
        float rts = images->timestamps[i];
        const struct pl_frame *img = images->frames[i];
        PL_TRACE(rr, "Considering image with signature 0x%llx, rts %f",
                 (unsigned long long) sig, rts);

        // Combining images with different rotations is basically unfeasible
        if (pl_rotation_normalize(img->rotation - refimg->rotation)) {
            PL_TRACE(rr, "  -> Skipping: incompatible rotation");
            continue;
        }

        float weight;
        if (!mix_frame_weight(images, refimg, &mixer, i, single_frame, &weight))
            continue;

        struct cached_frame *f = NULL;
        for (int j = 0; j < rr->frames.num; j++) {
            if (rr->frames.elem[j].signature == sig) {
                f = &rr->frames.elem[j];
                f->evict = false;
                break;
            }
        }

        // Skip frames with negligible contributions. Do this after the loop
        // above to make sure these frames don't get evicted just yet, and
        // also exclude the reference image from this optimization to ensure
        // that we always have at least one frame.
        const float cutoff = 1e-3;
        if (fabsf(weight) <= cutoff && img != refimg) {
            PL_TRACE(rr, "   -> Skipping: weight (%f) below threshold (%f)",
                     weight, cutoff);
            continue;
        }

        bool skip_cache = single_frame &&
                          (params->skip_caching_single_frame || par_info.trivial);
        if (!f && skip_cache) {
            PL_TRACE(rr, "Single frame not found in cache, bypassing");
            goto fallback;
        }

        if (!f) {
            // Signature does not exist in the cache at all yet,
            // so grow the cache by this entry.
            PL_ARRAY_GROW(rr, rr->frames);
            f = &rr->frames.elem[rr->frames.num++];
            *f = (struct cached_frame) {
                .signature = sig,
            };
        }

        // Check to see if we can blindly reuse this cache entry. This is the
        // case if either the params are compatible, or the user doesn't care
        bool can_reuse = f->tex && f->input_domain == params->frame_mixer_input;
        bool strict_reuse = skip_cache || single_frame ||
                            !params->preserve_mixing_cache;
        if (can_reuse && strict_reuse) {
            can_reuse = f->tex->params.w == out_w &&
                        f->tex->params.h == out_h &&
                        pl_rect2d_eq(f->crop, img->crop) &&
                        f->params_hash == par_info.hash &&
                        cache_color_equal(f, target, params) &&
                        pl_icc_profile_equal(&f->profile, &target->profile);
        }

        if (!can_reuse && skip_cache) {
            PL_TRACE(rr, "Single frame cache entry invalid, bypassing");
            goto fallback;
        }

        if (!can_reuse) {
            // If we can't reuse the entry, we need to re-render this frame
            PL_TRACE(rr, "  -> Cached texture missing or invalid.. (re)creating");
            if (!f->tex) {
                if (PL_ARRAY_POP(rr->frame_fbos, &f->tex))
                    pl_tex_invalidate(rr->gpu, f->tex);
            }

            pl_fmt fmt = cache_format(&pass);
            if (!fmt) {
                PL_ERR(rr, "Linear frame cache requires a floating-point texture");
                pass_uninit(&pass);
                return false;
            }
            bool ok = pl_tex_recreate(rr->gpu, &f->tex, pl_tex_params(
                .w = out_w,
                .h = out_h,
                .format = fmt,
                .sampleable = true,
                .renderable = true,
                .blit_dst = fmt->caps & PL_FMT_CAP_BLITTABLE,
                .storable = fmt->caps & PL_FMT_CAP_STORABLE,
            ));

            if (!ok) {
                PL_ERR(rr, "Could not create frame cache texture");
                pass_uninit(&pass);
                return false;
            }

            struct pass_state inter_pass = {
                .rr = rr,
                .params = pass.params,
                .image = *img,
                .target = *ptarget,
                .info.stage = PL_RENDER_STAGE_FRAME,
                .acquired = pass.acquired,
            };

            // Render a single frame up to `pass_output_target`
            memcpy(inter_pass.fbofmt, pass.fbofmt, sizeof(pass.fbofmt));
            if (!pass_init(&inter_pass, true))
                goto fail;

            pass_begin_frame(&inter_pass);
            if (!(ok = pass_read_image(&inter_pass)))
                goto inter_pass_error;
            if (!(ok = pass_scale_main(&inter_pass)))
                goto inter_pass_error;
            if (!pass_prepare_colors(&inter_pass)) {
                // This source never reached the cache. Do not publish or
                // preserve its storage as a valid entry on a later request.
                pl_tex_destroy(rr->gpu, &f->tex);
                inter_pass.acquired.target = false;
                pass_uninit(&inter_pass);
                pass_uninit(&pass);
                return false;
            }

            pl_assert(inter_pass.img.sh); // guaranteed by `pass_prepare_colors`
            pl_shader_set_alpha(inter_pass.img.sh, &inter_pass.img.repr,
                                PL_ALPHA_PREMULTIPLIED); // for frame mixing

            pl_assert(inter_pass.img.w == out_w &&
                      inter_pass.img.h == out_h);

            ok = pl_dispatch_finish(rr->dp, pl_dispatch_params(
                .shader = &inter_pass.img.sh,
                .target = f->tex,
            ));
            if (!ok)
                goto inter_pass_error;

            draw_cached_overlays(&inter_pass, f->tex, &f->tex->params);

            f->params_hash = par_info.hash;
            f->crop = img->crop;
            f->color = inter_pass.img.color;
            f->target_color = inter_pass.target.color;
            f->input_domain = params->frame_mixer_input;
            f->repr = inter_pass.img.repr;
            f->comps = inter_pass.img.comps;
            f->profile = target->profile;
            // fall through

inter_pass_error:
            inter_pass.acquired.target = false; // don't release target
            pass_uninit(&inter_pass);
            if (!ok)
                goto fail;
        }

        pl_assert(fidx < MAX_MIX_FRAMES);
        frames[fidx] = *f;
        weights[fidx] = weight;
        wsum += weight;
        fidx++;
    }

    // Evict the frames we *don't* need
    for (int i = 0; i < rr->frames.num; ) {
        if (rr->frames.elem[i].evict) {
            PL_TRACE(rr, "Evicting frame with signature %llx from cache",
                     (unsigned long long) rr->frames.elem[i].signature);
            PL_ARRAY_APPEND(rr, rr->frame_fbos, rr->frames.elem[i].tex);
            PL_ARRAY_REMOVE_AT(rr->frames, i);
            continue;
        } else {
            i++;
        }
    }

    // If we got back no frames, retry with ZOH semantics
    if (!fidx) {
        pl_assert(!single_frame);
        single_frame = true;
        goto retry;
    }

    // Sample and mix the output color
    pass_begin_frame(&pass);
    pass.info.count = fidx;
    pl_assert(fidx > 0);

    if (!pass_mix_output(&pass, frames, weights, fidx, wsum, out_w, out_h)) {
        if (linear_mixer_input(params)) {
            pass_uninit(&pass);
            return false;
        }
        goto fallback;
    }

    pass_uninit(&pass);
    return true;

fail:
    PL_ERR(rr, "Could not render image for frame mixing.. disabling!");
    rr->errors |= PL_RENDER_ERR_FRAME_MIXING;
    // fall through

fallback:
    pass_uninit(&pass);
    return pl_render_image(rr, refimg, ptarget, params);

error: // for parameter validation failures
    return false;
}

void pl_frames_infer_mix(pl_renderer rr, const struct pl_frame_mix *mix,
                         struct pl_frame *target, struct pl_frame *out_ref)
{
    struct pass_state pass = {
        .rr     = rr,
        .target = *target,
    };

    const struct pl_frame *refimg = pl_frame_mix_nearest(mix);
    if (refimg) {
        pass.image = *refimg;
    } else {
        pass.src_ref = -1;
    }

    pass_fix_frames(&pass);
    *target = pass.target;
    if (out_ref)
        *out_ref = pass.image;
}

void pl_frame_set_chroma_location(struct pl_frame *frame,
                                  enum pl_chroma_location chroma_loc)
{
    pl_tex ref = frame->planes[frame_ref(frame)].texture;

    if (ref) {
        // Texture dimensions are already known, so apply the chroma location
        // only to subsampled planes
        int ref_w = ref->params.w, ref_h = ref->params.h;

        for (int i = 0; i < frame->num_planes; i++) {
            struct pl_plane *plane = &frame->planes[i];
            pl_tex tex = plane->texture;
            bool subsampled = tex->params.w < ref_w || tex->params.h < ref_h;
            if (subsampled)
                pl_chroma_location_offset(chroma_loc, &plane->shift_x, &plane->shift_y);
        }
    } else {
        // Texture dimensions are not yet known, so apply the chroma location
        // to all chroma planes, regardless of subsampling
        for (int i = 0; i < frame->num_planes; i++) {
            struct pl_plane *plane = &frame->planes[i];
            if (detect_plane_type(plane, &frame->repr) == PLANE_CHROMA)
                pl_chroma_location_offset(chroma_loc, &plane->shift_x, &plane->shift_y);
        }
    }
}

void pl_frame_from_swapchain(struct pl_frame *out_frame,
                             const struct pl_swapchain_frame *frame)
{
    pl_tex fbo = frame->fbo;
    int num_comps = fbo->params.format->num_components;
    if (frame->color_repr.alpha == PL_ALPHA_NONE)
        num_comps = PL_MIN(num_comps, 3);

    *out_frame = (struct pl_frame) {
        .num_planes = 1,
        .planes = {{
            .texture = fbo,
            .flipped = frame->flipped,
            .components = num_comps,
            .component_mapping = {0, 1, 2, 3},
        }},
        .crop = { 0, 0, fbo->params.w, fbo->params.h },
        .repr = frame->color_repr,
        .color = frame->color_space,
    };
}

bool pl_frame_is_cropped(const struct pl_frame *frame)
{
    int x0 = roundf(PL_MIN(frame->crop.x0, frame->crop.x1)),
        y0 = roundf(PL_MIN(frame->crop.y0, frame->crop.y1)),
        x1 = roundf(PL_MAX(frame->crop.x0, frame->crop.x1)),
        y1 = roundf(PL_MAX(frame->crop.y0, frame->crop.y1));

    pl_tex ref = frame->planes[frame_ref(frame)].texture;
    pl_assert(ref);

    if (!x0 && !x1)
        x1 = ref->params.w;
    if (!y0 && !y1)
        y1 = ref->params.h;

    return x0 > 0 || y0 > 0 || x1 < ref->params.w || y1 < ref->params.h;
}

static void frame_clear_tiles(pl_gpu gpu, const struct pl_frame *frame,
                              const float tile_colors[2][3], int tile_size,
                              struct pass_state *pass)
{
    struct pl_color_repr repr = frame->repr;
    pl_transform3x3 tr = pl_color_repr_decode(&repr, NULL);
    pl_transform3x3_invert(&tr);

    float encoded[2][3];
    for (int i = 0; i < PL_ARRAY_SIZE(encoded); i++) {
        translate_srgb_color(encoded[i], tile_colors[i], &frame->color);
        pl_transform3x3_apply(&tr, encoded[i]);
    }

    pl_tex ref = frame->planes[frame_ref(frame)].texture;

    for (int p = 0; p < frame->num_planes; p++) {
        const struct pl_plane *plane = &frame->planes[p];
        float tiles[2][3] = {0};
        for (int c = 0; c < plane->components; c++) {
            int ch = plane->component_mapping[c];
            if (ch >= 0 && ch < 3) {
                tiles[0][c] = encoded[0][plane->component_mapping[c]];
                tiles[1][c] = encoded[1][plane->component_mapping[c]];
            }
        }

        float rx = (float) plane->texture->params.w / ref->params.w,
              ry = (float) plane->texture->params.h / ref->params.h;
        float rrx = rx >= 1 ? roundf(rx) : 1.0 / roundf(1.0 / rx),
              rry = ry >= 1 ? roundf(ry) : 1.0 / roundf(1.0 / ry);
        int size_x = tile_size * rrx, size_y = tile_size * rry;

        pl_dispatch dp = pass ? pass->rr->dp : pl_gpu_dispatch(gpu);
        pl_shader sh = pass ? pass_shader(pass, false) : pl_dispatch_begin(dp);
        sh->output = PL_SHADER_SIG_COLOR;
        GLSL("// pl_frame_clear_tiles (plane %d)                    \n"
             "vec4 color;                                           \n"
             "vec2 outcoord = gl_FragCoord.xy * vec2("$", "$");     \n"
             "bvec2 tile = lessThan(fract(outcoord), vec2(0.5));    \n"
             "color.rgb = tile.x == tile.y ? vec3("$", "$", "$")    \n"
             "                             : vec3("$", "$", "$");   \n"
             "color.a = 1.0;                                        \n",
             p, SH_FLOAT(1.0 / size_x), SH_FLOAT(1.0 / size_y),
             SH_FLOAT(tiles[0][0]), SH_FLOAT(tiles[0][1]), SH_FLOAT(tiles[0][2]),
             SH_FLOAT(tiles[1][0]), SH_FLOAT(tiles[1][1]), SH_FLOAT(tiles[1][2]));

        struct pl_dispatch_params dispatch = {
            .shader = &sh,
            .target = plane->texture,
        };
        if (pass && pass->preparation)
            prepared_finish(pass->preparation, dp, &dispatch, NULL);
        else
            pl_dispatch_finish(dp, &dispatch);
    }
}

void pl_frame_clear_tiles(pl_gpu gpu, const struct pl_frame *frame,
                          const float tile_colors[2][3], int tile_size)
{
    frame_clear_tiles(gpu, frame, tile_colors, tile_size, NULL);
}

void pl_frame_clear_rgba(pl_gpu gpu, const struct pl_frame *frame,
                         const float rgba[4])
{
    struct pl_color_repr repr = frame->repr;
    pl_transform3x3 tr = pl_color_repr_decode(&repr, NULL);
    pl_transform3x3_invert(&tr);

    float encoded[3];
    translate_srgb_color(encoded, rgba, &frame->color);
    pl_transform3x3_apply(&tr, encoded);

    float mult = frame->repr.alpha == PL_ALPHA_PREMULTIPLIED ? rgba[3] : 1.0;
    for (int p = 0; p < frame->num_planes; p++) {
        const struct pl_plane *plane =  &frame->planes[p];
        float clear[4] = { 0.0, 0.0, 0.0, rgba[3] };
        for (int c = 0; c < plane->components; c++) {
            int ch = plane->component_mapping[c];
            if (ch >= 0 && ch < 3)
                clear[c] = mult * encoded[plane->component_mapping[c]];
        }

        pl_tex_clear(gpu, plane->texture, clear);
    }
}

struct pl_render_errors pl_renderer_get_errors(pl_renderer rr)
{
    return (struct pl_render_errors) {
        .errors = rr->errors,
        .disabled_hooks = rr->disabled_hooks.elem,
        .num_disabled_hooks = rr->disabled_hooks.num,
    };
}

void pl_renderer_reset_errors(pl_renderer rr,
                              const struct pl_render_errors *errors)
{
    if (!errors) {
        // Reset everything
        rr->errors = PL_RENDER_ERR_NONE;
        rr->disabled_hooks.num = 0;
        return;
    }

    // Reset only requested errors
    rr->errors &= ~errors->errors;

    // Not clearing hooks
    if (!(errors->errors & PL_RENDER_ERR_HOOKS))
        goto done;

    // Remove all hook signatures
    if (!errors->num_disabled_hooks) {
        rr->disabled_hooks.num = 0;
        goto done;
    }

    // At this point we require valid array of hooks
    if (!errors->disabled_hooks) {
        assert(errors->disabled_hooks);
        goto done;
    }

    for (int i = 0; i < errors->num_disabled_hooks; i++) {
        for (int j = 0; j < rr->disabled_hooks.num; j++) {
            // Remove only requested hook signatures
            if (rr->disabled_hooks.elem[j] == errors->disabled_hooks[i]) {
                PL_ARRAY_REMOVE_AT(rr->disabled_hooks, j);
                break;
            }
        }
    }

    done:
        if (rr->disabled_hooks.num)
            rr->errors |= PL_RENDER_ERR_HOOKS;
        return;
}

static bool preparation_shape(struct prepared_frame_shape *stored,
                               const struct pl_frame *frame, int plane_index, bool compare)
{
    const struct pl_plane *plane = &frame->planes[plane_index];
    const struct pl_tex_params *tex = &plane->texture->params;
    if (!compare) {
        *stored = (struct prepared_frame_shape) {
            .w = tex->w, .h = tex->h, .d = tex->d, .format = tex->format,
            .sampleable = tex->sampleable, .renderable = tex->renderable,
            .storable = tex->storable, .sampler_type = plane->texture->sampler_type,
            .plane = *plane, .crop = frame->crop,
        };
        stored->plane.texture = NULL;
        return true;
    }
    return stored->w == tex->w && stored->h == tex->h && stored->d == tex->d &&
        stored->format == tex->format && stored->sampleable == tex->sampleable &&
        stored->renderable == tex->renderable && stored->storable == tex->storable &&
        stored->sampler_type == plane->texture->sampler_type &&
        stored->plane.address_mode == plane->address_mode &&
        stored->plane.flipped == plane->flipped && stored->plane.components == plane->components &&
        !memcmp(stored->plane.component_mapping, plane->component_mapping, sizeof(plane->component_mapping)) &&
        stored->plane.shift_x == plane->shift_x && stored->plane.shift_y == plane->shift_y &&
        pl_rect2d_eq(stored->crop, frame->crop);
}

static bool preparation_admit(pl_renderer_preparation p,
    const struct pl_frame *image, const struct pl_frame *target)
{
    const struct pl_render_params *params = p->snapshot.params;
    if (!target || target->num_planes < 1 || target->num_planes > PL_MAX_PLANES ||
        (image && (image->num_planes < 1 || image->num_planes > PL_MAX_PLANES)) || target->repr.dovi)
    {
        prepare_fail(p, PL_RENDERER_PREPARE_UNSUPPORTED,
                     "selected feature is outside the current strict image subset");
        return false;
    }
    if (!mixer_input_valid(params) || params->num_hooks < 0 ||
        (params->num_hooks && !params->hooks) || !color_hooks_valid(params)) {
        prepare_fail(p, PL_RENDERER_PREPARE_INVALID, "invalid hook arrays");
        return false;
    }
    for (int i = 0; i < params->num_hooks; i++) {
        const struct pl_hook *hook = params->hooks[i];
        if (!hook || !hook->describe || !hook->execute_prepared) {
            prepare_fail(p, PL_RENDERER_PREPARE_UNSUPPORTED,
                         "selected hook lacks supported explicit preparation");
            return false;
        }
    }
    return true;
}

static enum pl_renderer_prepare_result preparation_traverse(pl_renderer_preparation p,
    const struct pl_frame *image, const struct pl_frame *target, uint64_t signature)
{
    if (!preparation_admit(p, image, target))
        return p->result;
    reset_prepared_hook_states(p);
    if (p->mix && !p->checking && !p->executing)
        p->mix_direct = !p->source_only &&
            (p->snapshot.params->skip_caching_single_frame ||
             render_params_info(p->snapshot.params).trivial);
    p->pass_index = p->texture_index = 0;
    p->shader_id = 0;
    p->shader_frame_index = p->frame_index + 1;
    struct pass_state pass = {
        .rr = p->rr, .preparation = p, .params = p->snapshot.params,
        .image = image ? *image : (struct pl_frame) {0}, .src_ref = image ? 0 : -1,
        .target = *target, .info.stage = PL_RENDER_STAGE_FRAME,
    };
    p->current = &pass;
    if (!pass_init(&pass, false)) {
        prepare_fail(p, PL_RENDERER_PREPARE_INVALID, "invalid source or target frame");
        goto done;
    }
    bool compare = p->checking || p->executing;
    if (!compare) {
        p->image_planes = pass.image.num_planes;
        p->target_planes = pass.target.num_planes;
    }
    bool shape_matches = p->image_planes == pass.image.num_planes &&
                         p->target_planes == pass.target.num_planes;
    for (int i = 0; shape_matches && i < pass.image.num_planes; i++)
        shape_matches = preparation_shape(&p->image_shape[i], &pass.image, i, compare);
    for (int i = 0; shape_matches && i < pass.target.num_planes; i++)
        shape_matches = preparation_shape(&p->target_shape[i], &pass.target, i, compare);
    if (!shape_matches) {
        prepare_fail(p, PL_RENDERER_PREPARE_NOT_READY, "frame shape differs from prepared generation");
        goto done;
    }
    if (!compare && !pass.fbofmt[4])
        p->mix_direct = true;
    bool cached = p->mix && !p->mix_direct;
    bool hit = cached && p->mix_valid && p->mix_signature == signature &&
        cache_color_equal(&p->mix_frame, &pass.target, pass.params);
    struct cached_frame mixed = p->mix_frame;
    if (!image || !pl_rect_w(pass.dst_rect) || !pl_rect_h(pass.dst_rect)) {
        cached = false;
        pass_empty_overlays(&pass);
        goto check_graph;
    }
    if (p->executing)
        pl_dispatch_callback(p->rr->dp, &pass, info_callback);
    if (!hit) {
        // Overwriting the cache invalidates the previous content immediately.
        // Description/preflight never publish or invalidate cache contents.
        if (cached && p->executing)
            p->mix_valid = false;
        if (!pass_read_image(&pass) || p->result != PL_RENDERER_PREPARE_OK)
            goto failed;
        if (!pass_scale_main(&pass) || p->result != PL_RENDERER_PREPARE_OK)
            goto failed;
        if (!pass_prepare_colors(&pass) || p->result != PL_RENDERER_PREPARE_OK)
            goto failed;
        if (cached) {
            pl_shader_set_alpha(pass.img.sh, &pass.img.repr, PL_ALPHA_PREMULTIPLIED);
            pl_fmt fmt = cache_format(&pass);
            if (!fmt) {
                prepare_fail(p, PL_RENDERER_PREPARE_UNSUPPORTED,
                             "linear frame cache requires a floating-point texture");
                goto failed;
            }
            const struct pl_hook_texture *tex = prepared_texture(&pass,
                pass.img.w, pass.img.h, fmt, 4);
            if (tex && !compare)
                ((struct pl_hook_texture *)tex)->params.export_handle = p->external_cache_export;
            if (!tex || prepared_finish(p, p->rr->dp, pl_dispatch_params(
                    .shader = &pass.img.sh,
                    .target = p->executing ? tex->texture : NULL,
                ), &tex->params) != PL_DISPATCH_OK)
                goto failed;
            draw_cached_overlays(&pass, p->executing ? tex->texture : NULL, &tex->params);
            if (p->result != PL_RENDERER_PREPARE_OK)
                goto failed;
            mixed = (struct cached_frame) {
                .prepared_tex = tex,
                .color = pass.img.color,
                .target_color = pass.target.color,
                .input_domain = pass.params->frame_mixer_input,
                .repr = pass.img.repr,
                .comps = pass.img.comps,
            };
            if (!compare) {
                p->mix_frame = mixed;
                p->mix_output_pass = p->pass_index;
                p->mix_output_texture = p->texture_index;
            } else if (p->pass_index != p->mix_output_pass ||
                       p->texture_index != p->mix_output_texture) {
                prepare_fail(p, PL_RENDERER_PREPARE_NOT_READY, "cache population graph changed");
                goto done;
            }
        } else if (!pass_output_target(&pass)) {
            goto failed;
        }
    }
    if (cached) {
        // An existing cached frame skips the entire source/analysis graph.
        // The same output manifest serves both population and reuse variants.
        p->pass_index = p->mix_output_pass;
        p->texture_index = p->mix_output_texture;
        p->shader_id = 0;
        p->shader_frame_index = p->frame_index + (hit ? 1 : 2);
        pass.info = (struct pl_render_info) { .stage = PL_RENDER_STAGE_BLEND, .count = 1 };
        mixed.tex = p->executing ? mixed.prepared_tex->texture : NULL;
        const float weight = 1.0;
        if (p->source_only)
            p->shader_frame_index = p->frame_index + !hit;
        if (!p->source_only && !pass_mix_output(&pass, &mixed, &weight, 1, 1.0,
                             mixed.prepared_tex->params.w, mixed.prepared_tex->params.h))
            goto failed;
    }
check_graph:;
    // Lack of an intermediate format is a native direct-render fallback,
    // not a failed graph, provided the shared builders completed successfully.
    enum pl_render_error errors = p->rr->errors;
    if (!pass.fbofmt[4])
        errors &= ~PL_RENDER_ERR_FBO;
    if (errors || p->rr->disabled_hooks.num)
        goto failed;
    if (p->source_only)
        p->preview_frame = mixed;
    if ((p->checking || p->executing) &&
        (p->pass_index != p->passes.num || p->texture_index != p->textures.num))
        prepare_fail(p, PL_RENDERER_PREPARE_NOT_READY, "selected graph lost a required pass or resource");
    if (p->executing && p->result == PL_RENDERER_PREPARE_OK) {
        p->captures_valid = true;
        p->frame_index = p->shader_frame_index;
        if (cached) {
            p->mix_frame = mixed;
            p->mix_signature = signature;
            p->mix_valid = true;
        }
    }
    goto done;
failed:
    prepare_fail(p, PL_RENDERER_PREPARE_FAILED, "strict renderer shader generation failed");
done:
    if (p->executing)
        pl_dispatch_callback(p->rr->dp, NULL, NULL);
    pass_uninit(&pass);
    p->current = NULL;
    return p->result;
}

static enum pl_renderer_prepare_result describe_image_external(pl_renderer renderer,
    const struct pl_frame *image, const struct pl_frame *target,
    const struct pl_renderer_snapshot *snapshot, pl_renderer_preparation *out,
    bool mix, uint64_t signature, bool source_only, enum pl_hook_stage stages,
    const struct pl_mixer_requirements *external)
{
    if (out)
        *out = NULL;
    if (!out || !renderer || !snapshot || !snapshot->params ||
        !snapshot->retain || !snapshot->release)
        return PL_RENDERER_PREPARE_INVALID;
    if (!pl_pass_prepare_supported(renderer->gpu))
        return PL_RENDERER_PREPARE_UNSUPPORTED;
    pl_renderer_preparation p = pl_zalloc_ptr(NULL, p);
    p->snapshot = *snapshot;
    snapshot->retain(snapshot->owner);
    p->rr = source_only ? renderer : pl_renderer_create(renderer->log, renderer->gpu);
    p->mix = mix;
    p->source_only = source_only;
    if (external) {
        p->external_cache_format = external->format;
        p->external_cache_export = external->export_handle;
    }
    p->capture_stages = stages;
    enum pl_renderer_prepare_result result = preparation_traverse(p, image, target, signature);
    if (result != PL_RENDERER_PREPARE_OK) {
        pl_renderer_prepare_destroy(&p);
        return result;
    }
    *out = p;
    return PL_RENDERER_PREPARE_OK;
}

static enum pl_renderer_prepare_result describe_image(pl_renderer renderer,
    const struct pl_frame *image, const struct pl_frame *target,
    const struct pl_renderer_snapshot *snapshot, pl_renderer_preparation *out,
    bool mix, uint64_t signature, bool source_only, enum pl_hook_stage stages)
{
    return describe_image_external(renderer, image, target, snapshot, out,
                                   mix, signature, source_only, stages, NULL);
}

static bool preparation_snapshot_valid(const struct pl_renderer_snapshot *snapshot)
{
    return snapshot && snapshot->params && mixer_input_valid(snapshot->params) &&
        snapshot->retain && snapshot->release &&
        snapshot->mode >= PL_RENDERER_PREPARE_ASYNC &&
        snapshot->mode <= PL_RENDERER_PREPARE_SYNC;
}

static enum pl_renderer_prepare_result describe_synchronous(pl_renderer renderer,
    const struct pl_frame *target, const struct pl_renderer_snapshot *snapshot,
    pl_renderer_preparation *out, bool mix)
{
    if (!renderer || !target || !out || !preparation_snapshot_valid(snapshot))
        return PL_RENDERER_PREPARE_INVALID;
    pl_renderer_preparation p = pl_zalloc_ptr(NULL, p);
    p->snapshot = *snapshot;
    snapshot->retain(snapshot->owner);
    p->rr = pl_renderer_create(renderer->log, renderer->gpu);
    p->mix = mix;
    p->synchronous = true;
    *out = p;
    return PL_RENDERER_PREPARE_OK;
}

enum pl_renderer_prepare_result pl_renderer_describe_image(pl_renderer renderer,
    const struct pl_frame *image, const struct pl_frame *target,
    const struct pl_renderer_snapshot *snapshot, pl_renderer_preparation *out)
{
    if (out)
        *out = NULL;
    if (!preparation_snapshot_valid(snapshot))
        return PL_RENDERER_PREPARE_INVALID;
    if (snapshot->mode == PL_RENDERER_PREPARE_SYNC)
        return describe_synchronous(renderer, target, snapshot, out, false);
    enum pl_renderer_prepare_result result =
        describe_image(renderer, image, target, snapshot, out, false, 0, false, 0);
    if (result == PL_RENDERER_PREPARE_UNSUPPORTED && snapshot->mode == PL_RENDERER_PREPARE_AUTO)
        return describe_synchronous(renderer, target, snapshot, out, false);
    return result;
}

static enum pl_renderer_prepare_result preparation_mix_image(const struct pl_frame_mix *mix,
    const struct pl_frame **image, uint64_t *signature)
{
    if (!mix || mix->num_frames < 0)
        return PL_RENDERER_PREPARE_INVALID;
    if (!mix->num_frames)
        return PL_RENDERER_PREPARE_UNSUPPORTED;
    if (!mix->frames || !mix->signatures || !mix->timestamps ||
        !(mix->vsync_duration > 0))
        return PL_RENDERER_PREPARE_INVALID;
    for (int i = 0; i < mix->num_frames; i++) {
        if (!mix->frames[i] || !isfinite(mix->timestamps[i]) ||
            (i && mix->timestamps[i-1] > mix->timestamps[i]))
            return PL_RENDERER_PREPARE_INVALID;
    }
    *image = pl_frame_mix_nearest(mix);
    for (int i = 0; i < mix->num_frames; i++) {
        if (mix->frames[i] == *image) {
            *signature = mix->signatures[i];
            return PL_RENDERER_PREPARE_OK;
        }
    }
    return PL_RENDERER_PREPARE_INVALID;
}

static enum pl_renderer_prepare_result temporal_output(pl_renderer_preparation p,
    const struct pl_frame *image, const struct pl_frame *target,
    const struct cached_frame *frames, const float *weights, int count, float sum)
{
    struct prepared_mix_variant *variant = &p->variants[count - 1];
    const bool compare = p->checking || p->executing;
    if (!compare) {
        variant->pass_start = p->passes.num;
        variant->texture_start = p->textures.num;
    }
    p->pass_index = variant->pass_start;
    p->texture_index = variant->texture_start;
    p->shader_id = 0;
    p->shader_frame_index = p->frame_index + 1;
    reset_prepared_hook_states(p);
    struct pass_state pass = {
        .rr = p->rr, .preparation = p, .params = p->snapshot.params,
        .image = *image, .target = *target,
        .info = { .stage = PL_RENDER_STAGE_BLEND, .count = count },
    };
    p->current = &pass;
    if (!preparation_admit(p, image, target))
        goto done;
    if (!pass_init(&pass, false)) {
        prepare_fail(p, PL_RENDERER_PREPARE_INVALID, "invalid mixer target");
        goto done;
    }
    if (!compare)
        p->target_planes = pass.target.num_planes;
    bool matches = p->target_planes == pass.target.num_planes;
    for (int i = 0; matches && i < pass.target.num_planes; i++)
        matches = preparation_shape(&p->target_shape[i], &pass.target, i, compare);
    if (!matches) {
        prepare_fail(p, PL_RENDERER_PREPARE_NOT_READY, "mixer target shape changed");
        goto done;
    }
    if (p->executing)
        pl_dispatch_callback(p->rr->dp, &pass, info_callback);
    if (!pass_mix_output(&pass, frames, weights, count, sum,
                         abs(pl_rect_w(pass.dst_rect)), abs(pl_rect_h(pass.dst_rect))) ||
        p->rr->errors || p->rr->disabled_hooks.num)
    {
        prepare_fail(p, PL_RENDERER_PREPARE_FAILED, "prepared mixing output failed");
        goto done;
    }
    if (!compare) {
        variant->pass_end = p->pass_index;
        variant->texture_end = p->texture_index;
    } else if (variant->pass_end != p->pass_index || variant->texture_end != p->texture_index) {
        prepare_fail(p, PL_RENDERER_PREPARE_NOT_READY, "mixer output graph changed");
    }
    if (p->executing && p->result == PL_RENDERER_PREPARE_OK)
        p->frame_index = p->shader_frame_index;
done:
    if (p->executing)
        pl_dispatch_callback(p->rr->dp, NULL, NULL);
    pass_uninit(&pass);
    p->current = NULL;
    return p->result;
}

static enum pl_renderer_prepare_result describe_temporal_mix(pl_renderer renderer,
    const struct pl_frame_mix *images, const struct pl_frame *target,
    const struct pl_renderer_snapshot *snapshot, pl_renderer_preparation *out, enum pl_hook_stage stages)
{
    if (!renderer || !target || !out || !snapshot || !snapshot->params ||
        !snapshot->retain || !snapshot->release)
        return PL_RENDERER_PREPARE_INVALID;
    pl_renderer_preparation p = pl_zalloc_ptr(NULL, p);
    p->snapshot = *snapshot;
    snapshot->retain(snapshot->owner);
    p->rr = pl_renderer_create(renderer->log, renderer->gpu);
    p->mix = true;
    p->capture_stages = stages;
    // Match the ordinary mix entry point before describing source caches.
    // Empty destinations and unavailable intermediate formats use the nearest
    // image path; neither requires synchronous rendering.
    const struct pl_frame *reference = pl_frame_mix_nearest(images);
    struct pass_state probe = {
        .rr = p->rr, .preparation = p, .params = snapshot->params,
        .image = *reference, .target = *target,
    };
    if (!pass_init(&probe, false)) {
        pass_uninit(&probe);
        pl_renderer_prepare_destroy(&p);
        return PL_RENDERER_PREPARE_INVALID;
    }
    bool direct = !probe.fbofmt[4] || !pl_rect_w(probe.dst_rect) ||
                  !pl_rect_h(probe.dst_rect);
    pass_uninit(&probe);
    if (direct) {
        uint64_t signature = 0;
        for (int i = 0; i < images->num_frames; i++) {
            if (images->frames[i] == reference) {
                signature = images->signatures[i];
                break;
            }
        }
        pl_renderer_prepare_destroy(&p);
        return describe_image(renderer, reference, target, snapshot, out,
                              true, signature, false, stages);
    }
    p->sources = pl_zalloc(p, images->num_frames * sizeof(*p->sources));
    p->source_used = pl_zalloc(p, images->num_frames * sizeof(*p->source_used));
    struct cached_frame frames[MAX_MIX_FRAMES];
    float weights[MAX_MIX_FRAMES];
    enum pl_renderer_prepare_result result;
    for (int i = 0; i < images->num_frames; i++) {
        result = describe_image(p->rr, images->frames[i], target, snapshot,
                                &p->sources[i], true, images->signatures[i], true, stages);
        if (result != PL_RENDERER_PREPARE_OK)
            goto error;
        p->num_sources++;
        if (!p->sources[i]->mix_frame.prepared_tex) {
            result = PL_RENDERER_PREPARE_UNSUPPORTED;
            goto error;
        }
        if (i < MAX_MIX_FRAMES) {
            frames[i] = p->sources[i]->mix_frame;
            weights[i] = 1.0f;
        }
    }
    // Prepare each possible contributor count. Runtime weights and bindings
    // are variables; selecting fewer contributors must never compile a shader.
    for (int count = 1; count <= PL_MIN(p->num_sources, MAX_MIX_FRAMES); count++) {
        result = temporal_output(p, pl_frame_mix_nearest(images), target,
                                 frames, weights, count, count);
        if (result != PL_RENDERER_PREPARE_OK)
            goto error;
    }
    *out = p;
    return PL_RENDERER_PREPARE_OK;
error:
    pl_renderer_prepare_destroy(&p);
    return result;
}

enum pl_renderer_prepare_result pl_renderer_describe_image_mix(pl_renderer renderer,
    const struct pl_frame_mix *images, const struct pl_frame *target,
    const struct pl_renderer_snapshot *snapshot, pl_renderer_preparation *out)
{
    if (out)
        *out = NULL;
    if (!preparation_snapshot_valid(snapshot))
        return PL_RENDERER_PREPARE_INVALID;
    const struct pl_frame *image;
    uint64_t signature;
    enum pl_renderer_prepare_result result = preparation_mix_image(images, &image, &signature);
    if (result == PL_RENDERER_PREPARE_INVALID)
        return result;
    if (snapshot->mode == PL_RENDERER_PREPARE_SYNC)
        return describe_synchronous(renderer, target, snapshot, out, true);
    if (images && images->num_frames == 0)
        result = describe_image(renderer, NULL, target, snapshot, out, true, 0, false, 0);
    else if (result == PL_RENDERER_PREPARE_OK) {
        if (snapshot->params->frame_mixer && !snapshot->params->disable_fbos)
            result = describe_temporal_mix(renderer, images, target, snapshot, out, 0);
        else
            result = describe_image(renderer, image, target, snapshot, out, true, signature, false, 0);
    }
    if (result == PL_RENDERER_PREPARE_UNSUPPORTED && snapshot->mode == PL_RENDERER_PREPARE_AUTO)
        return describe_synchronous(renderer, target, snapshot, out, true);
    return result;
}

enum pl_renderer_prepare_result pl_renderer_describe_image_capture(pl_renderer renderer,
    const struct pl_frame *image, const struct pl_frame *target,
    const struct pl_renderer_snapshot *snapshot, enum pl_hook_stage stages,
    pl_renderer_preparation *out)
{
    if (out) *out = NULL;
    if (!preparation_snapshot_valid(snapshot) || snapshot->mode != PL_RENDERER_PREPARE_ASYNC)
        return PL_RENDERER_PREPARE_INVALID;
    if (stages && snapshot->params->disable_fbos)
        return PL_RENDERER_PREPARE_UNSUPPORTED;
    return describe_image(renderer, image, target, snapshot, out, false, 0, false, stages);
}

enum pl_renderer_prepare_result pl_renderer_describe_image_mix_capture(pl_renderer renderer,
    const struct pl_frame_mix *images, const struct pl_frame *target,
    const struct pl_renderer_snapshot *snapshot, enum pl_hook_stage stages,
    pl_renderer_preparation *out)
{
    if (out) *out = NULL;
    if (!preparation_snapshot_valid(snapshot) || snapshot->mode != PL_RENDERER_PREPARE_ASYNC)
        return PL_RENDERER_PREPARE_INVALID;
    if (stages && snapshot->params->disable_fbos)
        return PL_RENDERER_PREPARE_UNSUPPORTED;
    const struct pl_frame *image;
    uint64_t signature;
    enum pl_renderer_prepare_result result = preparation_mix_image(images, &image, &signature);
    if (result != PL_RENDERER_PREPARE_OK) return result;
    if (snapshot->params->frame_mixer && !snapshot->params->disable_fbos)
        return describe_temporal_mix(renderer, images, target, snapshot, out, stages);
    return describe_image(renderer, image, target, snapshot, out, true, signature, false, stages);
}

enum pl_renderer_prepare_result pl_renderer_prepare_submit(pl_renderer_preparation p)
{
    if (!p || p->submitted)
        return PL_RENDERER_PREPARE_INVALID;
    if (p->result != PL_RENDERER_PREPARE_OK)
        return p->result;
    p->submitted = true;
    for (int i = 0; i < p->num_sources; i++) {
        enum pl_renderer_prepare_result result = pl_renderer_prepare_submit(p->sources[i]);
        if (result != PL_RENDERER_PREPARE_OK) {
            prepare_fail(p, result, "source frame preparation submission failed");
            return result;
        }
    }
    for (int i = 0; i < p->textures.num; i++) {
        struct pl_hook_texture *tex = p->textures.elem[i];
        tex->texture = pl_tex_create(p->rr->gpu, &tex->params);
        if (!tex->texture) {
            prepare_fail(p, PL_RENDERER_PREPARE_FAILED, "intermediate resource staging failed");
            return p->result;
        }
    }
    for (int i = 0; i < p->luts.num; i++) {
        if (!sh_lut_stage(p->luts.elem[i])) {
            prepare_fail(p, PL_RENDERER_PREPARE_FAILED, "LUT resource staging failed");
            return p->result;
        }
    }
    for (int i = 0; i < p->passes.num; i++) {
        struct prepared_render_pass *pass = &p->passes.elem[i];
        enum pl_pass_prepare_result result =
            pl_dispatch_prepare_submit(&pass->description, &pass->request);
        // Unclaimed results count against worker capacity. Poll takes those
        // results and admits the remaining descriptions without blocking.
        if (result == PL_PASS_PREPARE_CAPACITY)
            break;
        if (result != PL_PASS_PREPARE_ACCEPTED) {
            prepare_fail(p, PL_RENDERER_PREPARE_FAILED, "dispatch preparation admission rejected");
            return p->result;
        }
    }
    return PL_RENDERER_PREPARE_OK;
}

enum pl_pass_prepare_state pl_renderer_prepare_poll(pl_renderer_preparation p)
{
    if (!p || p->result != PL_RENDERER_PREPARE_OK)
        return PL_PASS_PREPARE_FAILED;
    if (!p->submitted)
        return PL_PASS_PREPARE_PENDING;
    bool pending = false;
    for (int i = 0; i < p->num_sources; i++) {
        enum pl_pass_prepare_state state = pl_renderer_prepare_poll(p->sources[i]);
        if (state == PL_PASS_PREPARE_FAILED || state == PL_PASS_PREPARE_CANCELLED) {
            prepare_fail(p, PL_RENDERER_PREPARE_FAILED, "source frame preparation failed");
            return state;
        }
        pending |= state != PL_PASS_PREPARE_READY;
    }
    for (int i = 0; i < p->passes.num; i++) {
        struct prepared_render_pass *pass = &p->passes.elem[i];
        if (pass->ready)
            continue;
        if (!pass->request) {
            enum pl_pass_prepare_result result =
                pl_dispatch_prepare_submit(&pass->description, &pass->request);
            if (result == PL_PASS_PREPARE_CAPACITY)
                return PL_PASS_PREPARE_PENDING;
            if (result != PL_PASS_PREPARE_ACCEPTED) {
                prepare_fail(p, PL_RENDERER_PREPARE_FAILED, "dispatch preparation admission rejected");
                return PL_PASS_PREPARE_FAILED;
            }
        }
        enum pl_pass_prepare_state state = pl_dispatch_prepare_poll(pass->request);
        if (state == PL_PASS_PREPARE_FAILED || state == PL_PASS_PREPARE_CANCELLED) {
            const char *error = pl_dispatch_prepare_error(pass->request);
            prepare_fail(p, PL_RENDERER_PREPARE_FAILED,
                         error ? pl_strdup0(p, pl_str0(error)) : "dispatch preparation cancelled");
            return state;
        }
        if (state == PL_PASS_PREPARE_READY)
            pl_dispatch_prepare_take(&pass->request, &pass->ready);
        else
            pending = true;
    }
    return pending ? PL_PASS_PREPARE_PENDING : PL_PASS_PREPARE_READY;
}

enum pl_renderer_prepare_mode pl_renderer_prepare_mode(pl_renderer_preparation p)
{
    pl_assert(p);
    return p->synchronous ? PL_RENDERER_PREPARE_SYNC : PL_RENDERER_PREPARE_ASYNC;
}

const char *pl_renderer_prepare_error(pl_renderer_preparation p)
{
    return p ? p->error : "invalid preparation";
}

void pl_renderer_prepare_destroy(pl_renderer_preparation *ptr)
{
    pl_renderer_preparation p = *ptr;
    if (!p)
        return;
    for (int i = 0; i < p->num_sources; i++)
        pl_renderer_prepare_destroy(&p->sources[i]);
    for (int i = 0; i < p->passes.num; i++) {
        struct prepared_render_pass *pass = &p->passes.elem[i];
        pl_dispatch_description_destroy(&pass->description);
        pl_dispatch_prepare_release(&pass->request);
        pl_dispatch_prepared_destroy(&pass->ready);
    }
    for (int i = 0; i < p->textures.num; i++)
        pl_tex_destroy(p->rr->gpu, &p->textures.elem[i]->texture);
    if (!p->source_only)
        pl_renderer_destroy(&p->rr);
    p->snapshot.release(p->snapshot.owner);
    pl_free(p);
    *ptr = NULL;
}

static enum pl_renderer_prepare_result preflight_image(pl_renderer_preparation p,
    const struct pl_frame *image, const struct pl_frame *target, uint64_t signature)
{
    if (!p)
        return PL_RENDERER_PREPARE_INVALID;
    if (pl_renderer_prepare_poll(p) != PL_PASS_PREPARE_READY)
        return p->result == PL_RENDERER_PREPARE_OK ? PL_RENDERER_PREPARE_NOT_READY : p->result;
    p->checking = true;
    p->error = NULL;
    enum pl_render_error prior_errors = p->rr->errors;
    enum pl_renderer_prepare_result result = preparation_traverse(p, image, target, signature);
    p->checking = false;
    p->rr->errors = prior_errors;
    p->result = PL_RENDERER_PREPARE_OK;
    return result;
}

enum pl_renderer_prepare_result pl_renderer_preflight_image(pl_renderer_preparation p,
    const struct pl_frame *image, const struct pl_frame *target)
{
    if (!p || p->mix)
        return PL_RENDERER_PREPARE_INVALID;
    if (p->synchronous) {
        if (!target)
            return PL_RENDERER_PREPARE_INVALID;
        return p->submitted ? PL_RENDERER_PREPARE_OK : PL_RENDERER_PREPARE_NOT_READY;
    }
    return preflight_image(p, image, target, 0);
}

// Whether acquiring these frames can run a callback, and so change their
// bindings or metadata.
static bool frames_acquire(const struct pl_frame *image, const struct pl_frame *target)
{
    if (target && target->acquire)
        return true;
    if (!image)
        return false;
    return image->acquire || (image->prev && image->prev->acquire) ||
           (image->next && image->next->acquire) ||
           (image->enhancement_layer && image->enhancement_layer->acquire);
}

static enum pl_renderer_prepare_result render_image_prepared_ex(pl_renderer_preparation p,
    const struct pl_frame *image, const struct pl_frame *target, uint64_t signature,
    bool skip_preflight)
{
    enum pl_renderer_prepare_result result;
    // An acquire callback runs only after the unacquired frame passes preflight.
    // Without one, acquisition changes nothing and one preflight suffices.
    if (frames_acquire(image, target)) {
        result = preflight_image(p, image, target, signature);
        if (result != PL_RENDERER_PREPARE_OK)
            return result;
        skip_preflight = false;
    }
    struct pass_state access = {
        .rr = p->rr, .params = p->snapshot.params,
        .image = image ? *image : (struct pl_frame) {0}, .src_ref = image ? 0 : -1,
        .target = *target,
    };
    bool cached = p->mix && !p->mix_direct && p->mix_valid &&
        p->mix_signature == signature && cache_color_equal(&p->mix_frame, target, p->snapshot.params);
    if (!pass_acquire_frames(&access, !cached)) {
        pass_uninit(&access);
        return PL_RENDERER_PREPARE_FAILED;
    }
    // Acquisition can change bindings or metadata. Validate the acquired frame
    // before any prepared shader or hook runs, keeping ownership until execution ends.
    result = skip_preflight ? PL_RENDERER_PREPARE_OK
                            : preflight_image(p, image ? &access.image : NULL, &access.target, signature);
    if (result == PL_RENDERER_PREPARE_OK) {
        p->executing = true;
        p->captures_valid = false;
        for (int i = 0; i < p->captures.num; i++)
            p->captures.elem[i].image.texture = NULL;
        result = preparation_traverse(p, image ? &access.image : NULL, &access.target, signature);
        p->executing = false;
    }
    pass_uninit(&access);
    return result;
}

static enum pl_renderer_prepare_result render_image_prepared(pl_renderer_preparation p,
    const struct pl_frame *image, const struct pl_frame *target, uint64_t signature)
{
    return render_image_prepared_ex(p, image, target, signature, false);
}

enum pl_renderer_prepare_result pl_render_image_prepared(pl_renderer_preparation p,
    const struct pl_frame *image, const struct pl_frame *target)
{
    if (!p || p->mix)
        return PL_RENDERER_PREPARE_INVALID;
    if (p->synchronous) {
        enum pl_renderer_prepare_result result = pl_renderer_preflight_image(p, image, target);
        if (result != PL_RENDERER_PREPARE_OK)
            return result;
        return pl_render_image(p->rr, image, target, p->snapshot.params)
            ? PL_RENDERER_PREPARE_OK : PL_RENDERER_PREPARE_FAILED;
    }
    return render_image_prepared(p, image, target, 0);
}

static enum pl_renderer_prepare_result render_temporal_mix_inner(pl_renderer_preparation p,
    const struct pl_frame_mix *images, const struct pl_frame *target, bool execute)
{
    const struct pl_frame *reference;
    uint64_t unused;
    enum pl_renderer_prepare_result result = preparation_mix_image(images, &reference, &unused);
    if (result != PL_RENDERER_PREPARE_OK)
        return result;
    if (pl_renderer_prepare_poll(p) != PL_PASS_PREPARE_READY)
        return p->result == PL_RENDERER_PREPARE_OK ? PL_RENDERER_PREPARE_NOT_READY : p->result;
    int indices[MAX_MIX_FRAMES], slots[MAX_MIX_FRAMES], count = 0;
    bool *used = p->source_used;
    memset(used, 0, p->num_sources * sizeof(*used));
    float weights[MAX_MIX_FRAMES], sum = 0.0f;
    struct pl_filter_config filter = mix_filter(images, p->snapshot.params);
    bool single = images->num_frames == 1;
retry:
    for (int i = 0; i < images->num_frames; i++) {
        if (pl_rotation_normalize(images->frames[i]->rotation - reference->rotation))
            continue;
        float weight;
        if (!mix_frame_weight(images, reference, &filter, i, single, &weight) ||
            (fabsf(weight) <= 1e-3 && images->frames[i] != reference))
            continue;
        if (count == p->num_sources || count == MAX_MIX_FRAMES)
            return PL_RENDERER_PREPARE_NOT_READY;
        indices[count] = i;
        weights[count] = weight;
        slots[count++] = -1;
        sum += weight;
    }
    if (!count && !single) {
        single = true;
        goto retry;
    }
    if (!count)
        return PL_RENDERER_PREPARE_INVALID;
    // Reserve cache hits before assigning new signatures to free slots. This
    // retains overlapping frames as the input window slides forward.
    for (int i = 0; i < count; i++) {
        for (int j = 0; j < p->num_sources; j++) {
            if (p->sources[j]->mix_valid &&
                p->sources[j]->mix_signature == images->signatures[indices[i]])
            {
                slots[i] = j;
                used[j] = true;
                break;
            }
        }
    }
    bool preflighted[MAX_MIX_FRAMES] = {0};
    uint8_t preflighted_frame[MAX_MIX_FRAMES] = {0};
    for (int i = 0; i < count; i++) {
        if (slots[i] >= 0)
            continue;
        for (int j = 0; j < p->num_sources; j++) {
            if (!used[j]) {
                // A sliding window can contain different source layouts and
                // color pipelines. Reuse only a compatible prepared slot;
                // the first free slot may describe another source entirely.
                pl_renderer_preparation source = p->sources[j];
                source->frame_index = p->frame_index;
                if (preflight_image(source, images->frames[indices[i]], target,
                                    images->signatures[indices[i]]) != PL_RENDERER_PREPARE_OK)
                    continue;
                slots[i] = j;
                used[j] = true;
                preflighted[i] = true;
                preflighted_frame[i] = source->frame_index;
                break;
            }
        }
        if (slots[i] < 0)
            return PL_RENDERER_PREPARE_NOT_READY;
    }
    struct cached_frame frames[MAX_MIX_FRAMES];
    uint8_t next_frame = p->frame_index;
    uint8_t source_frame[MAX_MIX_FRAMES];
    for (int i = 0; i < count; i++) {
        pl_renderer_preparation source = p->sources[slots[i]];
        source_frame[i] = next_frame;
        if (!(preflighted[i] && preflighted_frame[i] == next_frame)) {
            source->frame_index = next_frame;
            result = preflight_image(source, images->frames[indices[i]], target,
                                     images->signatures[indices[i]]);
            if (result != PL_RENDERER_PREPARE_OK)
                return result;
        }
        next_frame = source->shader_frame_index;
        frames[i] = source->preview_frame;
        frames[i].signature = images->signatures[indices[i]];
        frames[i].tex = NULL;
    }
    p->checking = true;
    p->error = NULL;
    enum pl_render_error errors = p->rr->errors;
    uint8_t saved_frame = p->frame_index;
    p->frame_index = next_frame;
    result = temporal_output(p, reference, target, frames, weights, count, sum);
    p->frame_index = saved_frame;
    p->checking = false;
    p->rr->errors = errors;
    p->result = PL_RENDERER_PREPARE_OK;
    if (result != PL_RENDERER_PREPARE_OK || !execute)
        return result;
    // All sources and the final output have now passed preflight.
    p->captures_valid = false;
    for (int i = 0; i < count; i++) {
        pl_renderer_preparation source = p->sources[slots[i]];
        source->frame_index = p->frame_index;
        bool already_checked = source->frame_index == source_frame[i];
        result = render_image_prepared_ex(source, images->frames[indices[i]], target,
                                          images->signatures[indices[i]], already_checked);
        if (result != PL_RENDERER_PREPARE_OK)
            return result;
        p->frame_index = source->frame_index;
        frames[i] = source->mix_frame;
        frames[i].signature = images->signatures[indices[i]];
        frames[i].tex = frames[i].prepared_tex->texture;
    }
    // Match native cache eviction, including retention of eligible frames
    // whose contribution falls below the weight cutoff. Evicted frames must
    // populate again, advancing the shared temporal shader sequence.
    for (int j = 0; j < p->num_sources; j++) {
        pl_renderer_preparation source = p->sources[j];
        bool retain = false;
        for (int i = 0; i < images->num_frames; i++) {
            float weight;
            if (images->signatures[i] == source->mix_signature &&
                !pl_rotation_normalize(images->frames[i]->rotation - reference->rotation) &&
                mix_frame_weight(images, reference, &filter, i, single, &weight))
                retain = true;
        }
        source->mix_valid &= retain;
    }
    p->executing = true;
    p->captures_valid = false;
    for (int i = 0; i < p->captures.num; i++)
        p->captures.elem[i].image.texture = NULL;
    result = temporal_output(p, reference, target, frames, weights, count, sum);
    p->captures_valid = result == PL_RENDERER_PREPARE_OK;
    p->num_capture_sources = p->captures_valid ? count : 0;
    if (p->captures_valid)
        memcpy(p->capture_sources, slots, count * sizeof(*slots));
    p->executing = false;
    return result;
}

static enum pl_renderer_prepare_result render_temporal_mix(pl_renderer_preparation p,
    const struct pl_frame_mix *images, const struct pl_frame *target, bool execute)
{
    if (!execute)
        return render_temporal_mix_inner(p, images, target, false);
    if (!target)
        return PL_RENDERER_PREPARE_INVALID;
    if (target->acquire) {
        enum pl_renderer_prepare_result result = render_temporal_mix_inner(p, images, target, false);
        if (result != PL_RENDERER_PREPARE_OK)
            return result;
    }
    struct pass_state access = { .rr = p->rr, .target = *target };
    if (!acquire_frame(&access, &access.target, &access.acquired.target)) {
        pass_uninit(&access);
        return PL_RENDERER_PREPARE_FAILED;
    }
    struct pl_frame acquired_target = access.target;
    // The output is acquired once; source frames are acquired/released in
    // succession by render_image_prepared, matching ordinary temporal rendering.
    acquired_target.acquire = NULL;
    acquired_target.release = NULL;
    enum pl_renderer_prepare_result result = render_temporal_mix_inner(p, images, &acquired_target, true);
    pass_uninit(&access);
    return result;
}

enum pl_renderer_prepare_result pl_renderer_preflight_image_mix(pl_renderer_preparation p,
    const struct pl_frame_mix *images, const struct pl_frame *target)
{
    if (!p || !p->mix)
        return PL_RENDERER_PREPARE_INVALID;
    if (p->synchronous) {
        const struct pl_frame *image;
        uint64_t signature;
        if (!target || preparation_mix_image(images, &image, &signature) == PL_RENDERER_PREPARE_INVALID)
            return PL_RENDERER_PREPARE_INVALID;
        return p->submitted ? PL_RENDERER_PREPARE_OK : PL_RENDERER_PREPARE_NOT_READY;
    }
    if (p->num_sources)
        return render_temporal_mix(p, images, target, false);
    if (images && images->num_frames == 0)
        return preflight_image(p, NULL, target, 0);
    const struct pl_frame *image;
    uint64_t signature;
    enum pl_renderer_prepare_result result = preparation_mix_image(images, &image, &signature);
    return result == PL_RENDERER_PREPARE_OK ? preflight_image(p, image, target, signature) : result;
}

enum pl_renderer_prepare_result pl_render_image_mix_prepared(pl_renderer_preparation p,
    const struct pl_frame_mix *images, const struct pl_frame *target)
{
    if (!p || !p->mix)
        return PL_RENDERER_PREPARE_INVALID;
    if (p->synchronous) {
        enum pl_renderer_prepare_result result = pl_renderer_preflight_image_mix(p, images, target);
        if (result != PL_RENDERER_PREPARE_OK)
            return result;
        return pl_render_image_mix(p->rr, images, target, p->snapshot.params)
            ? PL_RENDERER_PREPARE_OK : PL_RENDERER_PREPARE_FAILED;
    }
    if (p->num_sources)
        return render_temporal_mix(p, images, target, true);
    if (images && images->num_frames == 0)
        return render_image_prepared(p, NULL, target, 0);
    const struct pl_frame *image;
    uint64_t signature;
    enum pl_renderer_prepare_result result = preparation_mix_image(images, &image, &signature);
    return result == PL_RENDERER_PREPARE_OK ? render_image_prepared(p, image, target, signature) : result;
}

// Capture graphs use separate shader manifests and observation storage, but
// execute against the live renderer state. Cached source frames are borrowed,
// never re-analysed just to obtain a diagnostic image.
static void capture_shader_state(pl_renderer a, pl_renderer b)
{
    PL_SWAP(a->tone_map_state, b->tone_map_state);
    PL_SWAP(a->dither_state, b->dither_state);
    for (int i = 0; i < 4; i++)
        PL_SWAP(a->grain_state[i], b->grain_state[i]);
}

static bool capture_cache_compatible(pl_renderer_preparation p,
                                     pl_renderer_preparation active)
{
    if (p->snapshot.params->frame_mixer_input != active->snapshot.params->frame_mixer_input ||
        p->mix_direct != active->mix_direct || p->num_sources != active->num_sources)
        return false;
    const struct pl_hook_texture *a = p->mix_frame.prepared_tex;
    const struct pl_hook_texture *b = active->mix_frame.prepared_tex;
    if (!!a != !!b || (a && (a->params.w != b->params.w ||
        a->params.h != b->params.h || a->params.format != b->params.format)))
        return false;
    for (int i = 0; i < p->num_sources; i++) {
        if (!capture_cache_compatible(p->sources[i], active->sources[i]))
            return false;
    }
    return true;
}

struct capture_cache {
    struct cached_frame frame;
    struct pl_hook_texture *storage;
};

static void capture_cache_begin(pl_renderer_preparation p,
                                pl_renderer_preparation active,
                                struct capture_cache *saved)
{
    p->capture_active = active;
    saved->frame = p->mix_frame;
    saved->storage = (struct pl_hook_texture *) p->mix_frame.prepared_tex;
    p->frame_index = active->frame_index;
    p->mix_signature = active->mix_signature;
    p->mix_valid = active->mix_valid;
    if (active->mix_valid)
        p->mix_frame = active->mix_frame;
}

static void capture_cache_end(pl_renderer_preparation p,
                              pl_renderer_preparation active,
                              const struct capture_cache *saved, bool success)
{
    struct pl_hook_texture *dst = (struct pl_hook_texture *) active->mix_frame.prepared_tex;
    if (success) {
        active->frame_index = p->frame_index;
        active->mix_valid = p->mix_valid;
        active->mix_signature = p->mix_signature;
        if (p->mix_valid && p->mix_frame.prepared_tex != dst) {
            // Same-shaped owned storage, so ownership can move without a copy
            // submission or waiting for the GPU. The capture retains the old
            // cache texture until worker cleanup.
            pl_assert(dst && saved->storage);
            PL_SWAP(dst->texture, saved->storage->texture);
            active->mix_frame = p->mix_frame;
            active->mix_frame.prepared_tex = dst;
        }
    } else {
        // A partially executed graph may have advanced analysis state. Never
        // reuse a source cache under assumptions from before that execution.
        active->mix_valid = false;
    }
    p->capture_active = NULL;
    p->mix_frame = saved->frame;
    p->mix_valid = false;
}

static enum pl_renderer_prepare_result render_capture(pl_renderer_preparation p,
    pl_renderer_preparation active, const struct pl_frame *image,
    const struct pl_frame_mix *images, const struct pl_frame *target)
{
    if (!p || !active || p == active || !p->capture_stages || active->capture_stages ||
        p->synchronous || active->synchronous || p->mix != active->mix ||
        p->snapshot.params != active->snapshot.params || p->rr->gpu != active->rr->gpu ||
        !capture_cache_compatible(p, active))
        return PL_RENDERER_PREPARE_INVALID;
    struct capture_cache saved[MAX_MIX_FRAMES + 1];
    capture_cache_begin(p, active, &saved[0]);
    for (int i = 0; i < p->num_sources; i++)
        capture_cache_begin(p->sources[i], active->sources[i], &saved[i + 1]);
    capture_shader_state(p->rr, active->rr);
    enum pl_renderer_prepare_result result = p->mix
        ? pl_render_image_mix_prepared(p, images, target)
        : pl_render_image_prepared(p, image, target);
    capture_shader_state(p->rr, active->rr);
    capture_cache_end(p, active, &saved[0], result == PL_RENDERER_PREPARE_OK);
    for (int i = 0; i < p->num_sources; i++)
        capture_cache_end(p->sources[i], active->sources[i], &saved[i + 1],
                          result == PL_RENDERER_PREPARE_OK);
    return result;
}

enum pl_renderer_prepare_result pl_render_image_prepared_capture(
    pl_renderer_preparation capture, pl_renderer_preparation active,
    const struct pl_frame *image, const struct pl_frame *target)
{
    if (!capture || capture->mix)
        return PL_RENDERER_PREPARE_INVALID;
    return render_capture(capture, active, image, NULL, target);
}

enum pl_renderer_prepare_result pl_render_image_mix_prepared_capture(
    pl_renderer_preparation capture, pl_renderer_preparation active,
    const struct pl_frame_mix *images, const struct pl_frame *target)
{
    if (!capture || !capture->mix)
        return PL_RENDERER_PREPARE_INVALID;
    return render_capture(capture, active, NULL, images, target);
}

int pl_renderer_capture_count(pl_renderer_preparation p, enum pl_hook_stage stage)
{
    if (!p) return 0;
    int count = 0;
    for (int i = 0; i < p->captures.num; i++)
        count += p->captures.elem[i].image.stage == stage;
    for (int i = 0; i < p->num_sources; i++)
        count += pl_renderer_capture_count(p->sources[i], stage);
    return count;
}

static bool get_capture(pl_renderer_preparation p, enum pl_hook_stage stage,
                        int *index, struct pl_renderer_capture *out)
{
    if (p->captures_valid) {
        for (int i = 0; i < p->captures.num; i++) {
            const struct pl_renderer_capture *capture = &p->captures.elem[i].image;
            if (capture->stage == stage && capture->texture && (*index)-- == 0) {
                *out = *capture;
                return true;
            }
        }
    }
    for (int i = 0; p->captures_valid && i < p->num_capture_sources; i++) {
        if (get_capture(p->sources[p->capture_sources[i]], stage, index, out))
            return true;
    }
    return false;
}

bool pl_renderer_get_capture(pl_renderer_preparation p, enum pl_hook_stage stage,
                             int index, struct pl_renderer_capture *out)
{
    if (!p || !out || index < 0)
        return false;
    *out = (struct pl_renderer_capture) {0};
    return get_capture(p, stage, &index, out);
}

// External mixers share the prepared source-cache/output builders, but have an
// explicit request lifecycle instead of the ordinary synchronous filter path.
struct pl_renderer_mixer_t {
    pl_renderer_preparation graph;
    pl_mixer mixer;
    struct pl_mixer_requirements requirements;
    struct pl_hook_texture output;
    struct pl_tex_t output_metadata;
    struct pl_frame image;
    struct cached_frame mixed;
    struct pl_mixer_frame inputs[MAX_MIX_FRAMES];
    uint64_t allocations[MAX_MIX_FRAMES], contents[MAX_MIX_FRAMES];
    struct pl_mixer_job_params request;
    pl_mixer_job job;
    enum pl_mixer_status status;
    unsigned leases;
    // COMPLETION_ORDERED: finished requests whose GPU work may still run;
    // retire releases them once poll reports completion.
    bool ordered;
    pl_mixer_job retiring[PL_RENDERER_MIXER_MAX_IN_FLIGHT];
    int num_retiring;
    // Fixed job record pool. Each admitted request (active or retiring) holds
    // one record, so PL_RENDERER_MIXER_MAX_IN_FLIGHT records bound it.
    struct pl_mixer_job_t jobs[PL_RENDERER_MIXER_MAX_IN_FLIGHT];
    uint64_t epoch;
    bool have_epoch, active, submitted;
    const struct pl_custom_lut *target_lut;
    uint64_t target_lut_signature;
    enum pl_lut_type target_lut_type;
    pl_icc_object target_icc;
};
static atomic_uint_fast64_t mixer_identity = 1;
static uint64_t mixer_next_identity(void)
{
    return atomic_fetch_add_explicit(&mixer_identity, 1, memory_order_relaxed);
}
pl_static_assert(PL_MIXER_JOB_MAX_FRAMES == MAX_MIX_FRAMES);
static pl_mixer_job mixer_free_job(pl_renderer_mixer m)
{
    for (int i = 0; i < PL_ARRAY_SIZE(m->jobs); i++) {
        if (!m->jobs[i].mixer)
            return &m->jobs[i];
    }
    return NULL;
}
static void mixer_lease(void *priv)
{
    ((pl_renderer_mixer)priv)->leases++;
}
static void mixer_unlease(void *priv)
{
    pl_renderer_mixer m = priv;
    pl_assert(m->leases);
    m->leases--;
}
static enum pl_mixer_status mixer_prepare_status(enum pl_renderer_prepare_result r)
{
    switch (r) {
    case PL_RENDERER_PREPARE_OK: return PL_MIXER_OK;
    case PL_RENDERER_PREPARE_UNSUPPORTED: return PL_MIXER_UNSUPPORTED;
    case PL_RENDERER_PREPARE_INVALID:
    case PL_RENDERER_PREPARE_NOT_READY: return PL_MIXER_INVALID;
    default: return PL_MIXER_FAILED;
    }
}
static enum pl_renderer_prepare_result mixer_output(pl_renderer_mixer m,
    const struct pl_frame *target, bool execute)
{
    pl_renderer_preparation p = m->graph;
    enum pl_render_error errors = p->rr->errors;
    p->checking = !execute;
    p->executing = execute;
    p->result = PL_RENDERER_PREPARE_OK;
    const float weight = 1.0f;
    enum pl_renderer_prepare_result r = temporal_output(p, &m->image, target,
                                                       &m->mixed, &weight, 1, 1.0f);
    p->checking = p->executing = false;
    if (!execute) {
        p->rr->errors = errors;
        p->result = PL_RENDERER_PREPARE_OK;
    }
    return r;
}
enum pl_renderer_prepare_result pl_renderer_mixer_describe(
    pl_renderer rr, pl_mixer mixer, const struct pl_frame_mix *images,
    const struct pl_frame *target, const struct pl_renderer_snapshot *snapshot,
    pl_renderer_mixer *out)
{
    if (out) *out = NULL;
    if (!out || !rr || !mixer || pl_mixer_get_gpu(mixer) != rr->gpu || !target ||
        !preparation_snapshot_valid(snapshot) || !images || !images->frames ||
        !images->signatures || images->num_frames <= 0)
        return PL_RENDERER_PREPARE_INVALID;
    const struct pl_mixer_requirements *q = pl_mixer_get_requirements(mixer);
    if (snapshot->mode != PL_RENDERER_PREPARE_ASYNC || snapshot->params->disable_fbos ||
        images->num_frames > MAX_MIX_FRAMES || images->num_frames > q->max_frames ||
        q->format->num_components != 4 ||
        !(q->format->caps & PL_FMT_CAP_SAMPLEABLE) || !(q->format->caps & PL_FMT_CAP_RENDERABLE))
        return PL_RENDERER_PREPARE_UNSUPPORTED;
    if (linear_mixer_input(snapshot->params) != (q->domain == PL_MIXER_COLOR_LINEAR))
        return PL_RENDERER_PREPARE_INVALID;
    // A cache-space image currently has no source rotation metadata. Reject
    // rotated sources until that layout is represented explicitly in this API.
    for (int i = 0; i < images->num_frames; i++) {
        if (!images->frames[i]) return PL_RENDERER_PREPARE_INVALID;
        if (pl_rotation_normalize(images->frames[i]->rotation))
            return PL_RENDERER_PREPARE_UNSUPPORTED;
    }
    pl_renderer_mixer m = pl_zalloc_ptr(NULL, m);
    m->mixer = mixer;
    pl_mixer_retain(mixer);
    m->requirements = *q;
    m->ordered = q->completion == PL_MIXER_COMPLETION_ORDERED;
    m->target_lut = target->lut;
    m->target_lut_signature = target->lut ? target->lut->signature : 0;
    m->target_lut_type = target->lut_type;
    m->target_icc = target->icc;
    pl_renderer_preparation p = pl_zalloc_ptr(NULL, p);
    m->graph = p;
    p->snapshot = *snapshot;
    snapshot->retain(snapshot->owner);
    p->rr = pl_renderer_create(rr->log, rr->gpu);
    p->mix = true;
    p->sources = pl_zalloc(p, images->num_frames * sizeof(*p->sources));
    enum pl_renderer_prepare_result result = PL_RENDERER_PREPARE_OK;
    for (int i = 0; i < images->num_frames; i++) {
        result = describe_image_external(p->rr, images->frames[i], target, snapshot,
            &p->sources[i], true, images->signatures[i], true, 0, q);
        if (result != PL_RENDERER_PREPARE_OK) goto error;
        p->num_sources++;
        const struct cached_frame *f = &p->sources[i]->mix_frame;
        if (!f->prepared_tex || p->sources[i]->mix_direct) {
            result = PL_RENDERER_PREPARE_UNSUPPORTED; goto error;
        }
        if (i && (f->prepared_tex->params.w != m->output.params.w ||
                  f->prepared_tex->params.h != m->output.params.h)) {
            result = PL_RENDERER_PREPARE_UNSUPPORTED; goto error;
        }
        if (!i) {
            m->output = *f->prepared_tex;
            m->mixed = *f;
        }
        m->allocations[i] = mixer_next_identity();
    }
    m->output.texture = NULL;
    m->output_metadata.params = m->output.params;
    m->output_metadata.sampler_type = m->output.sampler_type;
    m->mixed.prepared_tex = &m->output;
    m->mixed.comps = 4;
    // Keep the first source's inferred color metadata for output hook mapping
    // arguments, while the sampled image remains the already-rendered cache.
    struct pass_state reference = {
        .rr = p->rr, .preparation = p->sources[0], .params = snapshot->params,
        .image = *images->frames[0], .target = *target,
    };
    if (!pass_init(&reference, false)) {
        pass_uninit(&reference);
        result = PL_RENDERER_PREPARE_INVALID; goto error;
    }
    struct pl_color_space source_color = reference.image.color;
    pass_uninit(&reference);
    m->image = (struct pl_frame) {
        .num_planes = 1,
        .planes = {{.texture = &m->output_metadata, .components = 4,
                    .component_mapping = {0, 1, 2, 3}}},
        .repr = {.sys = PL_COLOR_SYSTEM_RGB, .levels = PL_COLOR_LEVELS_PC,
                 .alpha = PL_ALPHA_PREMULTIPLIED},
        .color = source_color,
    };
    const float weight = 1.0f;
    result = temporal_output(p, &m->image, target, &m->mixed, &weight, 1, 1.0f);
    if (result != PL_RENDERER_PREPARE_OK) goto error;
    m->request.output_allocation_id = mixer_next_identity();
    *out = m;
    return PL_RENDERER_PREPARE_OK;
error:
    pl_renderer_mixer_destroy(&m);
    return result;
}
enum pl_renderer_prepare_result pl_renderer_mixer_stage(pl_renderer_mixer m)
{
    if (!m || m->graph->submitted || m->output.texture ||
        m->graph->result != PL_RENDERER_PREPARE_OK) return PL_RENDERER_PREPARE_INVALID;
    m->output.texture = pl_tex_create(m->graph->rr->gpu, &m->output.params);
    if (!m->output.texture) {
        prepare_fail(m->graph, PL_RENDERER_PREPARE_FAILED, "external mixer output allocation failed");
        return PL_RENDERER_PREPARE_FAILED;
    }
    m->mixed.tex = m->output.texture;
    return pl_renderer_prepare_submit(m->graph);
}
enum pl_pass_prepare_state pl_renderer_mixer_prepare_poll(pl_renderer_mixer m)
{
    return m ? pl_renderer_prepare_poll(m->graph) : PL_PASS_PREPARE_FAILED;
}
static bool mixer_target_configuration_matches(pl_renderer_mixer m, const struct pl_frame *target)
{
    return target->lut == m->target_lut && target->lut_type == m->target_lut_type &&
        (target->lut ? target->lut->signature : 0) == m->target_lut_signature &&
        target->icc == m->target_icc;
}
enum pl_mixer_status pl_renderer_mixer_begin(pl_renderer_mixer m,
    const struct pl_frame_mix *images, const double *source_pts, double pts,
    uint64_t epoch, const struct pl_frame *target)
{
    if (!m || !images || !source_pts || !target || !images->frames ||
        !images->signatures || !isfinite(pts)) return PL_MIXER_INVALID;
    // Ordered completion: earlier jobs' leases do not block the next request;
    // the GPU orders reuse of their images. Their count is bounded.
    if (m->active || (!m->ordered && m->leases)) return PL_MIXER_BUSY;
    // Every job record is held by a request still running: the pool is
    // exhausted. Report BUSY at once; never wait for one to retire.
    if (!mixer_free_job(m)) return PL_MIXER_BUSY;
    if (m->ordered && (uint32_t) m->num_retiring >= m->requirements.max_in_flight)
        return PL_MIXER_BUSY;
    if (!mixer_target_configuration_matches(m, target)) return PL_MIXER_INVALID;
    pl_renderer_preparation p = m->graph;
    if (images->num_frames <= 0 || images->num_frames > m->requirements.max_frames ||
        images->num_frames > p->num_sources)
        return PL_MIXER_INVALID;
    enum pl_pass_prepare_state ready = pl_renderer_prepare_poll(p);
    if (ready != PL_PASS_PREPARE_READY)
        return ready == PL_PASS_PREPARE_PENDING ? PL_MIXER_PENDING : PL_MIXER_FAILED;
    for (int i = 0; i < images->num_frames; i++) {
        if (!images->frames[i] || !isfinite(source_pts[i]) ||
            (i && source_pts[i] <= source_pts[i - 1])) return PL_MIXER_INVALID;
        if (pl_rotation_normalize(images->frames[i]->rotation)) return PL_MIXER_UNSUPPORTED;
    }
    // Cache comparisons must use the same inferred target metadata as source
    // rendering. Raw unspecified HDR fields otherwise force source acquisition
    // again even when the prepared cache contains the required frame.
    struct pass_state probe = {
        .rr = p->rr, .preparation = p, .params = p->snapshot.params,
        .image = *images->frames[0], .target = *target,
    };
    if (!pass_init(&probe, false)) {
        pass_uninit(&probe); return PL_MIXER_INVALID;
    }
    struct pl_frame normalized_target = probe.target;
    struct pl_color_space source_color = probe.image.color;
    pass_uninit(&probe);
    // Source-only graphs use target metadata, never the destination image.
    // Acquire the actual presentation destination only when finish consumes it.
    normalized_target.acquire = NULL;
    normalized_target.release = NULL;
    target = &normalized_target;
    if (!m->have_epoch || m->epoch != epoch) {
        for (int i = 0; i < p->num_sources; i++) p->sources[i]->mix_valid = false;
        m->epoch = epoch; m->have_epoch = true;
    }
    // Reserve cache hits before assigning miss slots. Never overwrite a cache
    // slot while an external request owns it (active/leases checked above).
    int slots[MAX_MIX_FRAMES]; bool used[MAX_MIX_FRAMES] = {0};
    for (int i = 0; i < images->num_frames; i++) {
        slots[i] = -1;
        for (int j = 0; j < p->num_sources; j++) {
            if (!used[j] && p->sources[j]->mix_valid &&
                p->sources[j]->mix_signature == images->signatures[i]) {
                slots[i] = j; used[j] = true; break;
            }
        }
    }
    for (int i = 0; i < images->num_frames; i++) {
        if (slots[i] < 0) {
            // A miss slot is chosen by passing preflight; it needs no second one.
            for (int j = 0; j < p->num_sources; j++) {
                if (used[j]) continue;
                if (preflight_image(p->sources[j], images->frames[i], target,
                                    images->signatures[i]) == PL_RENDERER_PREPARE_OK) {
                    slots[i] = j; used[j] = true; break;
                }
            }
            if (slots[i] < 0) return PL_MIXER_INVALID;
            continue;
        }
        enum pl_renderer_prepare_result result = preflight_image(p->sources[slots[i]],
            images->frames[i], target, images->signatures[i]);
        if (result != PL_RENDERER_PREPARE_OK) return mixer_prepare_status(result);
    }
    // Validate output before executing any source graph.
    m->image.color = source_color;
    enum pl_renderer_prepare_result result = mixer_output(m, target, false);
    if (result != PL_RENDERER_PREPARE_OK) return mixer_prepare_status(result);
    for (int i = 0; i < images->num_frames; i++) {
        int slot = slots[i];
        pl_renderer_preparation source = p->sources[slot];
        bool hit = source->mix_valid && source->mix_signature == images->signatures[i] &&
                   cache_color_equal(&source->mix_frame, target, p->snapshot.params);
        source->frame_index = p->frame_index;
        result = render_image_prepared(source, images->frames[i], target, images->signatures[i]);
        if (result != PL_RENDERER_PREPARE_OK) return mixer_prepare_status(result);
        p->frame_index = source->frame_index;
        if (!hit) m->contents[slot] = mixer_next_identity();
        const struct cached_frame *f = &source->mix_frame;
        m->inputs[i] = (struct pl_mixer_frame) {
            .texture = f->prepared_tex->texture, .pts = source_pts[i],
            .content_id = m->contents[slot], .allocation_id = m->allocations[slot],
        };
        if (!i) {
            m->mixed.color = f->color;
            m->mixed.target_color = f->target_color;
            m->mixed.profile = target->profile;
            m->image.color = source_color;
        }
    }
    m->request = (struct pl_mixer_job_params) {
        .epoch = epoch, .pts = pts, .frames = m->inputs, .num_frames = images->num_frames,
        .output = m->output.texture, .output_allocation_id = m->request.output_allocation_id,
        .color = m->mixed.color, .alpha = PL_ALPHA_PREMULTIPLIED,
        .owner = m, .retain = mixer_lease, .release = mixer_unlease,
    };
    m->active = true;
    m->submitted = false;
    m->status = PL_MIXER_INVALID; // prepared, not yet submitted
    return PL_MIXER_OK;
}
enum pl_mixer_status pl_renderer_mixer_submit(pl_renderer_mixer m)
{
    if (!m || !m->active || m->submitted)
        return PL_MIXER_INVALID;
    m->submitted = true;
    m->status = pl_mixer_submit(m->mixer, &m->request, mixer_free_job(m), &m->job);
    return m->status;
}
enum pl_mixer_status pl_renderer_mixer_poll(pl_renderer_mixer m)
{
    if (!m || !m->active || !m->job) return PL_MIXER_INVALID;
    m->status = pl_mixer_poll(m->job);
    return m->status;
}
enum pl_mixer_status pl_renderer_mixer_discard(pl_renderer_mixer m)
{
    if (!m || !m->active) return PL_MIXER_INVALID;
    if (m->ordered && m->job && m->status == PL_MIXER_SUBMITTED) {
        // Submitted work completes on the GPU; retire releases it.
        m->retiring[m->num_retiring++] = m->job;
        m->job = NULL;
        m->active = false;
        return PL_MIXER_OK;
    }
    if (m->job) {
        enum pl_mixer_status s = pl_mixer_job_destroy(&m->job);
        if (s != PL_MIXER_OK) return s;
    }
    if (!m->ordered && m->leases) return PL_MIXER_BUSY;
    m->active = false;
    return PL_MIXER_OK;
}

enum pl_mixer_status pl_renderer_mixer_retire(pl_renderer_mixer m, uint32_t *failed)
{
    if (failed) *failed = 0;
    if (!m) return PL_MIXER_INVALID;
    int kept = 0;
    for (int i = 0; i < m->num_retiring; i++) {
        pl_mixer_job job = m->retiring[i];
        enum pl_mixer_status s = pl_mixer_poll(job);
        if (s == PL_MIXER_OK || s == PL_MIXER_FAILED) {
            if (s == PL_MIXER_FAILED && failed) (*failed)++;
            pl_mixer_job_destroy(&job);
            continue;
        }
        m->retiring[kept++] = job;
    }
    m->num_retiring = kept;
    return kept ? PL_MIXER_SUBMITTED : PL_MIXER_OK;
}
static bool mixer_target_matches(pl_renderer_mixer m, const struct pl_frame *target)
{
    struct pass_state pass = {
        .rr = m->graph->rr, .preparation = m->graph,
        .params = m->graph->snapshot.params, .image = m->image, .target = *target,
    };
    bool ok = mixer_target_configuration_matches(m, target) && pass_init(&pass, false) &&
        cache_color_equal(&m->mixed, &pass.target, pass.params) &&
        pl_icc_profile_equal(&m->mixed.profile, &pass.target.profile);
    pass_uninit(&pass);
    return ok;
}
enum pl_mixer_status pl_renderer_mixer_finish(pl_renderer_mixer m, const struct pl_frame *target)
{
    if (!m || !target || !m->active || !m->job) return PL_MIXER_INVALID;
    // An ordered job's output is consumable once submitted: libplacebo's use
    // waits on the semaphore its images were returned with.
    const bool consumable = m->status == PL_MIXER_OK || (m->ordered && m->status == PL_MIXER_SUBMITTED);
    if (!consumable) return m->status;
    if (!m->ordered && m->leases > 1) return PL_MIXER_BUSY;
    if (!mixer_target_matches(m, target)) return PL_MIXER_INVALID;
    enum pl_renderer_prepare_result result = mixer_output(m, target, false);
    if (result != PL_RENDERER_PREPARE_OK) return mixer_prepare_status(result);
    struct pass_state access = {.rr = m->graph->rr, .target = *target};
    if (!acquire_frame(&access, &access.target, &access.acquired.target)) {
        pass_uninit(&access); return PL_MIXER_FAILED;
    }
    // Recheck acquisition changes before output GPU work. Without an acquire
    // callback the target is unchanged and the checks above still hold.
    if (target->acquire) {
        if (!mixer_target_matches(m, &access.target)) {
            pass_uninit(&access); return PL_MIXER_INVALID;
        }
        result = mixer_output(m, &access.target, false);
    }
    if (result == PL_RENDERER_PREPARE_OK) result = mixer_output(m, &access.target, true);
    pass_uninit(&access);
    if (result != PL_RENDERER_PREPARE_OK) return mixer_prepare_status(result);
    return pl_renderer_mixer_discard(m);
}
enum pl_mixer_status pl_renderer_mixer_destroy(pl_renderer_mixer *ptr)
{
    if (!ptr || !*ptr) return PL_MIXER_INVALID;
    pl_renderer_mixer m = *ptr;
    if (m->active || m->leases || m->job || m->num_retiring) return PL_MIXER_BUSY;
    pl_tex_destroy(m->graph->rr->gpu, &m->output.texture);
    pl_renderer_prepare_destroy(&m->graph);
    pl_mixer_release(m->mixer);
    pl_free(m); *ptr = NULL;
    return PL_MIXER_OK;
}
