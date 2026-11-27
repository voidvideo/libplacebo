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
 * License along with libplacebo. If not, see <http://www.gnu.org/licenses/>.
 */

#pragma once

#include <libplacebo/renderer.h>

// Single-image prepared rendering. Not public: applications use the `_mix`
// entry points in renderer.h. The tests drive the single-image graph through
// these; they follow the same contracts as their `_mix` counterparts.
enum pl_renderer_prepare_result pl_renderer_describe_image(
    pl_renderer renderer, const struct pl_frame *image, const struct pl_frame *target,
    const struct pl_renderer_snapshot *snapshot, pl_renderer_preparation *out);
enum pl_renderer_prepare_result pl_renderer_preflight_image(
    pl_renderer_preparation preparation, const struct pl_frame *image,
    const struct pl_frame *target);
enum pl_renderer_prepare_result pl_render_image_prepared(
    pl_renderer_preparation preparation, const struct pl_frame *image,
    const struct pl_frame *target);
enum pl_renderer_prepare_result pl_renderer_describe_image_capture(
    pl_renderer renderer, const struct pl_frame *image, const struct pl_frame *target,
    const struct pl_renderer_snapshot *snapshot, enum pl_hook_stage stages,
    pl_renderer_preparation *out);
enum pl_renderer_prepare_result pl_render_image_prepared_capture(
    pl_renderer_preparation capture, pl_renderer_preparation active,
    const struct pl_frame *image, const struct pl_frame *target);
