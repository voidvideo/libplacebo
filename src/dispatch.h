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

#include "common.h"

// Like `pl_dispatch_begin`, but has an extra `unique` parameter. If this is
// true, the generated shader will be uniquely namespaced `unique` and may be
// freely merged with other shaders (`sh_subpass`). Otherwise, all shaders have
// the same namespace and merging them is an error.
pl_shader pl_dispatch_begin_ex(pl_dispatch dp, bool unique);

// Set the `dynamic_constants` field for newly created `pl_shader` objects.
//
// This is a private API because it's sort of clunky/stateful.
void pl_dispatch_mark_dynamic(pl_dispatch dp, bool dynamic);

// Phase in which a failed dispatch preparation stopped. Used by the tests.
enum pl_pass_prepare_phase pl_dispatch_prepare_failure_phase(pl_dispatch_preparation request);

// Internal read-only description for renderer preflight diagnostics.
const struct pl_pass_params *pl_dispatch_prepared_params(pl_dispatch_prepared prepared);

// Renderer preflight against a prepared entry. Validates the dispatch exactly
// like the matching `pl_dispatch_*_prepared` call without compiling, executing
// or submitting anything, and consumes the shader. An unchanged pass is
// accepted from its signature without materializing shader text. On a
// rejected identity, the text is materialized only to log the first
// difference; NOT_READY then also returns that rebuilt description in
// `*diagnostic` when it is non-NULL (owned by the caller).
enum pl_dispatch_result pl_dispatch_check_finish(pl_dispatch dp,
    pl_dispatch_prepared prepared, const struct pl_dispatch_params *params,
    const struct pl_tex_params *target, pl_dispatch_description *diagnostic);
enum pl_dispatch_result pl_dispatch_check_compute(pl_dispatch dp,
    pl_dispatch_prepared prepared, const struct pl_dispatch_compute_params *params,
    pl_dispatch_description *diagnostic);
enum pl_dispatch_result pl_dispatch_check_vertex(pl_dispatch dp,
    pl_dispatch_prepared prepared, const struct pl_dispatch_vertex_params *params,
    const struct pl_tex_params *target, pl_dispatch_description *diagnostic);

// Process-wide count of shader texts materialized by dispatch (new passes,
// descriptions and rejected-identity diagnostics). Observability for tests.
uint64_t pl_dispatch_text_builds(void);
