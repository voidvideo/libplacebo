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

#include <libplacebo/utils/frame_queue.h>

// Plan from the queue's own FPS/VPS estimates instead of a declared cadence.
// Not public: applications declare cadence with `pl_queue_plan_prepare`. The
// tests use it to compare plan selection against `pl_queue_update`.
//
// Does not pull, map, cull, update estimates/hysteresis, or change queue target.
// Params are copied; timeout/get_frame/priv are not used. On EMPTY/BOOTSTRAP/ERROR,
// *out_plan is NULL. A pending plan freezes the support rule, not its current
// available members. Re-inspection does not commit any selection transition.
enum pl_queue_plan_status pl_queue_plan_inspect(pl_queue queue,
    const struct pl_queue_params *params, pl_queue_plan *out_plan);
