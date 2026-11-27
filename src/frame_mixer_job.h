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

#include <libplacebo/frame_mixer.h>

// Longest mix one job record holds; equal to the renderer's contributor limit.
#define PL_MIXER_JOB_MAX_FRAMES 16

// One external mixer job. The caller owns the storage: pl_renderer_mixer keeps
// a fixed pool, so submission allocates nothing. A record is free while
// `mixer` is NULL.
typedef struct pl_mixer_job_t *pl_mixer_job;
struct pl_mixer_job_t {
    pl_mixer mixer;
    struct pl_mixer_job_params params;
    void *ticket;
    enum pl_mixer_status status;
    struct pl_mixer_frame frames[PL_MIXER_JOB_MAX_FRAMES];
};

// Admits one job into the free `record`. On OK, PENDING or SUBMITTED the record
// holds the job and *out is set to it; otherwise the record stays free and
// *out is NULL. A record that already holds a job is rejected with BUSY.
enum pl_mixer_status pl_mixer_submit(pl_mixer, const struct pl_mixer_job_params *,
                                     pl_mixer_job record, pl_mixer_job *out);
enum pl_mixer_status pl_mixer_poll(pl_mixer_job);
// BUSY preserves pending jobs and their leases. No implicit cancellation or
// wait. OK frees the record and clears *job.
enum pl_mixer_status pl_mixer_job_destroy(pl_mixer_job *job);
