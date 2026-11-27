#pragma once
#include <libplacebo/frame_mixer.h>
struct blend_stats {
    unsigned submissions, polls, releases, instances;
    uint64_t content[2], allocation[2], epoch;
    bool hold, fail;
};
struct blend_config {
    enum pl_mixer_color_domain domain;
    float gain;
    struct blend_stats *stats;
    // Declare PL_MIXER_COMPLETION_ORDERED: submit returns SUBMITTED. The
    // fixture dispatches through libplacebo itself, so libplacebo's later use
    // of its images is already GPU-ordered after its writes.
    bool ordered;
    // Declared max_in_flight; zero declares 2.
    uint32_t max_in_flight;
};
// Exported by the fixture library; priv is NULL and must be set to a
// struct blend_config that outlives the created instance.
#define TEST_BLEND_DESCRIPTOR "test_blend_descriptor"
typedef const struct pl_mixer_descriptor *(*test_blend_descriptor_fn)(void);
const struct pl_mixer_descriptor *test_blend_descriptor(void);
