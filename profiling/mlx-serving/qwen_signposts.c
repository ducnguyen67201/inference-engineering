#include <stdbool.h>
#include <os/signpost.h>

static os_log_t profile_log;

os_signpost_id_t qwen_signpost_begin(bool prefill) {
    if (profile_log == NULL) {
        profile_log = os_log_create(
            "inference-engineering.qwen", OS_LOG_CATEGORY_POINTS_OF_INTEREST);
    }

    os_signpost_id_t interval = os_signpost_id_generate(profile_log);
    if (prefill) {
        os_signpost_interval_begin(profile_log, interval, "Prefill");
    } else {
        os_signpost_interval_begin(profile_log, interval, "Decode");
    }
    return interval;
}

void qwen_signpost_end(bool prefill, os_signpost_id_t interval) {
    if (prefill) {
        os_signpost_interval_end(profile_log, interval, "Prefill");
    } else {
        os_signpost_interval_end(profile_log, interval, "Decode");
    }
}
