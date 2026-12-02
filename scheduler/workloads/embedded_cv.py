"""Rough detector-style embedded CV trace for the singleton Jetson preset.

These are hand-selected timing budgets, not measurements or a named model's
benchmark. All stages share one serialized resource; CPU/GPU overlap, camera
capture, local-memory traffic, and internal NoC activity are not simulated.
"""

from speculative.event_model import Event, EventTrace, EventType
from workloads.single_processor import MAX_ARRIVAL_US


def build_embedded_cv(
    frames: int = 30,
    frame_interval_us: int = 33333,
    preprocess_us: int = 2000,
    inference_us: int = 20000,
    postprocess_us: int = 3000,
) -> EventTrace:
    """Build an in-order batch-1 stream: preprocess -> inference -> postprocess.

    Assume a small FP16 detector with 640x640 RGB input. Preprocessing represents
    resize/normalize, and postprocessing represents box decode/NMS. Durations are
    fixed per frame, with no frame dropping or bounded queue. A later frame waits
    for both its release and the previous frame's completion, including overload.
    """
    if type(frames) is not int or frames < 1:
        raise ValueError("frames must be a positive integer")
    if type(frame_interval_us) is not int or frame_interval_us < 0:
        raise ValueError("frame_interval_us must be a non-negative integer")
    if max(1, frames - 1) * frame_interval_us > MAX_ARRIVAL_US:
        raise ValueError("frame release times must fit uint64 nanoseconds")
    stages = (
        ("preprocess", preprocess_us),
        ("inference", inference_us),
        ("postprocess", postprocess_us),
    )
    for name, duration in stages:
        if type(duration) is not int or not 0 < duration <= MAX_ARRIVAL_US:
            raise ValueError(
                f"{name}_us must be a positive integer <= {MAX_ARRIVAL_US}"
            )

    events = []
    for frame in range(frames):
        for stage, duration in stages:
            event_id = len(events)
            events.append(
                Event(
                    event_id=event_id,
                    event_type=EventType.COMPUTE,
                    rank=0,
                    name=f"frame{frame}_{stage}",
                    dependencies=[event_id - 1] if event_id else [],
                    duration_us=duration,
                    arrival_us=frame * frame_interval_us,
                )
            )
    trace = EventTrace(
        num_ranks=1,
        events=events,
        parameters={
            "workload": "embedded_cv",
            "target_config": "jetson_orin_nano",
            "timing_source": "rough_synthetic_estimate_not_measured",
            "model": "generic_small_detector_not_a_calibrated_named_model",
            "batch_size": 1,
            "input_shape_nhwc": [1, 640, 640, 3],
            "inference_precision": "fp16_assumed",
            "frames": frames,
            "frame_interval_us": frame_interval_us,
            "stage_durations_us": dict(stages),
            "frame_compute_us": sum(duration for _, duration in stages),
            "compute_resources": 1,
            "compute_segmentation": "preprocess -> inference -> postprocess",
            "frame_order": "serialized_in_order_no_dropping",
            "scheduling_overhead_us": 0,
            "assumptions": [
                "Hand-selected fixed budgets, not derived from peak FLOPS or INT8 TOPS.",
                "Input shape and FP16 precision are descriptive, not timing inputs.",
                "All stages share one non-preemptive resource; no CPU/GPU overlap.",
                "No camera capture, memory/NoC traffic, capacity, DVFS, or thermal model.",
            ],
        },
    )
    trace.validate()
    return trace
