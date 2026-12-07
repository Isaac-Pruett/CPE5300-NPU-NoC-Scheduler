# syntax=docker/dockerfile:1
FROM ubuntu:24.04 AS simulator

ARG DEBIAN_FRONTEND=noninteractive
ARG ASTRA_SIM_REF=4ce9ecfe746a3ee5fe47559a11d91644d641fa7f
ARG BUILD_JOBS=4
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates git build-essential cmake libboost-program-options-dev \
    protobuf-compiler libprotobuf-dev python3 python3-venv \
    python3-dev libopenmpi-dev openmpi-bin \
    && rm -rf /var/lib/apt/lists/*

# The host's old/incomplete submodule and generated binaries are never used.
RUN git init /opt/astra-sim \
    && git -C /opt/astra-sim remote add origin https://github.com/astra-sim/astra-sim.git \
    && git -C /opt/astra-sim fetch --depth 1 origin "${ASTRA_SIM_REF}" \
    && git -C /opt/astra-sim checkout --detach FETCH_HEAD \
    && git -C /opt/astra-sim submodule update --init --recursive --depth 1 \
    extern/graph_frontend/chakra extern/network_backend/analytical \
    extern/network_backend/ns-3 \
    extern/remote_memory_backend/analytical extern/helper/fmt extern/helper/spdlog \
    && git -C /opt/astra-sim rev-parse HEAD > /opt/astra-sim-revision

# FullyConnected already supports one device, but the upstream parser rejects it.
COPY patches/analytical-single-endpoint.patch /tmp/analytical-single-endpoint.patch
RUN git -C /opt/astra-sim/extern/network_backend/analytical apply --check /tmp/analytical-single-endpoint.patch \
    && git -C /opt/astra-sim/extern/network_backend/analytical apply /tmp/analytical-single-endpoint.patch \
    && python3 -c "from pathlib import Path; p = Path('/opt/astra-sim-revision'); p.write_text(p.read_text().strip() + '+analytical-single-endpoint-v1\\n')"

# Opt-in event telemetry records the simulator's own dependency-ready/start/end ticks.
COPY patches/astra-event-timing.patch /tmp/astra-event-timing.patch
RUN git -C /opt/astra-sim apply --check /tmp/astra-event-timing.patch \
    && git -C /opt/astra-sim apply /tmp/astra-event-timing.patch \
    && python3 -c "from pathlib import Path; p = Path('/opt/astra-sim-revision'); p.write_text(p.read_text().strip() + '+event-timing-v1\\n')"

# Release events at arrival_us without creating fake compute or communication work.
COPY patches/astra-arrivals.patch /tmp/astra-arrivals.patch
RUN git -C /opt/astra-sim apply --check /tmp/astra-arrivals.patch \
    && git -C /opt/astra-sim apply /tmp/astra-arrivals.patch \
    && python3 -c "from pathlib import Path; p = Path('/opt/astra-sim-revision'); p.write_text(p.read_text().strip() + '+arrivals-v1\\n')"

# Use runtime-selectable Python arbitration instead of the incompatible tag-based
# phase-aware analytical patches; transfer metadata preserves each chunk's phase.
# Embed the same Python scheduler implementations in compute and network queues.
COPY patches/analytical-python-scheduler.patch /tmp/analytical-python-scheduler.patch
RUN git -C /opt/astra-sim/extern/network_backend/analytical apply --check /tmp/analytical-python-scheduler.patch \
    && git -C /opt/astra-sim/extern/network_backend/analytical apply /tmp/analytical-python-scheduler.patch \
    && python3 -c "from pathlib import Path; p = Path('/opt/astra-sim-revision'); p.write_text(p.read_text().strip() + '+runtime-network-policy-v1\\n')"
COPY patches/astra-transfer-phase.patch /tmp/astra-transfer-phase.patch
RUN git -C /opt/astra-sim apply --check /tmp/astra-transfer-phase.patch \
    && git -C /opt/astra-sim apply /tmp/astra-transfer-phase.patch \
    && python3 -c "from pathlib import Path; p = Path('/opt/astra-sim-revision'); p.write_text(p.read_text().strip() + '+astra-transfer-phase-v1\\n')"
COPY patches/astra-compute-policy.patch /tmp/astra-compute-policy.patch
RUN git -C /opt/astra-sim apply --check /tmp/astra-compute-policy.patch \
    && git -C /opt/astra-sim apply /tmp/astra-compute-policy.patch \
    && python3 -c "from pathlib import Path; p = Path('/opt/astra-sim-revision'); p.write_text(p.read_text().strip() + '+runtime-compute-policy-v1\\n')"


# Generate BOTH bindings with the container's protoc. No host protobuf ABI leaks.
RUN cd /opt/astra-sim/extern/graph_frontend/chakra/schema/protobuf \
    && protoc --cpp_out=. --python_out=. et_def.proto \
    && cmake -S /opt/astra-sim/build/astra_analytical -B /opt/astra-build \
    -DBUILDTARGET=all -DCMAKE_BUILD_TYPE=Release \
    && cmake --build /opt/astra-build --parallel "${BUILD_JOBS}"

# Phase-aware packet-level arbitration: the HPCC/ns-3 switch already serves lower
# priority groups first at egress; this patch places decode-class flows (tag at or
# above the decode band) in a higher-priority queue than bulk KV traffic.
COPY patches/astra-ns3-phase-aware-pg.patch /tmp/astra-ns3-phase-aware-pg.patch
RUN git -C /opt/astra-sim apply --check /tmp/astra-ns3-phase-aware-pg.patch \
    && git -C /opt/astra-sim apply /tmp/astra-ns3-phase-aware-pg.patch \
    && python3 -c "from pathlib import Path; p = Path('/opt/astra-sim-revision'); p.write_text(p.read_text().strip() + '+ns3-phase-aware-pg-v1\\n')"

# The ns-3 build bypasses the analytical CMake wrapper, so the shared ASTRA
# target must declare the Python embedding dependency introduced by Workload.cc.
COPY patches/astra-shared-python-embedding.patch /tmp/astra-shared-python-embedding.patch
RUN git -C /opt/astra-sim apply --check /tmp/astra-shared-python-embedding.patch \
    && git -C /opt/astra-sim apply /tmp/astra-shared-python-embedding.patch

# Build the ns-3 (HPCC RDMA) congestion-aware packet-level backend. This models
# real switch queues where phase priority is actually arbitrated.
RUN cd /opt/astra-sim/extern/network_backend/ns-3 \
    && ./ns3 configure --enable-mpi \
    && ./ns3 build AstraSimNetwork -j "${BUILD_JOBS}"

# Only schema, framing utilities and jsonizer are needed for synthetic traces.
# Full Chakra installation pulls in unrelated CUDA trace-link dependencies.
RUN mkdir -p /opt/chakra-python/chakra/schema/protobuf /opt/chakra-python/chakra/src/third_party \
    && cp /opt/astra-sim/extern/graph_frontend/chakra/schema/protobuf/et_def_pb2.py /opt/chakra-python/chakra/schema/protobuf/ \
    && cp -r /opt/astra-sim/extern/graph_frontend/chakra/src/third_party/utils /opt/chakra-python/chakra/src/third_party/ \
    && cp -r /opt/astra-sim/extern/graph_frontend/chakra/src/jsonizer /opt/chakra-python/chakra/src/

FROM simulator AS runtime
ENV VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:/opt/astra-build/bin:$PATH \
    PYTHONPATH=/opt/chakra-python \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib \
    HOME=/tmp
RUN python3 -m venv /opt/venv
COPY scheduler/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
COPY scheduler /workspace/scheduler
WORKDIR /workspace/scheduler
CMD ["python", "-m", "astra.run", "--workload", "prefill-decode"]
