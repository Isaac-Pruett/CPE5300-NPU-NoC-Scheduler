# Simulator patches

The Docker build applies three patches to the pinned ASTRA/analytical sources:

- `analytical-single-endpoint.patch` allows a one-device FullyConnected topology.
- `astra-event-timing.patch` exposes dependency-ready, start, and end timestamps.
- `astra-arrivals.patch` releases events at `arrival_us` without synthetic work.

The Python analytical link-policy bridge and its dependent transfer-phase patch
have been removed. Network links use the upstream backend's scheduling; Python
policies order compute events offline and do not arbitrate link queues.

Rebuild with `docker compose build` after changing simulator patches.
