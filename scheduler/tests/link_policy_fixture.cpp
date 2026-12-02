// Exercise the real analytical link/event queue, not a Python policy model.
#include "common/EventQueue.h"
#include "congestion_aware/Chunk.h"
#include "congestion_aware/Device.h"
#include "congestion_aware/Link.h"
#include <array>
#include <iostream>
#include <memory>
#include <string>

using namespace NetworkAnalytical;
using namespace NetworkAnalyticalCongestionAware;

struct Completion {
  int id;
  EventQueue *events;
};

void completed(void *data) {
  const auto *completion = static_cast<Completion *>(data);
  std::cout << completion->id << " " << completion->events->get_current_time()
            << "\n";
}

int main(int argc, char **argv) {
  auto events = std::make_shared<EventQueue>();
  Link::set_event_queue(events);
  auto src = std::make_shared<Device>(0);
  auto dst = std::make_shared<Device>(1);
  // The pinned backend uses a binary-GB conversion. Select exactly 1 B/ns.
  src->connect(1, 1000000000.0 / 1073741824.0, 5);
  const bool isolated = argc > 1 && std::string(argv[1]) == "isolated";
  const std::array<ChunkSize, 5> sizes = {1000, 100, 10, 500, 100};
  std::array<Completion, 5> completions;
  for (int id = 0; id < 5; ++id) {
    completions[id] = {id, events.get()};
    Route route = {src, dst};
    src->send(
        std::make_unique<Chunk>(sizes[id], route, completed, &completions[id]));
    if (isolated) {
      while (!events->finished())
        events->proceed();
    }
  }
  while (!events->finished())
    events->proceed();
}
