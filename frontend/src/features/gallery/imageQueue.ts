const MAX_IMAGE_LOADS = 8;

type Waiter = {
  priority: number;
  start: () => void;
};

let activeLoads = 0;
const waiting: Waiter[] = [];

function pumpQueue() {
  while (activeLoads < MAX_IMAGE_LOADS && waiting.length > 0) {
    waiting.sort((left, right) => right.priority - left.priority);
    const next = waiting.shift();
    next?.start();
  }
}

export function acquireImageSlot(priority = 0): Promise<() => void> {
  return new Promise((resolve) => {
    const start = () => {
      activeLoads += 1;
      let released = false;
      resolve(() => {
        if (released) {
          return;
        }
        released = true;
        activeLoads = Math.max(0, activeLoads - 1);
        pumpQueue();
      });
    };
    if (activeLoads < MAX_IMAGE_LOADS) {
      start();
      return;
    }
    waiting.push({ priority, start });
  });
}
