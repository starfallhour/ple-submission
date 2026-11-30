"""WebSocket server entrypoint for the PLE harness."""

import harness
import taskbridge

if __name__ == "__main__":
    taskbridge.run(harness.solve)
