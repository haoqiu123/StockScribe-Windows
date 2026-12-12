"""Single-process entry point for container platforms with an assigned PORT."""

import os

import uvicorn


def main():
    # Task queues and model instances are in memory; run exactly one worker.
    uvicorn.run(
        "app.main:app",
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", "8000")),
        workers=1,
    )


if __name__ == "__main__":
    main()
