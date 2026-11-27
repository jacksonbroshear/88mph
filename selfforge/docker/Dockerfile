# Sandbox image for the selfforge agent. Build with:
#   docker build -t selfforge-sandbox:latest docker/
FROM debian:bookworm-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends strace python3 coreutils findutils grep sed gawk procps ca-certificates \
 && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 1000 --shell /bin/sh agent \
 && mkdir -p /workspace /var/selfforge-trace \
 && chown agent:agent /workspace \
 && chmod 1777 /var/selfforge-trace

WORKDIR /workspace
CMD ["sleep", "infinity"]
