---
name: docker
description: Build images, run and inspect containers, and debug Docker Desktop on this machine
triggers: [docker, dockerfile, container, docker compose, compose.yaml, docker-compose, image build, docker run, docker logs]
apps: [docker]
version: 1
starter: true
verified:
---
## Facts for this machine
- docker CLI: `{{apps.docker}}` (Docker Desktop must be running — the whale icon; if `docker info` fails with "cannot connect to the Docker daemon" / "pipe/dockerDesktopLinuxEngine", ask the user to start Docker Desktop; it takes ~30 s).
- Check it works: `run_command: docker version` (both Client and Server sections) and `docker info --format "{{json .ServerVersion}}"`.

## Build
```
run_command (timeout 1800000): docker build -t <name>:<tag> "<folder with Dockerfile>"
```
Check: last line `naming to docker.io/library/<name>:<tag>` (BuildKit) and `docker images <name>` lists it.

## Run
- One-off command, exits when done: `docker run --rm <image> <cmd>`.
- A service: `docker run -d --name <n> -p <hostPort>:<containerPort> <image>` then `docker ps` shows it `Up`, `docker logs --tail 50 <n>` shows its output, `http_request` the port to check it answers. Stop: `docker stop <n>`; remove: `docker rm <n>`.
- Never start a long-running container with `docker run` WITHOUT `-d` through run_command — it blocks until the timeout. Use `-d`, or start_process.

## Compose
In the folder with `compose.yaml` / `docker-compose.yml`: `docker compose up -d --build`, then `docker compose ps` (every service `running`), `docker compose logs --tail 50`, `docker compose down` to stop. Check ports in the compose file before http_request.

## Debug
- Shell into a running container: `docker exec <n> sh -c "<command>"` (no interactive `-it` through run_command).
- Why it died: `docker ps -a` (status `Exited (code)`), then `docker logs <n>`.
- Disk: `docker system df`; clean dangling images: `docker image prune -f` (ask before pruning anything else — it deletes data).

## Verify
Done when the container is `Up` in `docker ps` (or the one-off command exited 0) and your answer quotes the log lines / HTTP response that prove it works.
