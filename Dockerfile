FROM rust:1-slim AS builder
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
RUN cargo build --release -p chonkie-cli

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates && rm -rf /var/lib/apt/lists/*
COPY --from=builder /src/target/release/chonkie /usr/local/bin/chonkie
EXPOSE 8000
ENTRYPOINT ["chonkie"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]
