# Slim Radiance build for the RX 6700 XT (RDNA2, gfx1031 -> libr2d).
# Differs from upstream's Dockerfile: no rebuilt libLLVM stage (RAD_HIP_VOPD_REPEATABLE=OFF, ROCm's
# own clang), no ffmpeg (RAD_WITH_FFMPEG=OFF: no audio/video endpoints), no test/rootfs stages --
# the build image itself is the runtime. Context = a radiance checkout.
ARG ROCM_VERSION=10.1.0-full
FROM docker.io/rocm/dev-ubuntu-24.04:${ROCM_VERSION}

RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      cmake ninja-build pkg-config g++-14 gawk libopenblas-dev ccache curl jq ca-certificates \
 && rm -rf /var/lib/apt/lists/* \
 && echo /opt/rocm/lib > /etc/ld.so.conf.d/rocm.conf && ldconfig

ENV ROCM_PATH=/opt/rocm HIP_PATH=/opt/rocm CC=gcc-14 CXX=g++-14
WORKDIR /src
COPY . .
ARG GPU_TARGETS=gfx1031
ARG JOBS=4
RUN --mount=type=cache,id=radiance-r2d-ccache,target=/ccache \
    export CCACHE_DIR=/ccache CCACHE_MAXSIZE=20G \
 && cmake -S . -B /build -G Ninja \
      -DCMAKE_INSTALL_PREFIX=/opt/radiance \
      -DRAD_WITH_HIP=ON -DRAD_WITH_FFMPEG=OFF \
      "-DRAD_GPU_TARGETS=${GPU_TARGETS}" \
      -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++ -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm \
      -DRAD_HIP_VOPD_REPEATABLE=OFF -DRAD_BUILD_TESTS=OFF \
      -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
      -DCMAKE_HIP_COMPILER_LAUNCHER=ccache \
 && cmake --build /build -j${JOBS} \
 && cmake --install /build \
 && mkdir -p /opt/radiance/share/radiance/recipes \
 && cp data/recipes/*.recipe /opt/radiance/share/radiance/recipes/ \
 && rm -rf /build

ENV PATH=/opt/radiance/bin:$PATH GPU_MAX_ALLOC_PERCENT=100 GPU_MAX_HEAP_SIZE=100
WORKDIR /data
EXPOSE 8000
ENTRYPOINT ["radiance"]
CMD ["--help"]
